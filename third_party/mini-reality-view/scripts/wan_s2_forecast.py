"""S2 long-run forecast from the full-cycle timing records (scripts/wan_s2_step_timing.py, slurm/wan_s2_timing.sh). CPU, read-only.
For each effective batch and each role layout that ran (shared trunk / separate copies, not OOM, gradients not reported broken):
  updates in the long run = the largest N with cost(N) <= --hours (30 h, Fable's Q7 long-run share) - --overhead_h, where
    cost(N) = min(N, 250) x cycle(lead-in 0) + max(0, N - 250) x cycle(lead-in 2)   (council 16:39 Q4: from generator update 250
    0-4 gradient-free own planes, uniform, mean 2)
  required = max(the batch's update floor, ceil(240,000 counted ticks / (batch x ticks per window)))
    floors (council): batch 8 >= 1,500 generator updates (Astra 16:30 Q5); batch 16 >= 770 (Fable 16:39 Q5); both >= 240,000 counted
    gradient-bearing ticks; ticks per window 19.55 (15 % true starts at 17 ticks, 85 % mid-stream at 20; --ticks_per_window)
READING RULE (Fable 21:30 (a)5, fixed before any number exists):
  (i)   exit substeps are random (about +-5 % per cycle): a forecast within 10 % of its floor (0.9 x required <= updates <=
        1.1 x required) is UNRESOLVED, neither PASS nor MISS; PASS needs updates > 1.1 x required, MISS updates < 0.9 x required;
        two layouts whose per-update cost is within 10 % count as EQUAL ("layouts_equal_within_10pct"), compared at the SAME batch
        and lead-in only (Neon 22:30 M1: lead-in 2 if both have it, else lead-in 0, else not comparable);
  (ii)  the signed rule is "770 x cycle + start-up + saves <= 30 h": the default --overhead_h is 1.5 (two ~40-min starts + saves),
        never 0;
  (iii) a batch / layout with no lead-in-2 record is NOT_PRICED, never PASS (the lead-in-0 cycle for every update only bounds
        the count from above; it reads MISS only if even that bound is below 0.9 x required). A layout with only a lead-in-2
        record is priced from it for all updates (a lower bound on the count): PASS / MISS only when the bound decides it.
METHOD-CHANGE layouts (guard 23:30 M5): a '<layout>_cf0' layout (--critic_fresh 0, Fable 22:30 (c)2) is forecast the same way but
listed under "method_change_layouts" and NEVER counted in the batch status or the exit code: it is a method change for Astra + Fable.
Inputs: --timing <one multi-configuration record> (configs[] with global_batch / lead_in / modes) and / or the per-file flags
--b8 --b16 --b8_lead2 --b16_lead2 (one configuration per file, the old form). Any batch in the records is forecast (floor 0 when
not 8 / 16: the tick floor applies). A record must say its batch and lead-in; a mismatch with the flag it came from is an error.
--selftest checks the arithmetic and the reading rule on synthetic records (no files) and exits 0 only if every case holds.
Exit codes: 0 = at least one batch has a PASS layout; 1 = no PASS and every priced layout is a MISS; 2 = no PASS, at least one
layout UNRESOLVED or NOT_PRICED (needs more timing or a council reading); 3 = no usable timing record.
  python scripts/wan_s2_forecast.py --timing runs/wan_s2_timing_<job>/timing.json --out runs/wan_s2_timing_<job>/forecast.json
"""
import argparse, json, math, os, sys

FLOORS = {8: 1500, 16: 770}
TICK_FLOOR = 240000
TICKS_PER_WINDOW = 19.55
LEAD_FROM = 250
BAND = 0.10
DEFAULT_OVERHEAD_H = 1.5
EXIT = {"PASS": 0, "MISS": 1, "OPEN": 2, "NO_RECORD": 3}


def cycles(rec):
    """{layout: seconds per generator update} for layouts that ran (not OOM, no error, gradients not reported broken)"""
    out = {}
    for m, v in ((rec or {}).get("modes") or {}).items():
        c = (v.get("per_generator_update") or {}).get("cycle_s")
        if isinstance(c, (int, float)) and c > 0 and "oom" not in v and "error" not in v and v.get("gradient_isolation_ok") is not False:
            out[m] = float(c)
    return out


def max_updates(budget_s, c0, c2=None, lead_from=LEAD_FROM):
    c2 = c0 if c2 is None else c2
    if budget_s <= 0:
        return 0
    if budget_s <= lead_from * c0:
        return int(budget_s // c0)
    return int(lead_from + (budget_s - lead_from * c0) // c2)


def required(batch, ticks_per_window=TICKS_PER_WINDOW):
    return max(FLOORS.get(batch, 0), math.ceil(TICK_FLOOR / (batch * ticks_per_window)))


def band_status(n, need, band=BAND):
    if n > need * (1 + band):
        return "PASS"
    if n < need * (1 - band):
        return "MISS"
    return "UNRESOLVED"


def layout_status(budget, need, c0, c2, band=BAND):
    """-> (updates, status, how) under the reading rule"""
    if c2 is None:  # (iii) no lead-in price: the lead-in-0 cycle for all updates bounds the count from ABOVE
        n = max_updates(budget, c0)
        return n, ("MISS" if n < need * (1 - band) else "NOT_PRICED"), "lead-in NOT priced (upper bound on updates)"
    if c0 is None:  # only the lead-in-2 cycle: priced for every update -> a LOWER bound; the true count is at most 250 higher
        n = max_updates(budget, c2)
        st = "PASS" if n > need * (1 + band) else ("MISS" if n + LEAD_FROM < need * (1 - band) else "UNRESOLVED")
        return n, st, "first 250 updates priced at the lead-in-2 cycle (lower bound on updates)"
    n = max_updates(budget, c0, c2)
    return n, band_status(n, need, band), "lead-in priced"


def forecast(recs, hours=30.0, overhead_h=DEFAULT_OVERHEAD_H, ticks_per_window=TICKS_PER_WINDOW, band=BAND):
    """recs: {batch: {"lead0": timing record or None, "lead2": timing record or None}}"""
    budget = (hours - overhead_h) * 3600
    out = {}
    for b, r in sorted(recs.items()):
        bad = [f"{k} record is for batch {r[k].get('global_batch')}, lead-in {r[k].get('lead_in')} (need batch {b}, lead-in {want})"
               for k, want in (("lead0", 0), ("lead2", 2)) if r.get(k)
               and (int(r[k].get("global_batch", b)) != b or int(r[k].get("lead_in", want)) != want)]
        if bad:
            out[b] = {"error": "; ".join(bad)}; continue
        c0s, c2s = cycles(r.get("lead0")), cycles(r.get("lead2"))
        need = required(b, ticks_per_window)
        lay, mch = {}, {}
        for m in sorted(set(c0s) | set(c2s)):
            c0, c2 = c0s.get(m), c2s.get(m)
            n, st, how = layout_status(budget, need, c0, c2, band)
            (mch if m.endswith("_cf0") else lay)[m] = {"cycle_lead0_s": c0, "cycle_lead2_s": c2, "lead_in_priced": c2 is not None, "updates": n, "required": need,
                      "band": [math.ceil(need * (1 - band)), math.floor(need * (1 + band))], "counted_ticks": round(n * b * ticks_per_window),
                      "status": st, "pass": st == "PASS", "how": how, "cycle_needed_s": round(budget / need, 2)}
        for v_ in mch.values():
            v_["note"] = "method change (--critic_fresh 0): information for Astra + Fable, never the S2 decision"
        if not lay:
            out[b] = {"error": "no layout ran (missing record, OOM, error or gradients not isolated)", "method_change_layouts": mch}; continue
        eq, eq_basis = layouts_equal(lay, band)
        sts = [v["status"] for v in lay.values()]
        bst = next(s for s in ("PASS", "UNRESOLVED", "NOT_PRICED", "MISS") if s in sts)
        out[b] = {"layouts": lay, "method_change_layouts": mch, "required": need, "floor_updates": FLOORS.get(b), "tick_floor": TICK_FLOOR, "status": bst,
                  "pass_any_layout": bst == "PASS", "layouts_equal_within_10pct": eq, "layouts_equal_basis": eq_basis}
    return {"hours": hours, "overhead_h": overhead_h, "budget_h": hours - overhead_h, "ticks_per_window": ticks_per_window, "band": band,
            "lead_from_update": LEAD_FROM, "batches": out, "reading_rule": "Fable 21:30 (a)5: +-10 % UNRESOLVED; overhead 1.5 h; no lead-in price never PASS"}


def layouts_equal(lay, band=BAND):
    """Neon 22:30 M1: shared vs separate compared LIKE WITH LIKE: the same batch (this function is called per batch) and the same
    lead-in: lead-in 2 if both layouts have it, else lead-in 0 if both have it, else not comparable (None). Never shared at lead-in 2
    against separate at lead-in 0. Other layouts (e.g. 'shared_nb', batched no-grad rollouts) are not part of this reading.
    -> (equal or None, basis)"""
    a_, b_ = lay.get("shared"), lay.get("separate")
    if not (a_ and b_):
        return None, "needs both shared and separate"
    for k, nm in (("cycle_lead2_s", "lead-in 2"), ("cycle_lead0_s", "lead-in 0")):
        x, y = a_.get(k), b_.get(k)
        if x and y:
            return abs(x - y) / min(x, y) <= band, f"{nm} (both layouts)"
    return None, "no common lead-in (shared and separate timed at different lead-ins): not comparable"


def exit_code(rec):
    sts = [v.get("status") for v in rec["batches"].values() if "error" not in v]
    lay = [x["status"] for v in rec["batches"].values() if "error" not in v for x in v["layouts"].values()]
    if not sts:
        return EXIT["NO_RECORD"]
    if "PASS" in sts:
        return EXIT["PASS"]
    if any(s in ("UNRESOLVED", "NOT_PRICED") for s in lay):
        return EXIT["OPEN"]
    return EXIT["MISS"]


def recs_from_timing(j, recs=None):
    """a multi-configuration record (configs[]) or a single-configuration one -> {batch: {"lead0", "lead2"}}; other lead-ins ignored"""
    recs = {} if recs is None else recs
    cfgs = j.get("configs") or ([j] if "modes" in j else [])
    for c in cfgs:
        if "global_batch" not in c or "lead_in" not in c:
            continue
        slot = {0: "lead0", 2: "lead2"}.get(int(c["lead_in"]))
        if slot is None:
            continue
        cur = recs.setdefault(int(c["global_batch"]), {"lead0": None, "lead2": None})
        if cur[slot] is None:
            cur[slot] = c
        else:  # e.g. 16:0:shared and 16:0:separate as two configurations: merge their layouts
            cur[slot] = {**cur[slot], "modes": {**(cur[slot].get("modes") or {}), **(c.get("modes") or {})}}
    return recs


def selftest():
    """the arithmetic and the reading rule on synthetic records with matching batch sizes (the dry run exercises this)"""
    mk = lambda b, li, cs, cp=None: {"global_batch": b, "lead_in": li, "modes": {"shared": {"per_generator_update": {"cycle_s": cs}, "gradient_isolation_ok": True},
                                                                              **({"separate": {"per_generator_update": {"cycle_s": cp}}} if cp else {})}}
    res = []
    t = lambda name, cond: res.append((name, bool(cond)))
    t("required 8 -> 1535, 16 -> 770", required(8) == 1535 and required(16) == 770)
    t("max_updates lead-in schedule", max_updates(1000.0, 10.0) == 100 and max_updates(2800.0, 10.0, 15.0) == 270)
    r = forecast({16: {"lead0": mk(16, 0, 100.0), "lead2": mk(16, 2, 120.0)}}, overhead_h=1.5)
    n = 250 + int((28.5 * 3600 - 250 * 100.0) // 120.0)
    t("batch 16 priced: updates exact, PASS beyond +10 %", r["batches"][16]["layouts"]["shared"]["updates"] == n and n > 847
      and r["batches"][16]["layouts"]["shared"]["status"] == "PASS")
    r = forecast({16: {"lead0": mk(16, 0, 120.0), "lead2": mk(16, 2, 150.0)}}, overhead_h=0.0)
    t("exactly at the floor (770) -> UNRESOLVED", r["batches"][16]["layouts"]["shared"]["updates"] == 770
      and r["batches"][16]["layouts"]["shared"]["status"] == "UNRESOLVED")
    r = forecast({8: {"lead0": mk(8, 0, 30.0), "lead2": None}}, overhead_h=1.5)
    t("batch 8 without a lead-in price -> NOT_PRICED, never PASS", r["batches"][8]["layouts"]["shared"]["status"] == "NOT_PRICED"
      and not r["batches"][8]["pass_any_layout"])
    r = forecast({8: {"lead0": mk(8, 0, 200.0), "lead2": None}}, overhead_h=1.5)
    t("unpriced and far below the floor -> MISS", r["batches"][8]["layouts"]["shared"]["status"] == "MISS")
    r = forecast({8: {"lead0": mk(16, 0, 60.0), "lead2": None}})
    t("a record for another batch -> error", "error" in r["batches"][8])
    r = forecast({16: {"lead0": mk(16, 0, 100.0, 105.0), "lead2": None}})
    t("layouts within 10 % -> equal", r["batches"][16]["layouts_equal_within_10pct"] is True)
    r = forecast({16: {"lead0": {"global_batch": 16, "lead_in": 0, "modes": {"separate": {"per_generator_update": {"cycle_s": 100.0}}}},
                       "lead2": mk(16, 2, 140.0)}})
    t("Neon M1: shared only at lead-in 2, separate only at lead-in 0 -> NOT compared (None), never a 40 % 'difference'",
      r["batches"][16]["layouts_equal_within_10pct"] is None and "not comparable" in r["batches"][16]["layouts_equal_basis"])
    t("default overhead is 1.5 h", forecast({})["overhead_h"] == 1.5)
    cf = lambda b, li, cs: {"global_batch": b, "lead_in": li, "modes": {"shared": {"per_generator_update": {"cycle_s": 400.0}, "gradient_isolation_ok": True},
                                                                       "shared_cf0": {"per_generator_update": {"cycle_s": cs}, "gradient_isolation_ok": True}}}
    r = forecast({16: {"lead0": cf(16, 0, 50.0), "lead2": cf(16, 2, 60.0)}})
    t("guard M5: a fast critic_fresh-0 layout is listed apart and never makes the batch PASS", r["batches"][16]["status"] == "MISS"
      and "shared_cf0" not in r["batches"][16]["layouts"] and r["batches"][16]["method_change_layouts"]["shared_cf0"]["status"] == "PASS"
      and exit_code(r) == EXIT["MISS"])
    return all(ok for _, ok in res), res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--timing", nargs="*", default=[], help="multi-configuration timing record(s) (slurm/wan_s2_timing.sh writes one)")
    p.add_argument("--b8", default=""); p.add_argument("--b16", default="")
    p.add_argument("--b8_lead2", default=""); p.add_argument("--b16_lead2", default="")
    p.add_argument("--hours", type=float, default=30.0); p.add_argument("--overhead_h", type=float, default=DEFAULT_OVERHEAD_H)
    p.add_argument("--ticks_per_window", type=float, default=TICKS_PER_WINDOW); p.add_argument("--out", default="")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)
    if a.selftest:
        ok, res = selftest()
        for name, good in res:
            print(f"WAN_S2_FORECAST_SELFTEST {'ok' if good else 'FAIL'} {name}")
        print("WAN_S2_FORECAST_SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    ld = lambda f: json.load(open(f)) if f and os.path.exists(f) else None
    recs = {}
    for f in a.timing:
        j = ld(f)
        if j:
            recs_from_timing(j, recs)
    for b, f0, f2 in ((8, a.b8, a.b8_lead2), (16, a.b16, a.b16_lead2)):
        j0, j2 = ld(f0), ld(f2)
        if j0 or j2:
            cur = recs.setdefault(b, {"lead0": None, "lead2": None})
            cur["lead0"] = cur["lead0"] or j0
            cur["lead2"] = cur["lead2"] or j2
    if not recs:
        print("WAN_S2_FORECAST no usable timing record (exit 3)"); return EXIT["NO_RECORD"]
    rec = forecast(recs, a.hours, a.overhead_h, a.ticks_per_window)
    rc = exit_code(rec)
    rec["exit"] = rc
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(rec, open(a.out, "w"), indent=1)
    print(f"WAN_S2_FORECAST budget {a.hours:g} h - overhead {a.overhead_h:g} h = {a.hours - a.overhead_h:g} h; band +-{int(BAND * 100)} % around each floor")
    for b, v in rec["batches"].items():
        if "error" in v:
            print(f"WAN_S2_FORECAST batch {b}: {v['error']}"); continue
        for m, x in (v.get("method_change_layouts") or {}).items():
            print(f"WAN_S2_FORECAST batch {b} {m} (METHOD CHANGE, not the decision): {x['updates']} generator updates -> {x['status']}")
        for m, x in v["layouts"].items():
            print(f"WAN_S2_FORECAST batch {b} {m}: {x['updates']} generator updates (lead-0 cycle {x['cycle_lead0_s']} s, lead-in-2 cycle "
                  f"{x['cycle_lead2_s']} s; {x['how']}), {x['counted_ticks']} ticks; need {x['required']} (unresolved band {x['band'][0]}-{x['band'][1]}) "
                  f"-> {x['status']}")
        if v.get("layouts_equal_within_10pct") is not None:
            print(f"WAN_S2_FORECAST batch {b}: shared vs separate at {v['layouts_equal_basis']}: "
                  f"{'EQUAL (within 10 %)' if v['layouts_equal_within_10pct'] else 'differ by > 10 %'}")
        elif "separate" in v["layouts"] and "shared" in v["layouts"]:
            print(f"WAN_S2_FORECAST batch {b}: shared vs separate {v['layouts_equal_basis']}")
    print(f"WAN_S2_FORECAST exit {rc} (0 PASS somewhere, 1 every priced layout MISS, 2 UNRESOLVED / NOT_PRICED, 3 no record)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
