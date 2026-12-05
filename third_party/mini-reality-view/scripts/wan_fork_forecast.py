"""GO / NO-GO for the reuse control (forks) from the deterministic replay's OWN measured times (council/review-20261128-1930-fable.md
(a3), replacing resume-r2's fixed 0.75 slice-h threshold). CPU, read-only. NEW file.
  forecast_h = 1.15 x [ Wan stage + restore + 93.5 GB stage-in + 4 x (slower of the replay's two warm starts + 8 updates) ] / 3600
    Wan stage   = Wan bytes (manifest "wan" files) / the replay's measured cold stage-in rate (smoke leg's startup record, cold)
    restore     = the replay job log: "== HH:MM:SS restore" -> the next "== HH:MM:SS D1" line
    93.5 GB     = the control's train-drive stage (144 drives + Wan, as Fable fixed it) at the same measured rate
    warm start  = max(D1, D2) LAUNCHER start-up (Fable 00:30 (a)6): from the leg's "== HH:MM:SS Dn" line in the replay job log
                  (printed before the launcher imports torch) to the end of that process's first update = MRV_ALLOC_T0 (printed by
                  the job, "MRV_ALLOC_T0 <epoch>") + the trainer's alloc_to_first_update_s. The trainer's own clock
                  (process_to_first_update_s) starts AFTER the launcher's torch import, while the forks run the plain trainer with the
                  import inside: that clock would price the forks one torch import short (seconds warm, ~5 min cold). No "==" line
                  or no MRV_ALLOC_T0 -> not measured (exit 3), never the trainer clock. The launcher sidecar's t0 is recorded beside it.
                  Warmed (Fable 00:30 (c)1): if a venv warmer warmed the replay job, its id must be in the job's budget.json
                  (venv_warm_jobs), else the warm start is not used (exit 3); a warmed price assumes the forks run warmed too.
    8 updates   = 8 x the slowest per-update e2e_s logged by S / D1 / D2
  GO only if forecast_h <= S1_TOTAL_CAP_H - ledger (mrv.wan_plan.Ledger.read + charge_h over runs/wan_s1_ledger.jsonl, blank lines
  skipped) AND the most time the job can have LEFT at billing start (the time limit below - the fastest unbilled phase, --tests_min_s
  904 s + --pre_min_s 0) <= the same hours left (Fable 00:30 (a)5: slurm/wan_resume_control.sh refuses itself unbilled when its time
  left at billing start exceeds cap - ledger, so a GO here is a job that will start). Any measurement missing -> NO-GO (exit 3).
  The cap comes from the signed, pinned council/S1-caps.md (scripts/wan_s1_guards.py load_caps; absent: 7.5); a present but
  unsigned / unpinned file -> exit 2, nothing priced (Fable 00:30 (a)4).
  Time limit (Fable 23:30 blocker 2, applied to the forks as to the replay; it used to be the billed figure alone, which left no room
  for the CPU suite and the checks the job runs inside its allocation before the heartbeat) = the billed forecast (already x1.15)
  + 1.15 x (--tests_s 1,022 s, the slowest CPU suite measured + --pre_s 180 s: pin loop, dry-run check, reuse check, memcheck, sweep,
  free, budget check) + 10 min, rounded up to the minute.
Exit 0 GO, 1 NO-GO, 2 caps file refused, 3 NO-GO (cannot forecast).
  python scripts/wan_fork_forecast.py --replay_job <job> [--job_log logs2/wan-det-<job>.out] [--out runs/wan_fork_forecast_<job>.json]
"""
import argparse, json, math, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wan_s1_guards as G   # caps file + the warmed-start rule (same file the jobs' stops use)
MARGIN, CAP_H, STAGE_GB, FORKS, UPDATES = 1.15, G.DEFAULT_CAPS["S1_TOTAL_CAP_H"], 93.5, 4, 8   # CAP_H: the default only (main reads the caps file)
TESTS_S, PRE_S, PAD_MIN = 1022.0, 180.0, 10
TESTS_MIN_S = 904.0                        # fastest in-job CPU suite measured (Fable 23:30: 904-1,022 s): the time-left rule


def jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:          # blank lines (every writer here starts each record with a newline)
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def startup(run_dir):
    s = [r["startup"] for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("startup"), dict)]
    return s[-1] if s else None


def last_e2e(run_dir):
    v = [r.get("e2e_s") for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("update"), int) and isinstance(r.get("e2e_s"), (int, float))]
    return max(v) if v else None


def restore_seconds(job_log):
    """seconds between the replay's "== HH:MM:SS restore" and the next "== HH:MM:SS D1" line (midnight wrap handled)"""
    if not job_log or not os.path.exists(job_log):
        return None
    t = {}
    for line in open(job_log, errors="replace"):
        m = re.match(r"== (\d\d):(\d\d):(\d\d) (restore|D1)\s*$", line.strip())
        if m and m.group(4) not in t:
            t[m.group(4)] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    if "restore" not in t or "D1" not in t:
        return None
    return (t["D1"] - t["restore"]) % 86400


def leg_marks(job_log):
    """-> (MRV_ALLOC_T0 epoch or None, {leg: 'HH:MM:SS' seconds of day}) from the replay job log (first '== ' line of each leg)"""
    t0, marks = None, {}
    if not job_log or not os.path.exists(job_log):
        return t0, marks
    for line in open(job_log, errors="replace"):
        s = line.strip()
        m = re.match(r"^MRV_ALLOC_T0 (\d+(?:\.\d+)?)\b", s)
        if m and t0 is None:
            t0 = float(m.group(1)); continue
        m = re.match(r"^== (\d\d):(\d\d):(\d\d) (\S+)\s*$", s)
        if m and m.group(4) not in marks:
            marks[m.group(4)] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return t0, marks


def launcher_start_s(alloc_t0, leg_sod, alloc_to_first):
    """seconds from the leg's '== HH:MM:SS' line (UTC seconds of day, resolved to the first such moment at or after the allocation
    start, 5 s slack) to the end of its first update (MRV_ALLOC_T0 + alloc_to_first_update_s); None if any input is missing"""
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (alloc_t0, leg_sod, alloc_to_first)):
        return None
    leg = math.floor(alloc_t0 / 86400) * 86400 + leg_sod
    while leg < alloc_t0 - 5:
        leg += 86400
    v = alloc_t0 + alloc_to_first - leg
    return round(v, 1) if v > 0 else None


def ledger_hours(path, now=None):
    from mrv import wan_plan as WP
    return sum(WP.Ledger.charge_h(j, now) for j in WP.Ledger.read(path).values())


def time_limit(fc_h, tests_s=TESTS_S, pre_s=PRE_S, margin=MARGIN, pad_min=PAD_MIN):
    """the billed forecast + margin x the unbilled work inside the allocation + a flat pad, rounded up to the minute -> (minutes, text)"""
    mins = int(math.ceil(fc_h * 60 + margin * (tests_s + pre_s) / 60 + pad_min - 1e-9))
    return mins, f"{mins // 60}:{mins % 60:02d}:00"


def forecast(m, ledger_h, cap=CAP_H, margin=MARGIN, stage_gb=STAGE_GB, tests_s=TESTS_S, pre_s=PRE_S, tests_min_s=TESTS_MIN_S, pre_min_s=0.0):
    """m: measured {rate_mb_s, wan_bytes, restore_s, warm_s, per_update_s} -> record with GO / NO-GO"""
    missing = [k for k in ("rate_mb_s", "wan_bytes", "restore_s", "warm_s", "per_update_s")
               if not isinstance(m.get(k), (int, float)) or isinstance(m.get(k), bool) or not math.isfinite(m[k]) or m[k] < 0 or (k == "rate_mb_s" and m[k] == 0)]
    left = cap - ledger_h
    if missing:
        return {"decision": "NO-GO", "why": f"cannot forecast: {missing} not measured", "measured": m, "ledger_h": ledger_h, "left_h": left, "exit": 3}
    rate = m["rate_mb_s"] * 1e6
    parts = {"wan_stage_s": m["wan_bytes"] / rate, "restore_s": m["restore_s"], "stage_in_s": stage_gb * 1e9 / rate,
             "forks_s": FORKS * (m["warm_s"] + UPDATES * m["per_update_s"])}
    base = sum(parts.values())
    fc = margin * base / 3600
    tl_min, tl = time_limit(fc, tests_s, pre_s, margin)
    tl_left_h = max(0.0, tl_min * 60 - tests_min_s - pre_min_s) / 3600   # the most time the job can have left when its heartbeat starts
    fits, tl_fits = fc <= left, tl_left_h <= left + 1e-9
    go = fits and tl_fits
    why = ("fits" if fits else "does not fit") + f" under {cap} - {ledger_h:.4f} = {left:.4f} slice-h"
    if fits and not tl_fits:
        why += (f"; but the time limit {tl} leaves up to {tl_left_h:.3f} h at billing start (- the fastest unbilled phase {tests_min_s + pre_min_s:.0f} s), "
                f"more than is left: the job would refuse itself unbilled (time left > cap - ledger)")
    return {"decision": "GO" if go else "NO-GO", "forecast_h": round(fc, 4), "base_s": round(base, 1), "parts_s": {k: round(v, 1) for k, v in parts.items()},
            "margin": margin, "cap_h": cap, "ledger_h": round(ledger_h, 4), "left_h": round(left, 4), "measured": m,
            "time_limit": tl, "time_limit_min": tl_min, "time_limit_inputs": {"tests_s": tests_s, "pre_s": pre_s, "pad_min": PAD_MIN},
            "time_left_at_billing_max_h": round(tl_left_h, 4), "unbilled_min_s": tests_min_s + pre_min_s,
            "why": why, "exit": 0 if go else 1}


def sidecar_t0(path):
    try:
        v = json.load(open(path)).get("t0")
        return float(v) if isinstance(v, (int, float)) else None
    except Exception:  # noqa: BLE001
        return None


def measure(root, job, job_log, manifest, warm_glob=G.WARM_GLOB):
    sm, d1, d2, s = (f"{root}/wan_ctest_det{k}_{job}" for k in ("smoke", "D1", "D2", "S"))
    su = startup(sm) or {}
    t0, marks = leg_marks(job_log)
    sus = {"D1": startup(d1) or {}, "D2": startup(d2) or {}}
    w = [launcher_start_s(t0, marks.get(k), sus[k].get("alloc_to_first_update_s")) for k in ("D1", "D2")]
    trainer_clock = [sus[k].get("process_to_first_update_s") for k in ("D1", "D2")]
    side = {k: sidecar_t0(f"{root}/wan_det_resume_{job}/det_{k}.json") for k in ("D1", "D2")}
    side_vs_mark = {k: (round(side[k] - (math.floor(t0 / 86400) * 86400 + marks[k]), 1) if side[k] and t0 and k in marks else None) for k in ("D1", "D2")}
    warm_ok, warm_note = G.warm_rule(job, warm_glob, root)
    pu = [last_e2e(x) for x in (s, d1, d2)]
    wan_bytes = None
    if manifest and os.path.exists(manifest):
        wan_bytes = sum(int(e["size"]) for e in ((json.load(open(manifest)).get("wan") or {}).get("files") or {}).values()) or None
    return {"rate_mb_s": su.get("stage_mb_s") if su.get("stage_cold") else None, "smoke_stage_cold": su.get("stage_cold"),
            "replay_stage_total_bytes": su.get("stage_total_bytes"), "wan_bytes": wan_bytes, "restore_s": restore_seconds(job_log),
            "warm_s": max(w) if warm_ok and all(isinstance(x, (int, float)) for x in w) else None, "warm_starts_s": w,
            "warm_from": "leg '== HH:MM:SS' line -> first update (MRV_ALLOC_T0 + alloc_to_first_update_s)", "alloc_t0": t0,
            "leg_marks": {k: marks.get(k) for k in ("D1", "D2")}, "trainer_clock_s_not_used": trainer_clock, "launcher_t0_minus_mark_s": side_vs_mark,
            "warm_rule": warm_note, "warm_rule_ok": warm_ok,
            "per_update_s": max(pu) if all(isinstance(x, (int, float)) for x in pu) else None, "per_update_by_leg": pu}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--replay_job", required=True); p.add_argument("--root", default="runs"); p.add_argument("--job_log", default="")
    p.add_argument("--ledger", default="runs/wan_s1_ledger.jsonl"); p.add_argument("--manifest", default="data/wan_manifest_v1.json")
    p.add_argument("--caps", default=G.CAPS_FILE); p.add_argument("--freeze", default=G.FREEZE); p.add_argument("--out", default="")
    p.add_argument("--tests_s", type=float, default=TESTS_S); p.add_argument("--pre_s", type=float, default=PRE_S)
    p.add_argument("--tests_min_s", type=float, default=TESTS_MIN_S); p.add_argument("--pre_min_s", type=float, default=0.0)
    p.add_argument("--warm_records", default=G.WARM_GLOB)
    a = p.parse_args(argv)
    cok, caps, cwhy = G.load_caps(a.caps, a.freeze)
    print("FORK_FORECAST caps", "ok" if cok else "REFUSED", json.dumps({k: caps.get(k) for k in ("total_h", "source", "sha256", "signed")}), cwhy)
    if not cok:
        print(f"FORK_FORECAST REFUSED: {a.caps} is present but refused ({cwhy}); nothing priced")
        return 2
    m = measure(a.root, a.replay_job, a.job_log or f"logs2/wan-det-{a.replay_job}.out", a.manifest, a.warm_records)
    rec = forecast(m, ledger_hours(a.ledger), caps["total_h"], tests_s=a.tests_s, pre_s=a.pre_s, tests_min_s=a.tests_min_s, pre_min_s=a.pre_min_s)
    rec["caps"] = caps
    rec["priced_at_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    rec["replay_job"] = a.replay_job
    out = a.out or f"{a.root}/wan_fork_forecast_{a.replay_job}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1, default=str)
    print("FORK_FORECAST", rec["decision"], json.dumps({k: rec.get(k) for k in ("forecast_h", "left_h", "ledger_h", "time_limit", "parts_s", "why")}, default=str))
    return rec["exit"]


if __name__ == "__main__":
    sys.exit(main())
