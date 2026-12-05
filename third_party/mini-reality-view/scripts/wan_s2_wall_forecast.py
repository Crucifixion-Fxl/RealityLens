"""BILLED wall forecast of slurm/wan_s2_timing.sh from records on disk. CPU, read-only. NEW file. Runs BEFORE the billed heartbeat;
exit 2 refuses the job unbilled.
GATE (Fable 22:30 item 1, replacing the 21:30 whole-list gate): price ONLY the FIRST configuration (the decisive 16:2:shared), at
speed 1.0 (rehearsal-hardware speed: a true upper bound for the 3g slice), and GO if that is <= --cap_min (50) billed. There is NO
speed ratio (Neon 22:30 W1: the logs had no S2_CYCLE lines and one-rep tiny cycles measure compile, not speed; Fable: rollouts
speed up only ~1.5x from 1g to 3g, so one ratio would under-price). Every LATER layout is still priced (per_layout, layout_s) and
written to the forecast file: the timing process reads its own clock before each one (scripts/wan_s2_step_timing.py --budget:
elapsed + 1.15 x layout_s x measured / priced of the layouts already done <= 54 min, else SKIPPED_FOR_TIME, a result, not a failure).
  billed_first_s = MARGIN x [ stage_in + model_load + the first configuration's layouts + forecast_s + misc_s ]
  layout_s       = reps x cycle_real + warm x cycle_real + warm_windows x cycle_real / ACC + the rehearsal's warm-up seconds + setup
                   (Fable 22:30: warm-up = ONE window, not a full cycle; the rehearsal's own warm-up time is added on top: compile)
  stage_in   : the rehearsal's own Wan-only stage record wall_s (the same 6 GB file set the job stages; no scaling), worst of every
               --stage_records given
  model_load : the rehearsal timing record's load.import_s + load.build_s (the same model built from the same staged folder)
  cycle_real : per part, unit = rehearsal seconds / rehearsal work, real = unit x real work, summed over the parts; work per
               generator update in plane-forwards, each weighted w(c) = 1 + RHO x c for c planes attended:
                 rollouts (student_rollout_grad, critic_rollout_nograd x critic_steps): ACC x sum over calls of w(context), calls =
                   lead-in planes x S substeps + scored planes x E substeps + one commit per plane, context = min(plane index,
                   WINDOW) + 1; E = (S + 1) / 2 with stop-at-exit (the exit is uniform), else S
                 real_score_fwd: ACC x real_passes x PL x w(PL);  fake_score_fwd_nograd: ACC x PL x w(PL)
                 student_bwd: ACC x sum over scored planes of w(context);  critic_fwd_bwd: critic_steps x ACC x PL x w(PL)
                 student_opt: 1;  critic_opt: critic_steps
               from the LAST row of the rehearsal layout (a rep after the first, warm caches). The tiny row's rollout work is the
               COUNTED work of the exits it actually drew (row counted_rollout_work; Fable 22:30: at 2 substeps the tiny row draws
               only 2 exits per rollout, +-9 %), else the expected work. Separate layout NOT rehearsed -> priced as the shared layout
               (same arithmetic, only memory differs) plus --copy_s for the two deep copies. A ':nb' configuration (batched
               gradient-free rollouts) is priced as the plain one (an upper bound: batching only removes work); so is a ':cf0'
               configuration (guard 23:30 M5, --critic_fresh 0: re-used critic rollouts only remove work).
Assumptions are printed and recorded (RHO 0.05 and MARGIN 1.15 both signed by Fable 22:30, E, copy_s, forecast_s, misc_s); any
missing measurement -> exit 2 with the list of what is missing (no guess). Also printed (information only): the cumulative billed
minutes of the whole list.
Exit 0 = fits (billed <= --cap_min); 2 = does not fit, or cannot forecast (refuse unbilled).
  python scripts/wan_s2_wall_forecast.py --rehearsal runs/dryrun/<sha256 of slurm/wan_s2_timing.sh>.json --configs "$CONFIGS"
  python scripts/wan_s2_wall_forecast.py --selftest
"""
import argparse, json, os, sys

RHO = 0.05          # attention share per plane of context: Wan 1.3B (d 1536, ffn 8960) at 512 tokens / plane -> ~0.037 (FLOP count), rounded up
MARGIN = 1.15
WINDOW = 4          # mrv/wan_causal.py WINDOW (finished planes attended)
PARTS = ("student_rollout_grad", "real_score_fwd", "fake_score_fwd_nograd", "student_bwd", "student_opt", "critic_rollout_nograd",
         "critic_fwd_bwd", "critic_opt")


def w(c, rho=RHO):
    return 1.0 + rho * c


def exit_substeps(S, stop_at_exit):
    return (S + 1) / 2.0 if stop_at_exit else float(S)


def rollout_work(lead, PL, S, stop_at_exit, rho=RHO, window=WINDOW):
    """sum over the rollout's forward calls of w(context planes) for one window"""
    E = exit_substeps(S, stop_at_exit)
    tot = 0.0
    for i in range(lead + PL):
        c = min(i, window) + 1
        tot += (S if i < lead else E) * w(c, rho) + w(c, rho)   # substeps + the commit
    return tot


def scored_grad_work(lead, PL, rho=RHO, window=WINDOW):
    return sum(w(min(i, window) + 1, rho) for i in range(lead, lead + PL))


def work(s, rho=RHO):
    """plane-forward work per generator update for each part; s: dict with acc, lead, planes, S, stop_at_exit, real_passes, critic_steps"""
    acc, lead, PL, S, K = s["acc"], s["lead"], s["planes"], s["S"], s["critic_steps"]
    roll = rollout_work(lead, PL, S, s["stop_at_exit"], rho)
    bid = PL * w(PL, rho)
    return {"student_rollout_grad": acc * roll, "real_score_fwd": acc * s["real_passes"] * bid, "fake_score_fwd_nograd": acc * bid,
            "student_bwd": acc * scored_grad_work(lead, PL, rho), "student_opt": 1.0, "critic_rollout_nograd": K * acc * roll,
            "critic_fwd_bwd": K * acc * bid, "critic_opt": float(K)}


def real_cycle(parts_s, s_tiny, s_real, rho=RHO, speed=1.0, counted=None):
    """-> (seconds per generator update at the real settings, per-part breakdown, missing parts). counted: the tiny row's counted
    rollout work per part (exits actually drawn) replacing the expected work of those parts"""
    wt, wr = work(s_tiny, rho), work(s_real, rho)
    for k, v in (counted or {}).items():
        if k in wt and isinstance(v, (int, float)) and v > 0:
            wt[k] = float(v)
    miss = [p for p in PARTS if wr[p] > 0 and (p not in parts_s or wt[p] <= 0)]
    if miss:
        return None, {}, miss
    br = {p: parts_s[p] / wt[p] * wr[p] / speed for p in PARTS if wr[p] > 0}
    return sum(br.values()), {k: round(v, 2) for k, v in br.items()}, []


def tiny_settings(t, cfg):
    return {"acc": int(cfg["global_batch"]) // int(t.get("micro", 1)), "lead": int(cfg["lead_in"]), "planes": int(t["planes"]), "S": len(t["substeps"]),
            "stop_at_exit": bool(t.get("stop_at_exit")), "real_passes": int(t.get("real_passes", 1)), "critic_steps": int(t["critic_steps"])}


def tiny_configs(t):
    return t.get("configs") or ([t] if "modes" in t else [])


def layout_rows(t):
    """{layout: last timed row's parts_s and the settings it ran with} from the rehearsal timing record (any configuration)"""
    out = {}
    for c in tiny_configs(t):
        for m, v in (c.get("modes") or {}).items():
            rows = v.get("rows") or []
            if rows and "oom" not in v and "error" not in v:
                if m.endswith(("_nb", "_cf0")):
                    continue   # a batched-no-grad / critic_fresh-0 rehearsal row never prices the plan's method
                out[m] = {"parts_s": rows[-1]["parts_s"], "settings": tiny_settings(t, c), "setup_s": v.get("setup_s"), "rep": rows[-1].get("rep"),
                          "counted": rows[-1].get("counted_rollout_work"), "exits_drawn": rows[-1].get("exits_drawn"),
                          "warmup_s": v.get("warmup_s") or 0.0, "config": c.get("name") or f"b{c.get('global_batch')}_lead{c.get('lead_in')}"}
    return out


DEFAULT_CONFIGS = "16:2:shared,16:2:shared:cf0,16:2:shared:nb,8:2:shared,16:0:shared,16:0:separate,8:2:separate"


def parse_configs(s):
    """'16:2:shared,16:2:shared:nb,16:2:shared:cf0' -> [(16, 2, 'shared', False, False), (16, 2, 'shared', True, False),
    (16, 2, 'shared', False, True)]"""
    out = []
    for item in [x.strip() for x in s.split(",") if x.strip()]:
        parts = item.split(":")
        if len(parts) not in (3, 4) or (len(parts) == 4 and parts[3] not in ("nb", "cf0")):
            raise SystemExit(f"--configs item {item!r} is not global_batch:lead_in:roles[:nb|:cf0]")
        opt = parts[3] if len(parts) == 4 else ""
        out.append((int(parts[0]), int(parts[1]), parts[2], opt == "nb", opt == "cf0"))
    return out


def ckey(gb, li, roles, nb, cf0=False):
    return f"{gb}:{li}:{roles}" + (":nb" if nb else "") + (":cf0" if cf0 else "")


def forecast(reh, configs, real, reps, warm, cap_min, rho=RHO, margin=MARGIN, copy_s=60.0, forecast_s=15.0, misc_s=60.0,
             extra_stage=(), warm_windows=1):
    """reh: {"tiny": timing record, "stage": stage record, "gpu": name}; real: real settings minus acc / lead (planes, S, stop_at_exit,
    real_passes, critic_steps, micro). -> record (decision, breakdown, assumptions, missing)"""
    t, st = reh.get("tiny") or {}, reh.get("stage") or {}
    miss = []
    stage_walls = [x for x in [st.get("wall_s")] + [e.get("wall_s") for e in extra_stage] if isinstance(x, (int, float))]
    if not stage_walls:
        miss.append("stage-in: no Wan-only stage record wall_s (rehearsal 'stage' / --stage_records)")
    ld = t.get("load") or {}
    if not all(isinstance(ld.get(k), (int, float)) for k in ("import_s", "build_s")):
        miss.append("model load: the rehearsal timing record has no load.import_s / load.build_s (made by an older timing script)")
    rows = layout_rows(t)
    if "shared" not in rows:
        miss.append("cycle: no shared-layout row in the rehearsal timing record")
    if miss:
        return {"decision": "REFUSE", "exit": 2, "missing": miss}
    stage_s = max(stage_walls)
    load_s = ld["import_s"] + ld["build_s"]
    sep_rehearsed = "separate" in rows
    lines, cum, items = [], 0.0, []
    for cfg in configs:   # 4-tuples (gb, li, roles, nb) or 5-tuples (+ cf0)
        gb, li, roles, nb = cfg[:4]
        cf0 = bool(cfg[4]) if len(cfg) > 4 else False
        cfg_s = 0.0
        for m in (["shared", "separate"] if roles == "both" else [roles]):
            src = rows[m] if m in rows else rows["shared"]
            acc = gb // real.get("micro", 1)
            s_real = {**real, "acc": acc, "lead": li}
            cyc, br, mp = real_cycle(src["parts_s"], src["settings"], s_real, rho, 1.0, src.get("counted"))
            if mp:
                return {"decision": "REFUSE", "exit": 2, "missing": [f"cycle parts {mp} missing in the rehearsal {m} row"]}
            setup = (src.get("setup_s") or 0.0) if m in rows else (rows["shared"].get("setup_s") or 0.0) + copy_s
            wup = warm_windows * cyc / max(1, acc) + (src.get("warmup_s") or 0.0)
            lay_s = (warm + reps) * cyc + wup + setup
            cfg_s += lay_s
            items.append({"config": ckey(gb, li, roles, nb, cf0), "layout": m, "cycle_real_s": round(cyc, 1), "cycles": warm + reps, "setup_s": round(setup, 1),
                          "warmup_s": round(wup, 1), "layout_s": round(lay_s, 1), "parts_real_s": br,
                          "priced_from": (m if m in rows else "shared (separate NOT rehearsed)") + (" (batched no-grad priced as the plain method: upper bound)" if nb else "")
                                         + (" (critic_fresh 0 priced as the plain method: upper bound)" if cf0 else ""),
                          "work_basis": "counted exits" if src.get("counted") else "expected exits",
                          "rehearsal_row": {"config": src["config"], "rep": src["rep"], "exits_drawn": src.get("exits_drawn")}})
        cum += cfg_s
        lines.append({"config": ckey(gb, li, roles, nb, cf0), "config_s": round(cfg_s, 1),
                      "cum_billed_min": round(margin * (stage_s + load_s + cum + forecast_s + misc_s) / 60, 1)})
    first_s = lines[0]["config_s"] if lines else 0.0
    raw = stage_s + load_s + first_s + forecast_s + misc_s
    billed_min = margin * raw / 60
    ok = bool(lines) and billed_min <= cap_min
    return {"decision": "GO" if ok else "REFUSE", "exit": 0 if ok else 2, "billed_min": round(billed_min, 1), "cap_min": cap_min,
            "gate": "first configuration only, at speed 1.0 (Fable 22:30 item 1); later layouts check the job's own clock",
            "first_config": lines[0]["config"] if lines else None,
            "raw_s": {"stage_in_s": round(stage_s, 1), "model_load_s": round(load_s, 1), "first_config_s": round(first_s, 1), "forecast_s": forecast_s, "misc_s": misc_s},
            "whole_list_billed_min_info": round(margin * (stage_s + load_s + cum + forecast_s + misc_s) / 60, 1),
            "per_config": lines, "per_layout": items,
            "assumptions": {"margin": margin, "rho_attention_per_context_plane": rho, "exit_substeps_E": exit_substeps(real["S"], real["stop_at_exit"]),
                            "speed_rehearsal_to_target": 1.0, "speed_source": "fixed 1.0 (Fable 22:30: no speed ratio in the gate)", "warm_windows": warm_windows,
                            "separate_layout": "rehearsed" if sep_rehearsed else f"NOT rehearsed: priced as shared + {copy_s} s for two deep copies",
                            "rehearsal_gpu": reh.get("gpu"), "warm_rep_priced_as_timed": True, "real_settings": real, "reps": reps, "warm": warm}}


def selftest():
    res = []
    t = lambda name, cond: res.append((name, bool(cond)))
    t("rollout work, 2 planes, 2 substeps, stop at exit, no lead-in (rho 0): 2 x 1.5 + 2 commits = 5", abs(rollout_work(0, 2, 2, True, 0.0) - 5.0) < 1e-12)
    t("rollout work, lead-in 1: + 2 substeps + 1 commit = 8 (rho 0)", abs(rollout_work(1, 2, 2, True, 0.0) - 8.0) < 1e-12)
    t("context weight: plane 6 attends min(6, 4) + 1 = 5 planes", abs(rollout_work(7, 0, 1, False, 1.0) - 2 * sum(1 + min(i, 4) + 1 for i in range(7))) < 1e-9)
    s_t = {"acc": 2, "lead": 1, "planes": 2, "S": 2, "stop_at_exit": True, "real_passes": 1, "critic_steps": 1}
    s_r = {"acc": 16, "lead": 2, "planes": 5, "S": 4, "stop_at_exit": True, "real_passes": 1, "critic_steps": 5}
    parts = {p: 1.0 for p in PARTS}
    cyc, br, mp = real_cycle(parts, s_t, s_r, 0.0)
    want = (16 * (2 * 4 + 5 * 2.5 + 7) / (2 * 8)) * 1 + 16 * 5 / (2 * 2) * 2 + 16 * 5 / (2 * 2) + 1 + 5 * 16 * (2 * 4 + 5 * 2.5 + 7) / (2 * 8) + 5 * 16 * 5 / (2 * 2) + 5
    t("real cycle = sum of unit x real work (rho 0, every tiny part 1 s)", not mp and abs(cyc - want) < 1e-9)
    t("a missing part -> listed, no number", real_cycle({"student_opt": 1.0}, s_t, s_r)[2] != [])
    tiny = {"planes": 2, "substeps": [1000, 400], "stop_at_exit": True, "real_passes": 1, "critic_steps": 1, "micro": 1, "load": {"import_s": 10.0, "build_s": 50.0},
            "configs": [{"name": "b2_lead1_shared", "global_batch": 2, "lead_in": 1, "modes": {"shared": {"rows": [{"rep": 0, "parts_s": parts}, {"rep": 1, "parts_s": parts}], "setup_s": 1.0}}}]}
    reh = {"tiny": tiny, "stage": {"wall_s": 100.0}, "gpu": "test"}
    real = {"planes": 5, "S": 4, "stop_at_exit": True, "real_passes": 1, "critic_steps": 5, "micro": 1}
    r = forecast(reh, [(16, 2, "shared", False)], real, 2, 0, 50.0, rho=0.0, warm_windows=1)
    raw = 100.0 + 60.0 + 2 * want + want / 16 + 1.0 + 15.0 + 60.0
    t("billed = 1.15 x (stage + load + reps x cycle + ONE warm-up window (cycle / ACC) + setup + forecast + misc)", abs(r["billed_min"] - round(1.15 * raw / 60, 1)) < 1e-9)
    t("fits -> GO exit 0", r["exit"] == 0 and r["decision"] == "GO")
    r = forecast(reh, [(16, 2, "shared", False)] + [(16, 2, "shared", False)] * 40, real, 2, 0, 50.0, rho=0.0)
    t("ONLY the first configuration gates: a long list after it still GO, every later layout priced for the clock check",
      r["exit"] == 0 and len(r["per_layout"]) == 41 and r["whole_list_billed_min_info"] > 50)
    r = forecast(reh, [(16, 2, "shared", False)], real, 2, 0, 1.0, rho=0.0)
    t("first configuration above the cap -> REFUSE exit 2", r["exit"] == 2)
    r = forecast(reh, [(16, 0, "both", False)], real, 2, 0, 50.0, rho=0.0)
    t("separate not rehearsed -> priced as shared + copy allowance, said so", r["per_layout"][1]["priced_from"].startswith("shared")
      and r["per_layout"][1]["setup_s"] == 61.0)
    tiny_c = {**tiny, "configs": [{**tiny["configs"][0], "modes": {"shared": {**tiny["configs"][0]["modes"]["shared"],
              "rows": [{"rep": 1, "parts_s": parts, "counted_rollout_work": {"student_rollout_grad": 2 * 7.0, "critic_rollout_nograd": 2 * 7.0}}]}}}]}
    rc_ = forecast({**reh, "tiny": tiny_c}, [(16, 2, "shared", False)], real, 2, 0, 50.0, rho=0.0)
    re_ = forecast(reh, [(16, 2, "shared", False)], real, 2, 0, 50.0, rho=0.0)
    t("counted exits (the tiny row drew the smaller exit: work 14 < expected 16) -> a dearer real rollout unit, said so",
      rc_["per_layout"][0]["parts_real_s"]["student_rollout_grad"] > re_["per_layout"][0]["parts_real_s"]["student_rollout_grad"]
      and rc_["per_layout"][0]["work_basis"] == "counted exits")
    r = forecast(reh, [(16, 2, "shared", True)], real, 2, 0, 50.0, rho=0.0)
    t("':nb' priced as the plain method (upper bound), keyed '16:2:shared:nb'", r["per_layout"][0]["config"] == "16:2:shared:nb"
      and abs(r["per_layout"][0]["layout_s"] - re_["per_layout"][0]["layout_s"]) < 1e-9)
    r = forecast({"tiny": {**tiny, "load": {}}, "stage": {}}, [(16, 2, "shared", False)], real, 2, 0, 50.0)
    t("no stage / load measurement -> REFUSE exit 2 with both named", r["exit"] == 2 and len(r["missing"]) == 2)
    return all(ok for _, ok in res), res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--rehearsal", default="", help="the dry-run record (runs/dryrun/<script sha>.json, embeds the tiny timing + stage records)")
    p.add_argument("--tiny_timing", default="", help="override: the rehearsal's timing JSON"); p.add_argument("--stage_record", default="")
    p.add_argument("--stage_records", nargs="*", default=[], help="more Wan-only stage records (worst wall_s is used)")
    p.add_argument("--configs", default=DEFAULT_CONFIGS)
    p.add_argument("--reps", type=int, default=2); p.add_argument("--warm", type=int, default=0, help="untimed FULL warm-up cycles (old form)")
    p.add_argument("--warm_windows", type=int, default=1, help="untimed warm-up windows per layout (Fable 22:30: one)")
    p.add_argument("--planes", type=int, default=5); p.add_argument("--substeps", default="1000,857,667,400")
    p.add_argument("--stop_at_exit", type=int, default=1); p.add_argument("--real_passes", type=int, default=1)
    p.add_argument("--critic_steps", type=int, default=5); p.add_argument("--micro", type=int, default=1)
    p.add_argument("--cap_min", type=float, default=50.0); p.add_argument("--rho", type=float, default=RHO); p.add_argument("--margin", type=float, default=MARGIN)
    p.add_argument("--copy_s", type=float, default=60.0)
    p.add_argument("--forecast_s", type=float, default=15.0); p.add_argument("--misc_s", type=float, default=60.0)
    p.add_argument("--out", default=""); p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)
    if a.selftest:
        ok, res = selftest()
        for name, good in res:
            print(f"WAN_S2_WALL_SELFTEST {'ok' if good else 'FAIL'} {name}")
        print("WAN_S2_WALL_SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    ld = lambda f: json.load(open(f)) if f and os.path.exists(f) else None
    R = ld(a.rehearsal) or {}
    reh = {"tiny": ld(a.tiny_timing) or R.get("tiny_timing"), "stage": ld(a.stage_record) or R.get("stage_record"), "gpu": R.get("gpu")}
    extra = [x for x in (ld(f) for f in a.stage_records) if x]
    real = {"planes": a.planes, "S": len(a.substeps.split(",")), "stop_at_exit": bool(a.stop_at_exit), "real_passes": a.real_passes,
            "critic_steps": a.critic_steps, "micro": a.micro}
    rec = forecast(reh, parse_configs(a.configs), real, a.reps, a.warm, a.cap_min, a.rho, a.margin, a.copy_s, a.forecast_s, a.misc_s, extra, a.warm_windows)
    rec.update(rehearsal=a.rehearsal, configs=a.configs)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(rec, open(a.out, "w"), indent=1, default=str)
    if rec.get("missing"):
        print("WAN_S2_WALL REFUSE (cannot forecast; unbilled exit 2). Missing:"); [print("  -", m) for m in rec["missing"]]
        return 2
    print("WAN_S2_WALL assumptions:", json.dumps(rec["assumptions"], default=str))
    print(f"WAN_S2_WALL stage-in {rec['raw_s']['stage_in_s']} s + model load {rec['raw_s']['model_load_s']} s + forecast {a.forecast_s} s + misc {a.misc_s} s")
    for x in rec["per_layout"]:
        print(f"WAN_S2_WALL {x['config']} {x['layout']}: cycle {x['cycle_real_s']} s x {x['cycles']} + warm-up {x['warmup_s']} s + setup {x['setup_s']} s "
              f"= {x['layout_s']} s (priced from {x['priced_from']}; {x['work_basis']}; parts {x['parts_real_s']})")
    for x in rec["per_config"]:
        print(f"WAN_S2_WALL (information) after {x['config']}: cumulative billed {x['cum_billed_min']} min")
    print(f"WAN_S2_WALL {rec['decision']}: FIRST configuration {rec['first_config']} billed {rec['billed_min']} min = {a.margin} x "
          f"{sum(rec['raw_s'].values()):.0f} s vs cap {a.cap_min} min (speed 1.0); later layouts check the job's own clock (SKIPPED_FOR_TIME if they do not fit)")
    return rec["exit"]


if __name__ == "__main__":
    sys.exit(main())
