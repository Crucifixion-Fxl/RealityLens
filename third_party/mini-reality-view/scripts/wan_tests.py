"""CPU tests of the S1 planning rules (mrv/wan_plan.py; Astra items 3, 11, 12). Plain python3, no torch:
  python3 scripts/wan_tests.py      -> 'WAN_TESTS FAILS=0'
Soft reject (ok False, hard False, manifest seq changes) stays inside one codec stream but no training clip covers it; a hard
tick and a tick-id gap restart the stream; a short tail gets an overlapping window; candidates are counted; window borders /
swap snapping; the S1 decision rules (12k floor, extension band, final bar); the ledger charges preempted work.
"""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_plan as WP

FAILS = 0


def check(name, cond, info=""):
    global FAILS
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info and not cond else ""))
    FAILS += int(not cond)


# --- segments ---------------------------------------------------------------------------------------------------------
n = 100
ticks = list(range(n)); hard = [False] * n; ok = [True] * n
ok[20] = False                       # soft reject (offset-only): stream continues
hard[70] = True                      # hard break
ticks2 = ticks[:85] + [t + 3 for t in ticks[85:]]  # tick-id gap between positions 84 and 85
segs = WP.segments(ticks2, hard)
check("soft reject stays inside one segment", segs[0] == list(range(0, 70)), segs[0][:3])
check("hard tick breaks and is excluded", 70 not in sum(segs, []) and segs[1][0] == 71)
check("tick gap breaks", segs[1] == list(range(71, 85)) and segs[2] == list(range(85, 100)), [s[:2] for s in segs])

# --- streams / candidates -------------------------------------------------------------------------------------------
specs = WP.stream_specs(segs, phases=4, clip_latents=5)
check("streams only for segments with >= 1 + 5 latents", all(sp["seg"] == 0 for sp in specs) and len(specs) == 4, specs)
check("stream frames 4L-3 inside the segment", all(sp["pos0"] + sp["n_frames"] <= 70 for sp in specs))
mids = WP.mid_candidates(specs, ok, hard, 5)
cover = lambda sp, j0: range(sp["pos0"] + 4 * j0 - 3, sp["pos0"] + 4 * j0 + 17)
check("no mid clip covers the soft reject", all(20 not in cover(specs[k], j0) for k, j0 in mids), mids[:4])
check("mid clips exist and start at j0 >= 1", len(mids) > 0 and all(j0 >= 1 for _, j0 in mids))
check("every mid clip covers 20 ticks", all(len(cover(specs[k], j0)) == 20 for k, j0 in mids))
starts = WP.start_candidates(segs, ok, hard, frames=17, stride=4)
check("true starts avoid the soft reject and fit in a segment", all(not (s <= 20 < s + 17) for s in starts)
      and all(any(s in sg and s + 16 in sg for sg in segs) for s in starts), starts)
check("true starts on the stride grid", all(s % 4 == 0 for s in starts))
# brute-force count: phase streams of segment 0 (70 ticks): L = 18, 17, 17, 17; clips j0 = 1..L-5 whose 20 ticks avoid tick 20
bf = sum(1 for sp_ in specs for j0 in range(1, sp_["L"] - 4) if 20 not in cover(sp_, j0))
check("candidate count matches brute force", len(mids) == bf and bf > 0, (len(mids), bf))
check("true-start count", starts == [0, 24, 28, 32, 36, 40, 44, 48, 52], starts)

# --- spans / slots -----------------------------------------------------------------------------------------------------
sp = WP.latent_spans(5, True)
check("true-start spans: 17 distinct frames", sorted(set(sum(sp, []))) == list(range(17)) and sp[0] == [0, 0, 0, 0])
check("mid spans: 20 frames", sum(WP.latent_spans(5, False), []) == list(range(20)))
check("token slots", WP.token_slots([1, 2, 3, 4], "last") == [4] and WP.token_slots([1, 2, 3, 4], "ends") == [1, 4] and WP.token_slots([0, 0, 0, 0], "ends") == [0, 0])

# --- windows / short tail / swap snapping --------------------------------------------------------------------------
w = WP.plan_windows(13, 5)
check("tail window overlaps and keeps only new latents", w == [(0, 5, 0), (5, 10, 5), (8, 13, 10)], w)
check("short stream: one window", WP.plan_windows(3, 5) == [(0, 3, 0)])
check("whole-segment window", WP.plan_windows(9, 0) == [(0, 9, 0)])
check("every latent produced exactly once", sorted(sum([list(range(n0, w1)) for _, w1, n0 in WP.plan_windows(23, 5)], [])) == list(range(23)))
seg_short = list(range(7))  # short tail segment of 7 ticks -> 3 latents (frames 9, two padded)
check("short tail: latents cover all ticks", 4 * (1 + -(-(len(seg_short) - 1) // 4)) - 3 >= len(seg_short))
ff = WP.window_first_frames(13, 5)
check("window first frames", ff == [0, 17, 37], ff)
s = WP.snap_swap([list(range(100))], 50, 5)
check("swap snapped to the next window start", s == 57, s)

# --- decisions ---------------------------------------------------------------------------------------------------------
def cmp(car, road=0.50, roadA=0.49, idr=-0.2, wr=-0.2, cp=True):
    return {"drives": 6, "runs": 12, "unpaired_drives": [], "cold_ref": "B", "car_f1": {"A": car, "B": 0.4456},
            "road_iou": {"A": road, "B": roadA}, "ID": {"rel": idr, "can_pass": cp}, "W": {"rel": wr, "can_pass": cp}}
PROD = WP.production_ok({"timing": False, "recipe": {"batch": 8, "overfit": 0}, "args": {"kind": ""}})
MODES = {"ok": True, "why": []}
D = lambda c, st, stage, sw=True, prod=PROD, modes=MODES, prior=None: WP.decide_s1(c, st, stage, {"ok": sw, "blocked": [], "donor_f1": 0.5,
                                                                                                  "receiver_f1": 0.2}, prod, modes, prior)
check("production checkpoint ok", PROD["ok"], PROD)
check("batch 4 is not production", not WP.production_ok({"timing": False, "recipe": {"batch": 4, "overfit": 0}, "args": {}})["ok"])
check("timing / overfit / resume_test kinds are not production",
      not any(WP.production_ok(m)["ok"] for m in ({"timing": True, "recipe": {"batch": 8}}, {"recipe": {"batch": 8, "overfit": 8}},
                                                  {"recipe": {"batch": 8}, "args": {"kind": "resume_test"}})))
check("below 12k: unresolved", D(cmp(0.50), 11999, "24h")["verdict"].startswith("unresolved"))
check("24h pass", D(cmp(0.46), 12000, "24h")["verdict"].startswith("PASS"))
check("24h extension band", D(cmp(0.43), 14000, "24h")["verdict"].startswith("EXTEND"))
check("24h extension band lower edge 0.4156", D(cmp(0.4156), 14000, "24h")["verdict"].startswith("EXTEND"))
check("24h below band: stop", D(cmp(0.41), 14000, "24h")["verdict"].startswith("STOP"))
check("24h band but W fails: stop", D(cmp(0.43, wr=-0.05), 14000, "24h")["verdict"].startswith("STOP"))
check("24h band but swap fails: stop", D(cmp(0.43), 14000, "24h", sw=False)["verdict"].startswith("STOP"))
check("24h read only once", D(cmp(0.46), 14000, "24h", prior="EXTEND 12 h")["verdict"].startswith("INVALID"))
check("24h needs a production checkpoint", D(cmp(0.46), 14000, "24h", prod={"ok": False, "why": ["batch 4"]})["verdict"].startswith("INVALID"))
check("24h needs the four full-length modes", D(cmp(0.46), 14000, "24h", modes={"ok": False, "why": ["tokens missing"]})["verdict"].startswith("INVALID"))
check("final without EXTEND: invalid", D(cmp(0.46), 20000, "final")["verdict"].startswith("INVALID"))
check("final without EXTEND (prior STOP): invalid", D(cmp(0.46), 20000, "final", prior="STOP -> re-council")["verdict"].startswith("INVALID"))
check("final in band: stop (bar stays 0.4456)", D(cmp(0.44), 20000, "final", prior="EXTEND 12 h")["verdict"].startswith("STOP"))
check("final pass", D(cmp(0.45), 20000, "final", prior="EXTEND 12 h")["verdict"].startswith("PASS"))
check("road below A fails", not D(cmp(0.46, road=0.48), 12000, "24h")["all_pass"])
check("ineligible ID fails", not D(cmp(0.46, cp=False), 12000, "24h")["all_pass"])
check("NaN car F1 fails", not D(cmp(float("nan")), 12000, "24h")["all_pass"])
check("incomplete panel fails", not D({**cmp(0.46), "runs": 11}, 12000, "24h")["all_pass"])
check("check stage gives no verdict", D(cmp(0.46), 12000, "check")["verdict"].startswith("informational"))
SW_OK = {"ok": True, "blocked": [], "donor_f1": 0.5, "receiver_f1": 0.2}
DS = lambda c, st, stage, sw, prior=None: WP.decide_s1(c, st, stage, sw, PROD, MODES, prior)
check("passing quality + ZERO swap runs at 12k -> INVALID, not STOP (Astra repro)",
      DS(cmp(0.46), 12000, "24h", {"ok": False, "blocked": ["run ids: 0 runs over 0 drives"], "donor_f1": float("nan"), "receiver_f1": float("nan")})["verdict"].startswith("INVALID"))
check("blocked swap evidence -> INVALID", DS(cmp(0.41), 14000, "24h", {**SW_OK, "ok": False, "blocked": ["windows differ"]})["verdict"].startswith("INVALID"))
check("missing swap (None) -> INVALID", DS(cmp(0.46), 14000, "24h", None)["verdict"].startswith("INVALID"))
check("complete swap evidence that misses the rule -> STOP", DS(cmp(0.46), 14000, "24h", {**SW_OK, "ok": False})["verdict"].startswith("STOP"))
check("complete evidence below thresholds -> STOP", DS(cmp(0.40), 14000, "24h", SW_OK)["verdict"].startswith("STOP"))
check("incomplete compare panel -> INVALID", DS({**cmp(0.46), "runs": 11}, 14000, "24h", SW_OK)["verdict"].startswith("INVALID"))
check("final with blocked swap -> INVALID", DS(cmp(0.46), 20000, "final", {**SW_OK, "blocked": ["x"]}, "EXTEND 12 h")["verdict"].startswith("INVALID"))


def swaprun(df=0.5, rf=0.2, frames=20, wm=True, excl=False, rec=True, start=0):
    return {"donor_f1": df, "receiver_f1": rf, "donor_frames": frames, "receiver_frames": frames, "windows_match": wm,
            "lag": {"excluded": excl, "recovered": rec, "start": start if rec else None}}
RUNS = {f"scene-{d:04d}_s{sd}": swaprun() for d in range(6) for sd in (0, 1)}
check("donor following on full paired evidence", WP.donor_following(RUNS)["ok"], WP.donor_following(RUNS))
check("swap: missing run id blocks", not WP.donor_following({k: v for k, v in list(RUNS.items())[1:]})["ok"])
check("swap: one drive and one lag value does not pass", not WP.donor_following({"scene-0000_s0": swaprun()})["ok"])
check("swap: mismatched windows block", not WP.donor_following({**RUNS, "scene-0003_s1": swaprun(wm=False)})["ok"])
check("swap: unequal frames block", not WP.donor_following({**RUNS, "scene-0002_s0": {**swaprun(), "receiver_frames": 19}})["ok"])
check("swap: zero frames block", not WP.donor_following({**RUNS, "scene-0002_s0": swaprun(frames=0)})["ok"])
check("swap: a drive without lag evidence blocks",
      not WP.donor_following({**RUNS, "scene-0004_s0": swaprun(excl=True), "scene-0004_s1": swaprun(excl=True)})["ok"])
r_ = WP.donor_following({**RUNS, "scene-0004_s0": swaprun(excl=True)})
check("swap: exclusions reported, other seed carries the drive", r_["ok"] and r_["lag_excluded_runs"] == ["scene-0004_s0"], r_)
nr = {k: (swaprun(rec=False) if i < 7 else v) for i, (k, v) in enumerate(RUNS.items())}
check("swap: non-recoveries count as infinity", WP.donor_following(nr)["median_lag_start"] == float("inf") and not WP.donor_following(nr)["ok"])
check("swap: margin 0.10 not met", not WP.donor_following({k: swaprun(df=0.29, rf=0.2) for k in RUNS})["ok"])
check("swap: margin met with room", WP.donor_following({k: swaprun(df=0.31, rf=0.20) for k in RUNS})["ok"])

# --- Astra S1c repro fixtures ----------------------------------------------------------------------------------------
c_inel = {**cmp(0.46), "ID": {"rel": -0.2, "can_pass": False}}
check("S1c repro 1: complete swap, passing F1, finite ID gain but ID can_pass False -> INVALID, not STOP",
      DS(c_inel, 12000, "24h", SW_OK)["verdict"].startswith("INVALID") and "eligible" in DS(c_inel, 12000, "24h", SW_OK)["verdict"])
check("S1c: W can_pass False -> INVALID", DS({**cmp(0.40), "W": {"rel": -0.2, "can_pass": False}}, 14000, "24h", SW_OK)["verdict"].startswith("INVALID"))
rcv = {"name": "r", "ticks": list(range(150)), "ok": [True] * 150, "hard": [False] * 150}
dnr = {"name": "d", "ticks": list(range(150)), "ok": [i >= 77 for i in range(150)], "hard": [False] * 150}
pfr = WP.swap_preflight(rcv, dnr, W=5, swap_at=50)
check("S1c repro 2: swap at 57, donor accepted only from the next restart (77) -> 0 scorer lag windows, preflight fails",
      pfr["swap_pos"] == 57 and pfr["first_reset"] == 77 and pfr["lag_windows"] == 0 and not pfr["ok"], pfr)
pfo = WP.swap_preflight(rcv, {**dnr, "ok": [True] * 150}, W=5, swap_at=50)
check("S1c: scorer lag range = (swap, first restart) exclusive of restarts: 15 windows between 57 and 77", pfo["lag_windows"] == 15 and pfo["ok"], pfo)
pfa = WP.swap_preflight({**rcv, "ok": [i < 57 for i in range(150)]}, {**dnr, "ok": [True] * 150}, W=5, swap_at=50)
check("S1c: receiver not accepted after the swap -> no common frames -> fails", pfa["common_frames"] == 0 and not pfa["ok"], pfa)

# --- Astra S1d repro fixtures ----------------------------------------------------------------------------------------
import re as _re
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wan_rollout.py")).read()
check("rollout option mirror == scripts/wan_rollout.py options", _re.findall(r'add_argument\("--([a-z_0-9]+)"', _src) == WP.ROLLOUT_OPTIONS,
      _re.findall(r'add_argument\("--([a-z_0-9]+)"', _src))
w1, ex1 = WP.parse_rollout_extra(["--window=1"])
check("S1d repro 3: '--window=1' resolves to window_latents 1 for BOTH preflight and rollout", w1 == 1 and ex1 == ["--window_latents", "1"], (w1, ex1))
check("S1d: preflight at the parsed width (1) has the rollout's lag windows, not width 5's",
      WP.swap_preflight(rcv, {**dnr, "ok": [True] * 150}, W=w1, swap_at=50)["lag_windows"] != pfo["lag_windows"])
w5, ex5 = WP.parse_rollout_extra(["--steps", "20", "--cfg=2"])
check("rollout extras canonicalised with an explicit default width", w5 == 5 and ex5 == ["--steps", "20", "--cfg", "2.0", "--window_latents", "5"], ex5)
for bad_ in (["--max_t=10"], ["--sw"], ["--cond", "guide"], ["--drive", "x"], ["--seeds", "0"], ["--donors", "x"], ["--out", "y"]):
    try:
        WP.parse_rollout_extra(bad_); ok_ = False
    except SystemExit:
        ok_ = True
    check(f"rollout extras: forbidden / abbreviated {bad_} refused", ok_)
FC_OK = {"donor_plan_ok": True, "donor_plan": {f"r{i}": {"donor": "d", "mode": "full", "n": None} for i in range(6)}, "panel_h_total": 2.2, "panel_h": 2.0,
         "panel_settings": {"window_latents": 5, "swap_at": 50}, "rollout_window_latents": 5}
check("S1d: reserve = measured total x panels", abs(WP.train_reserve_h(FC_OK, 1) - 2.2) < 1e-12)
for name_, fc_ in (("S1d repro 4: legacy panel_h only (2.0 h vs a 2.2 h panel)", {"panel_h": 2.0}),
                   ("S1d: plan with an omitted receiver", {**FC_OK, "donor_plan": {**FC_OK["donor_plan"], "r5": None}}),
                   ("S1d: plan of five receivers", {**FC_OK, "donor_plan": {f"r{i}": {"donor": "d"} for i in range(5)}}),
                   ("S1d: plan not ok", {**FC_OK, "donor_plan_ok": False}),
                   ("S1d: no measured total", {**FC_OK, "panel_h_total": None})):
    try:
        WP.train_reserve_h(fc_, 1); ok_ = False
    except SystemExit:
        ok_ = True
    check(f"{name_} -> train / extend refused", ok_)

# --- Astra S1e repro fixtures ----------------------------------------------------------------------------------------
FC5 = {**FC_OK, "panel_settings": {"window_latents": 5, "swap_at": 50}}
for name_, args_ in (("S1e repro 4a: --reserve_panels 0", (FC5, 0, None)), ("S1e: --reserve_panels -1", (FC5, -1, None)),
                     ("S1e repro 4a: --reserve_hours 0 below the measured 2.2 h", (FC5, 1, 0.0)),
                     ("S1e: --reserve_hours 1.0 below the measured 2.2 h", (FC5, 1, 1.0))):
    try:
        WP.production_reserve_h(*args_); ok_ = False
    except SystemExit:
        ok_ = True
    check(f"{name_} -> production refused", ok_)
check("S1e: an explicit reserve above the measured total is kept", abs(WP.production_reserve_h(FC5, 1, 3.0) - 3.0) < 1e-12)
check("S1e: default production reserve = measured total", abs(WP.production_reserve_h(FC5, 1, None) - 2.2) < 1e-12)
mkA = lambda n_, rej=(): {"ticks": list(range(n_)), "ok": [i not in rej for i in range(n_)], "hard": [False] * n_}
DRVE = {"A": mkA(200), "B": mkA(200, rej=range(50, 57)), "C": mkA(180), "D": mkA(180), "E": mkA(180), "F": mkA(180)}
p5, p2 = WP.plan_donors(DRVE, 5, 50), WP.plan_donors(DRVE, 2, 50)
sh = lambda pl: [r for r, v in pl["donors"].items() if v and v["mode"] == "shared"]
check("S1e repro 4b: both plans pass; width 5 needs no shared reference, width 2 needs one 180-tick reference",
      p5["ok"] and p2["ok"] and sh(p5) == [] and len(sh(p2)) == 1 and p2["donors"][sh(p2)[0]]["n"] == 180, (p5["donors"], p2["donors"]))
check("S1e: the shared reference is priced (2 seeds x 180 ticks + start)",
      abs(WP.panel_with_shared_h(2.0, p2["donors"], 0.5, 60) - (2.0 + (60 + 2 * 180 * 0.5) / 3600)) < 1e-9)
for w_ in (2, 1):
    try:
        WP.production_reserve_h(FC5, 1, None, window_latents=w_); ok_ = False
    except SystemExit:
        ok_ = True
    check(f"S1e: reserve priced for width 5 refused for a width-{w_} panel", ok_)
try:
    WP.production_reserve_h(FC5, 1, None, swap_at=60); ok_ = False
except SystemExit:
    ok_ = True
check("S1e: reserve priced for swap at 50 refused for swap at 60", ok_)
try:
    WP.production_reserve_h({k: v for k, v in FC_OK.items() if k != "panel_settings"}, 1, None); ok_ = False
except SystemExit:
    ok_ = True
check("S1e: legacy forecast without panel_settings refused", ok_)

# --- swap donor preflight (Astra / Neon 08:30) ---------------------------------------------------------------------------
mk = lambda n_, hard_at=(): {"ticks": list(range(n_)), "ok": [True] * n_, "hard": [i in hard_at for i in range(n_)]}
DRV = {"scene-0043": mk(109), "scene-0393": mk(200), "scene-0234": mk(200), "scene-0396": mk(200), "scene-0285": mk(190), "scene-0468": mk(200)}
pf = WP.swap_preflight({"name": "scene-0393", **DRV["scene-0393"]}, {"name": "scene-0043", **DRV["scene-0043"]})
check("preflight: shorter donor (0043 for 0393) fails", not pf["ok"] and not pf["full_length"], pf)
plan = WP.plan_donors(DRV)
check("donor plan: every receiver gets a donor at least as long (full mode here)", plan["ok"] and all(
      v["mode"] == "full" and len(DRV[v["donor"]]["ticks"]) >= len(DRV[r]["ticks"]) and v["donor"] != r for r, v in plan["donors"].items()), plan["donors"])
check("donor plan: chosen pairs pass windows / frames / lag", all(plan["checks"][r]["ok"] and plan["checks"][r]["windows_identical"]
                                                             and plan["checks"][r]["common_frames"] > 0 and plan["checks"][r]["lag_windows"] > 0 for r in DRV))
pf2 = WP.swap_preflight({"name": "a", **mk(200)}, {"name": "b", **mk(200, hard_at=(120,))})
check("preflight: donor hard tick after the swap changes windows -> fails", not pf2["windows_identical"] and not pf2["ok"], pf2)
pf3 = WP.swap_preflight({"name": "a", **mk(200)}, {"name": "b", **mk(200)}, has_key=lambda sc, t: sc != "b")
check("preflight: no donor keys -> no common frames / lag -> fails", pf3["common_frames"] == 0 and not pf3["ok"], pf3)
pl2 = WP.plan_donors({"x": mk(300), "y": mk(100), "z": mk(100)})
check("donor plan: longest drive falls back to SHARED mode at the longest donor's length",
      pl2["ok"] and pl2["donors"]["x"] == {"donor": "y", "mode": "shared", "n": 100} and pl2["donors"]["y"]["mode"] == "full", pl2["donors"])
check("donor plan: impossible when no donor passes", not WP.plan_donors({"x": mk(300), "y": mk(30)})["ok"])

# --- forecast (S1b item 5) --------------------------------------------------------------------------------------------
T_ = {"budget_h": 24.0, "used_h": 1.0, "done_kinds": {"timing"}, "wall_s": 2.0, "startup_s": 300.0, "probe_s": 30.0, "val_every": 500,
      "save_s": 20.0, "save_every": 500, "n_numbered": 10, "job_h": 12.0, "panel_h": 1.0, "n_panels": 2, "overfit_updates": 2000,
      "resume_updates": 32, "overfit_verdict_h": 0.2}
fc = WP.forecast_s1(T_)
exp_pend = (300 + 2000 * 2) / 3600 + 0.2 + (900 + 64) / 3600 + 2.0
exp_avail = 24 - 1 - exp_pend - 10 * 20 / 3600
check("forecast deducts overfit / resume test / panels / numbered saves", abs(fc["available_h"] - exp_avail) < 1e-3, fc)
exp_ups = int((exp_avail - 2 * 300 / 3600) * 3600 / (2.0 + 30 / 500 + 20 / 500))
check("forecast updates after job starts and recurring probes / saves", fc["updates"] == exp_ups and fc["training_jobs"] == 2, (fc, exp_ups))
check("forecast charges recurring overfit evals", abs(WP.forecast_s1({**T_, "overfit_evals_h": 0.5})["pending"]["overfit_h"] - (exp_pend - 2.0 - (900 + 64) / 3600 + 0.5)) < 1e-3)
check("forecast skips charged kinds", "overfit_h" not in WP.forecast_s1({**T_, "done_kinds": {"overfit", "resume_test"}})["pending"])
check("forecast floor flag", WP.forecast_s1({**T_, "wall_s": 7.0})["floor_12k_reachable"] is False)
check("panel cost", abs(WP.panel_cost_h(1000, 0.5, 60, 1.0, 120) - (5 * (60 + 500) + 8 * (120 + 1000)) / 3600) < 1e-9)

# --- joint dropout / overfit reading (Fable 07:30) ----------------------------------------------------------------------
import random as _r
_r.seed(0); U = [_r.random() for _ in range(200000)]
gd, td = WP.drop_masks(U, 0.10, 0.10, 0.10)
both = sum(1 for g_, t_ in zip(gd, td) if g_ and t_) / len(U); gm = sum(gd) / len(U); tm = sum(td) / len(U)
check("joint dropout: both 10 %, guide 20 %, tokens 20 %", abs(both - 0.10) < 0.005 and abs(gm - 0.20) < 0.005 and abs(tm - 0.20) < 0.005, (both, gm, tm))
gd0, td0 = WP.drop_masks(U[:1000], 0, 0, 0)
check("joint dropout: all zero shares drop nothing", not any(gd0) and not any(td0))
try:
    WP.drop_masks([0.5], 0.5, 0.4, 0.2); ok_ = False
except ValueError:
    ok_ = True
check("joint dropout: shares over 1 refused", ok_)
H = [(i * 100, 1.0 - 0.01 * i) for i in range(21)]
OS = lambda loss_ok, f1_ok, rt=True, fh=0.6, fn=0.1, hist=H, prior=0: WP.overfit_status(loss_ok, f1_ok, rt, fh, fn, hist, prior)
check("overfit: both gates -> PASS", OS(True, True) == "PASS")
check("overfit: loss missed, still falling -> NOT_REACHED", OS(False, False).startswith("NOT_REACHED"))
check("overfit: loss missed, placement passing -> NOT_REACHED", OS(False, True, hist=[(0, 1.0), (100, 1.0)]).startswith("NOT_REACHED"))
check("overfit: second NOT_REACHED for the same key -> FAIL", OS(False, True, prior=1).startswith("FAIL (second"))
check("overfit: loss flat and placement failing -> FAIL", OS(False, False, hist=[(i * 100, 0.5) for i in range(10)]) == "FAIL")
check("overfit: loss ok but placement failing -> FAIL", OS(True, False) == "FAIL")
check("overfit: no round-trip cars -> FAIL", OS(True, True, rt=False).startswith("FAIL"))
check("overfit: hybrid no better than no-inputs (+0.02) -> FAIL even with both gates", OS(True, True, fh=0.30, fn=0.29).startswith("FAIL (hybrid"))
check("overfit: hybrid exactly none + 0.02 -> FAIL", OS(True, True, fh=0.32, fn=0.30).startswith("FAIL (hybrid"))
check("overfit: hybrid clearly above none -> PASS", OS(True, True, fh=0.40, fn=0.30) == "PASS")
with tempfile.TemporaryDirectory() as td:
    gp = f"{td}/gates.jsonl"
    rc_ = {"rank": 32, "tok_ticks": "last", "use_tokens": True, "shift": 2.0, "sigma_dist": "shifted_uniform", "lr": 1e-4, "warmup": 500,
           "prompt_embed": "", "wan": "w", "batch": 8, "lists": "a", "p_drop_both": 0.1}
    k1 = WP.gate_key("c1", rc_, "b", "v", {"g": 1})
    check("gate key ignores lists / dropout", k1 == WP.gate_key("c1", {**rc_, "lists": "b", "p_drop_both": 0.0}, "b", "v", {"g": 1}))
    check("gate key binds code / recipe / guide version", len({k1, WP.gate_key("c2", rc_, "b", "v", {"g": 1}), WP.gate_key("c1", {**rc_, "rank": 16}, "b", "v", {"g": 1}),
                                                              WP.gate_key("c1", rc_, "b", "v", {"g": 2})}) == 4)
    check("no gate records -> train refused", not WP.gates_ok(gp, k1)[0])
    WP.gate_append(gp, {"kind": "overfit", "gate_key": k1, "status": "NOT_REACHED (x)"})
    check("one NOT_REACHED counted", WP.prior_not_reached(gp, k1) == 1 and WP.prior_not_reached(gp, "other") == 0)
    WP.gate_append(gp, {"kind": "overfit", "gate_key": k1, "status": "PASS"})
    check("overfit PASS alone is not enough", not WP.gates_ok(gp, k1)[0])
    WP.gate_append(gp, {"kind": "resume_test", "gate_key": "otherkey", "status": "PASS"})
    check("resume PASS for another key does not count", not WP.gates_ok(gp, k1)[0])
    WP.gate_append(gp, {"kind": "resume_test", "gate_key": k1, "status": "PASS"})
    check("overfit + resume PASS for the key -> train allowed", WP.gates_ok(gp, k1)[0])

# --- split membership (S1b item 2) --------------------------------------------------------------------------------------
LS = {"train": ["scene-0001", "scene-0002"], "dev": ["scene-0010"], "decision": ["scene-0100"], "final": ["scene-0200"]}
check("splits: train + dev accepted", WP.check_split_membership(["scene-0001", "scene-0010"], LS) == ["scene-0001", "scene-0010"])
for bad_, why in ((["scene-0100"], "sealed decision"), (["scene-0200"], "sealed final"), (["scene-9999"], "unknown scene")):
    try:
        WP.check_split_membership(bad_, LS); ok_ = False
    except SystemExit:
        ok_ = True
    check(f"splits: {why} refused", ok_)
try:
    WP.check_split_membership(["scene-0001"], LS, allowed=("dev",)); ok_ = False
except SystemExit:
    ok_ = True
check("splits: train drive refused where only dev is allowed", ok_)
check("splits: sealed allowed with unseal", WP.check_split_membership(["scene-0100"], LS, allowed=("dev",), unseal=True) == ["scene-0100"])

# --- ledger --------------------------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as td:
    path = f"{td}/ledger.jsonl"
    now = time.time()
    with open(path, "w") as f:  # j1 preempted (no end, stale beat), j2 finished, j4 still beating, torn last line
        f.write(json.dumps({"job": "j1", "kind": "train", "t0": now - 7200, "t": now - 7200, "beat_s": 60}) + "\n")
        f.write(json.dumps({"job": "j1", "kind": "train", "t0": now - 7200, "t": now - 3600, "beat_s": 60}) + "\n")
        f.write(json.dumps({"job": "j2", "kind": "panel", "t0": now - 1800, "t": now - 900, "beat_s": 60, "note": "end"}) + "\n")
        f.write(json.dumps({"job": "j4", "kind": "alloc_timing", "t0": now - 600, "t": now - 30, "beat_s": 60}) + "\n")
        f.write('{"job": "j3", "ki')
    L = WP.Ledger(path, "train", write=False)
    h = L.hours(live=False)
    exp = (3600 + 60) / 3600 + 0.25 + 600 / 3600
    check("ledger: preempted job charged its last interval, live job up to now, finished job exactly", abs(h - exp) < 2e-3, (h, exp))
    bk = L.by_kind()
    check("ledger by kind", abs(bk["train"] - (3660 / 3600)) < 1e-6 and abs(bk["panel"] - 0.25) < 1e-6 and abs(bk["alloc_timing"] - 600 / 3600) < 2e-3, bk)
    W_ = WP.Ledger(path, "panel", write=True); W_.start(); W_.stop()
    own = [json.loads(x) for x in open(path) if x.strip().startswith("{") and x.strip().endswith("}") and W_.job in x]
    check("ledger appends own beats after a torn line", len(own) >= 2 and own[-1].get("note") == "end", own)
    os.environ["WAN_LEDGER_OUTER"] = "1"
    R_ = WP.Ledger(path, "train"); n0 = sum(1 for _ in open(path)); R_.start(); R_.stop()
    check("ledger: inner processes under an outer allocation beat only read", sum(1 for _ in open(path)) == n0)
    del os.environ["WAN_LEDGER_OUTER"]


import subprocess as _sp, tempfile as _tf
# ---- Astra S1f 4a: production enforcement follows the run mode, not the --kind label
_src = open("scripts/train_wan_teacher.py").read()
check("S1f 4a: no enforcement keyed on the KIND label", 'KIND == "train"' not in _src and _src.count("if PROD") >= 6)
check("S1g 4a: PROD from the run mode only", "PROD = not (a.timing or a.overfit or a.resume_test)" in _src)
_tsh = open("slurm/wan_teacher.sh").read()
check("S1g 4a: train / extend pass --production after forwarded args", _tsh.count('--resume "$@" --production;') == 2)
check("S1g 4a: resume test uses the bounded flag", "--resume_test --kind resume_test --steps 16" in _tsh)
for _args, _name in ((["--out", "runs/wan_timing_followup", "--production", "--timing"], "--production + --timing"),
                     (["--out", "runs/wan_ctest_x", "--resume_test", "--steps", "40000"], "--resume_test with 40,000 steps"),
                     (["--out", "runs/wan_s1", "--resume_test", "--steps", "16"], "--resume_test outside a ctest dir")):
    _r = _sp.run([sys.executable, "scripts/train_wan_teacher.py", *_args], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    _msg = _r.stderr + _r.stdout
    if "No module named" in _msg:
        print(f"SKIP S1g 4a repro: {_name} (trainer imports unavailable here; runs in every slurm job)"); continue
    check(f"S1g 4a repro: {_name} refused", _r.returncode != 0 and ("overlapping run modes" in _msg or "bounded 16-update" in _msg), _msg[-160:])
for _w, _ok in ((5, True), (2, False), (None, False)):
    try:
        WP.train_reserve_h({**FC_OK, "rollout_window_latents": _w}, 1); _got = True
    except SystemExit:
        _got = False
    check(f"S1g 4b: stored forecast measured at width {_w} for a width-5 panel -> {'accepted' if _ok else 'refused'}", _got == _ok)
# ---- Astra S1f 4b (rates now from the load-once rehearsal): a forecast width different from the measured one is refused
_d = _tf.mkdtemp()
os.makedirs(f"{_d}/rehearsal")
json.dump({"production_loop": {"wall_s": 4.0}}, open(f"{_d}/timing.json", "w"))
_CANF = {"train": [f"scene-{i:04d}" for i in range(144)], "dev": [f"scene-{i:04d}" for i in range(900, 906)]}
json.dump(_CANF, open(f"{_d}/canon.json", "w")); open(f"{_d}/ledger.jsonl", "w").write("")
_FX = ["--canon", f"{_d}/canon.json", "--lists", f"{_d}/canon.json", "--ledger", f"{_d}/ledger.jsonl"]
for _w, _ask in ((5, 2), (None, 5)):
    json.dump({"window_latents": _w, "roll_tick_s": 0.7, "load_s": 380, "pass": True}, open(f"{_d}/rehearsal/rehearsal.json", "w"))
    _r = _sp.run([sys.executable, "scripts/wan_forecast.py", "--timing_dir", _d, "--window_latents", str(_ask), *_FX], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    check(f"S1f 4b: measured width {_w} vs forecast {_ask} refused", _r.returncode != 0 and "refused" in (_r.stderr + _r.stdout), _r.stderr[-200:])
os.remove(f"{_d}/rehearsal/rehearsal.json")
_r = _sp.run([sys.executable, "scripts/wan_forecast.py", "--timing_dir", _d, *_FX], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
check("CONVERGED 4/7: no rehearsal record (slice panel cost unmeasured) -> forecast refused", _r.returncode != 0 and "rehearsal" in (_r.stderr + _r.stdout), _r.stderr[-200:])
_sh = open("slurm/wan_teacher.sh").read()
check("S1f 4b: the rehearsal renders at PANEL_WIN and the forecast prices PANEL_WIN",
      '--rollout_args "--window_latents $PANEL_WIN"' in _sh and "wan_forecast.py --timing_dir $O --ledger $LEDGER --window_latents $PANEL_WIN" in _sh)

# ---- Neon 09:30 P0: cache provenance must not hash the whole policy module
for _f in ("scripts/wan_cache.py", "scripts/wan_tokens.py"):
    _c = [l for l in open(_f) if l.startswith("CODE_SHA") or l.startswith("                    + ")]
    check(f"Neon 0930: {_f} code sha excludes mrv/wan_plan.py", _c and not any("wan_plan.py" in l for l in _c), _c)

# =========================================================================================================================
# council/s1-timing-r1-CONVERGED.md: F1 staging, F2 manifest, F3 off-slice scoring, F5 explicit micro / grad_ckpt, re-time rule
# =========================================================================================================================
from mrv import wan_stage as WS
import shutil as _sh_, hashlib as _hl


def _refused(fn, *args, **kw):
    try:
        fn(*args, **kw); return False
    except SystemExit:
        return True


def _fixture(root, drives=("scene-0001", "scene-0002"), dev=("scene-0010",)):
    """tiny data tree: cache / tokens / guides / enc per drive with sidecars as the real builders write them, a lists file and a
    fake Wan snapshot (transformer/, vae/, model_index.json)"""
    R = {"cache": f"{root}/data/wan_cache_v1", "tokens": f"{root}/data/wan_tok_v1", "guides": f"{root}/data/guides_v1", "enc": f"{root}/data/enc_tpv10"}
    for d in R.values():
        os.makedirs(d, exist_ok=True)
    for sc in list(drives) + list(dev):
        for k, sz in (("guides", 300), ("enc", 200), ("cache", 500), ("tokens", 900)):
            open(f"{R[k]}/{sc}.pt", "wb").write((sc + k).encode() * sz)
        sha = lambda k: WS.sha256_file(f"{R[k]}/{sc}.pt")
        json.dump({"complete": True, "ticks": 3}, open(f"{R['guides']}/{sc}.json", "w"))
        json.dump({"scene": sc, "sha256": sha("cache"), "guide_sha": sha("guides"), "enc_sha": sha("enc"), "guide_version": {"v": 1}, "complete": True},
                  open(f"{R['cache']}/{sc}.json", "w"))
        json.dump({"scene": sc, "sha256": sha("tokens"), "guide_sha": sha("guides"), "enc_sha": sha("enc"), "guide_version": {"v": 1}, "complete": True,
                   "shared_pass_ok": True, "weights_sha": "w"}, open(f"{R['tokens']}/{sc}.json", "w"))
    json.dump({"train": list(drives), "dev": list(dev), "decision": [], "final": []}, open(f"{root}/lists.json", "w"))
    W = f"{root}/hf/snap"
    for sub, n in (("transformer", 3), ("vae", 2)):
        os.makedirs(f"{W}/{sub}", exist_ok=True)
        for i in range(n):
            open(f"{W}/{sub}/f{i}.bin", "wb").write(f"{sub}{i}".encode() * 1000)
    json.dump({"_class_name": "WanPipeline"}, open(f"{W}/model_index.json", "w"))
    return R, W


def _vm(root, R, W, out, extra=()):
    return _sp.run([sys.executable, os.path.abspath("scripts/verify_manifest.py"), "--out", out, "--lists", f"{root}/lists.json", "--cache", R["cache"],
                    "--tokens", R["tokens"], "--guides", R["guides"], "--enc", R["enc"], "--wan_dir", W, "--nproc", "2", *extra],
                   capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})


with _tf.TemporaryDirectory() as td:
    R, W = _fixture(td)
    mp = f"{td}/manifest.json"
    r_ = _vm(td, R, W, mp)
    check("F2: verify_manifest PASS on a consistent tree writes ONE manifest + its sha", r_.returncode == 0 and "VERIFY_MANIFEST PASS" in r_.stdout
          and os.path.exists(mp) and open(mp + ".sha256").read().split()[0] == WS.sha256_file(mp), r_.stderr[-300:])
    check("F2: the manifest is read-only", not os.access(mp, os.W_OK) or os.stat(mp).st_mode & 0o222 == 0)
    man, msha = WS.load_manifest(mp)
    n_exp = 3 * 7  # 3 drives x (cache, cache json, tokens, tokens json, guide, guide json, enc)
    check("F2: every cache / token / guide / enc file (+ sidecars) of train + dev and the Wan snapshot is in it",
          len(man["files"]) == n_exp and len(man["wan"]["files"]) == 6 and all(len(e["sha256"]) == 64 for e in man["files"].values()), (len(man["files"]), len(man["wan"]["files"])))
    check("F2: an existing manifest is never overwritten", _vm(td, R, W, mp).returncode != 0)
    # repro: one corrupted token byte -> refused, no manifest
    b = bytearray(open(f"{R['tokens']}/scene-0002.pt", "rb").read()); b[5] ^= 1; open(f"{R['tokens']}/scene-0002.pt", "wb").write(bytes(b))
    r2 = _vm(td, R, W, f"{td}/m2.json")
    check("F2 repro: token file != its sidecar sha -> VERIFY_MANIFEST FAIL and no manifest", r2.returncode != 0 and not os.path.exists(f"{td}/m2.json")
          and "mismatch" in (r2.stderr + r2.stdout), r2.stderr[-300:])
    b[5] ^= 1; open(f"{R['tokens']}/scene-0002.pt", "wb").write(bytes(b))
    gj = json.load(open(f"{R['tokens']}/scene-0001.json")); gj["guide_sha"] = "0" * 64; json.dump(gj, open(f"{R['tokens']}/scene-0001.json", "w"))
    r3 = _vm(td, R, W, f"{td}/m3.json")
    check("F2 repro: token cache built from another guide than the latent cache -> refused", r3.returncode != 0 and not os.path.exists(f"{td}/m3.json"), r3.stderr[-300:])
    gj["guide_sha"] = WS.sha256_file(f"{R['guides']}/scene-0001.pt"); json.dump(gj, open(f"{R['tokens']}/scene-0001.json", "w"))
    # the manifest's own sha sidecar: an edited manifest is refused
    os.chmod(mp, 0o644); m_ = json.load(open(mp)); m_["created"] = 0; json.dump(m_, open(mp, "w")); os.chmod(mp, 0o444)
    check("F2 repro: a manifest edited after writing (sha != .sha256) is refused", _refused(WS.load_manifest, mp))
    # restore a valid manifest for the staging tests
    _sh_.rmtree(td + "/mfresh", ignore_errors=True); os.makedirs(td + "/mfresh")
    mp = f"{td}/mfresh/manifest.json"; r_ = _vm(td, R, W, mp); man, msha = WS.load_manifest(mp)
    roots = {k: WS.norm(v) for k, v in R.items()}
    st = f"{td}/stage"
    jobs, lay = WS.stage_plan(man, ["scene-0001", "scene-0002"], roots, st)
    srcs = [j[0] for j in jobs]
    check("F1: stage plan = cache + token .pt / .json of the job's drives + the Wan files; guide / enc never staged",
          len(jobs) == 2 * 4 + 6 and not any("/guides_v1/" in x or "/enc_tpv10/" in x for x in srcs), srcs)
    rec = WS.stage_files(jobs, streams=8)
    check("F1/F2: staged with 8 streams, every hash == manifest, bytes counted", rec["hash_equals_manifest"] and rec["files"] == len(jobs)
          and rec["bytes"] == sum(j[3] for j in jobs) and all(WS.sha256_file(j[1]) == j[2] for j in jobs), rec)
    check("F1: staged files land under the stage dir layout (cache/, tokens/, wan/)", os.path.exists(f"{lay['cache']}/scene-0001.pt")
          and os.path.exists(f"{lay['tokens']}/scene-0002.json") and os.path.exists(f"{lay['wan']}/transformer/f0.bin"))
    # repro: a same-size corruption after the manifest -> the hash-on-copy refuses (a size / mtime match is not proof)
    p0 = f"{R['cache']}/scene-0001.pt"; st0 = os.stat(p0)
    b = bytearray(open(p0, "rb").read()); b[0] ^= 1; open(p0, "wb").write(bytes(b)); os.utime(p0, (st0.st_atime, st0.st_mtime))
    check("F2 repro: same size + same mtime but different bytes -> no change alarm (alarm is not proof) ...", WS.change_alarm(man, [p0]) == [])
    check("F2 repro: ... and the hash-on-copy refuses the stage-in", _refused(WS.stage_files, WS.stage_plan(man, ["scene-0001"], roots, st + "2")[0]))
    b[0] ^= 1; open(p0, "wb").write(bytes(b)); os.utime(p0, (st0.st_atime, st0.st_mtime))
    g0 = f"{R['guides']}/scene-0002.pt"; os.utime(g0, (time.time(), time.time() + 5))
    check("F2 repro: a guide file touched after the manifest -> change alarm (trainer refuses: re-run verify_manifest)", len(WS.change_alarm(man, [g0])) == 1)
    open(f"{R['tokens']}/scene-0002.pt", "ab").write(b"x")
    check("F1 repro: a staged source whose size differs from the manifest is refused before copying",
          _refused(WS.stage_files, WS.stage_plan(man, ["scene-0002"], roots, st + "3")[0]))
    check("F2: a drive missing from the manifest is refused", _refused(WS.stage_plan, man, ["scene-9999"], roots, st + "4"))
    sb = WS.staged_bytes(man, ["scene-0001", "scene-0002"], roots)
    check("F1: memory need = (staged + 45 GB) / 0.80; --mem rounded up to 10 G", WS.need_bytes(sb) >= (sb + 45 * 10 ** 9) / 0.80
          and WS.mem_request_g(sb) * (1 << 30) >= WS.need_bytes(sb) and WS.mem_request_g(sb) % 10 == 0)

# cgroup readers (fake v2 / v1 trees) and the memory rules
with _tf.TemporaryDirectory() as td:
    os.makedirs(f"{td}/sys/fs/cgroup/job/step/task0")
    open(f"{td}/sys/fs/cgroup/job/memory.max", "w").write(str(150 * 10 ** 9))
    open(f"{td}/sys/fs/cgroup/job/step/task0/memory.max", "w").write("max")
    open(f"{td}/sys/fs/cgroup/job/step/task0/memory.peak", "w").write(str(120 * 10 ** 9))
    open(f"{td}/sys/fs/cgroup/job/step/task0/memory.current", "w").write(str(100 * 10 ** 9))
    WS_cg = WS.cgroup_mem
    # the reader walks up only inside /sys/fs/cgroup: emulate by pointing at the fixture (prefix check on the real path)
    rec = WS.cgroup_mem([("v2", f"{td}/sys/fs/cgroup/job/step/task0")])
    check("F1: cgroup v2 peak read from memory.peak", rec["peak"] == 120 * 10 ** 9 and rec["version"] == "v2", rec)
    os.makedirs(f"{td}/v1")
    open(f"{td}/v1/memory.limit_in_bytes", "w").write(str(96 * 10 ** 9)); open(f"{td}/v1/memory.max_usage_in_bytes", "w").write(str(90 * 10 ** 9))
    open(f"{td}/v1/memory.usage_in_bytes", "w").write("1")
    r1 = WS.cgroup_mem([("v1", f"{td}/v1")])
    check("F1: cgroup v1 limit / max_usage read", r1["limit"] == 96 * 10 ** 9 and r1["peak"] == 90 * 10 ** 9, r1)
_vals = iter([5, 9, 7, None, 3])
_ps = WS.PeakSampler(0.01, reader=lambda: next(_vals, None)).start(); time.sleep(0.2)
check("F1: the sampled peak keeps the maximum of the cgroup usage (memory.peak missing on old kernels)", _ps.stop() == 9 and _ps.n >= 4, (_ps.max, _ps.n))
ok_, msg_ = WS.mem_check(90 * 10 ** 9, 96 * 10 ** 9)
check("F1 repro: the timing job's 96 GB cannot hold ~90 GB staged + RSS -> refused with the --mem to request", ok_ is False and "--mem=" in msg_, msg_)
check("F1: a request >= (staged + 45 GB) / 0.80 passes; an unreadable request is UNKNOWN (not refused)",
      WS.mem_check(90 * 10 ** 9, 170 * 10 ** 9)[0] is True and WS.mem_check(90 * 10 ** 9, None)[0] is None)
check("re-time: peak incl. staged files <= 85 % of the request", WS.peak_rule(85, 100) == (True, 0.85) and WS.peak_rule(86, 100)[0] is False
      and WS.peak_rule(None, 100) == (None, None))
_tsh = open("slurm/wan_teacher.sh").read()
check("F1: wan_teacher.sh EXIT trap removes the stage dir; memcheck refuses (exit 9) before work",
      'cleanup() { stop_beat; kill $MEMS 2>/dev/null; [ -n "$STAGE" ] && rm -rf "$STAGE" "$GEOM"; }' in _tsh and "trap cleanup EXIT" in _tsh and "mrv.wan_stage memcheck" in _tsh and "exit 9" in _tsh)
check("F1/F2/F5: every trainer call gets --manifest / --micro / --grad_ckpt / --stage_dir; MICRO / GRAD_CKPT unset refuses",
      "--manifest $MANIFEST --micro $MICRO --grad_ckpt $GRAD_CKPT --stage_dir $STAGE" in _tsh and '[ -n "$MICRO" ] && [ -n "$GRAD_CKPT" ] ||' in _tsh)
check("F2: the per-start re-hash (--verify_cache) is gone", "verify_cache" not in _tsh.split("--verify_cache) is gone")[0] and "--verify_cache 1" not in _tsh)
check("CONVERGED 7: start-up measured from the allocation (MRV_ALLOC_T0 exported first)", "export MRV_ALLOC_T0=$(date +%s.%N)" in _tsh.split("\n")[2])

# production-loop blocks and the forecast wall
rows = [{"wall_s": 4.0, "gpu_s": 3.9, "queue_wait_s": 0.01}] * 160 + [{"wall_s": 4.6, "gpu_s": 4.0, "queue_wait_s": 0.5}] * 64
bl = WS.block_stats(rows, 32)
wf, wd = WS.forecast_wall(rows, 32)
check("re-time: 224 updates -> 7 full blocks; per-block queue / wall and wall / gpu", len(bl) == 7 and bl[-1]["queue_frac"] == round(0.5 / 4.6, 4)
      and bl[0]["wall_over_gpu"] == round(4.0 / 3.9, 4), bl[-1])
check("re-time repro: a slowdown in the last two blocks prices the forecast (slowest of full mean / last two block means)",
      abs(wf - 4.6) < 1e-9 and wd["full_run_mean"] < 4.6, (wf, wd))
check("re-time: a partial tail block is dropped", len(WS.block_stats(rows[:200], 32)) == 6)

# F5: matched-update check and the selection
fits = {"gc1_m1": {"micro": 1, "grad_ckpt": 1, "gpu_s": 3.63}, "gc0_m1": {"micro": 1, "grad_ckpt": 0, "gpu_s": 2.80},
        "gc0_m2": {"micro": 2, "grad_ckpt": 0, "gpu_s": 2.70}, "gc1_m8": {"micro": 8, "grad_ckpt": 1, "gpu_s": 4.00}}
mrows = {"gc1_m1": {"loss": 0.500, "grad_norm": 1.00}, "gc0_m1": {"loss": 0.5004, "grad_norm": 1.01}, "gc0_m2": {"loss": 0.53, "grad_norm": 1.0},
         "gc1_m8": {"loss": 0.501, "grad_norm": 0.99}}
mu = WP.matched_updates(mrows, "gc1_m1", 0.02, 0.05)
sel = WP.select_setting(fits, mu)
check("F5 repro: a faster setting whose update does NOT match (loss +6 %) is never selected; fastest matched wins",
      not mu["rows"]["gc0_m2"]["ok"] and sel == {"key": "gc0_m1", "micro": 1, "grad_ckpt": 0, "gpu_s": 2.80}, (mu, sel))
check("F5: NaN loss never matches", not WP.matched_updates({"a": {"loss": 0.5, "grad_norm": 1.0}, "b": {"loss": float("nan"), "grad_norm": 1.0}}, "a")["rows"]["b"]["ok"])
check("F5: no matched setting -> no selection", WP.select_setting(fits, {"rows": {}}) is None)
rc0 = {"rank": 32, "tok_ticks": "last", "use_tokens": True, "shift": 2.0, "sigma_dist": "shifted_uniform", "lr": 1e-4, "warmup": 500, "prompt_embed": "",
       "wan": "w", "batch": 8, "micro": 1, "grad_ckpt": 1}
k0 = WP.gate_key("c", rc0, "b", "v", {"g": 1}, "m1")
check("F5 / F2: the gate key binds micro, grad_ckpt and the manifest sha", len({k0, WP.gate_key("c", {**rc0, "micro": 2}, "b", "v", {"g": 1}, "m1"),
      WP.gate_key("c", {**rc0, "grad_ckpt": 0}, "b", "v", {"g": 1}, "m1"), WP.gate_key("c", rc0, "b", "v", {"g": 1}, "m2")}) == 4)
_trs = open("scripts/train_wan_teacher.py").read()
check("F5: --micro / --grad_ckpt have no trainer default and are refused when missing; both in the recipe",
      'p.add_argument("--micro", type=int, default=None' in _trs and '"--grad_ckpt", type=int, default=None' in _trs
      and "must be passed explicitly in every mode" in _trs and '"micro", "grad_ckpt")}' in _trs)
check("F2: trainer requires --manifest, stages, loads Wan from the staged copy, records manifest sha beside DATA_SHA",
      "--manifest is required in every mode" in _trs and "WC.build(WAN_SRC," in _trs and 'from_pretrained(WAN_SRC, subfolder="vae"' in _trs
      and '"manifest_sha": MANIFEST_SHA, "guide_version"' in _trs and '("manifest_sha", MANIFEST_SHA)' in _trs and "verify_cache" not in _trs.split('"""', 2)[2])
check("F5: timing sweeps grad_ckpt x micro, matched-update check before selecting, --use_tokens 0 reading diagnostic only",
      "for gc in GCS:" in _trs and "WP.matched_updates(" in _trs and "WP.select_setting(" in _trs and '"diagnostic_only": True' in _trs)
check("CONVERGED 7: timing production loop >= 200 updates default, staged == Lustre batches, cgroup peak recorded",
      'p.add_argument("--timing_prod_updates", type=int, default=200' in _trs and "staged_vs_lustre" in _trs and "WS.cgroup_mem()" in _trs)
for _args, _want, _name in (([], "must be passed explicitly", "--micro / --grad_ckpt missing"),
                            (["--micro", "1", "--grad_ckpt", "1"], "--manifest is required", "--manifest missing")):
    with _tf.TemporaryDirectory() as _td:
        _r = _sp.run([sys.executable, "scripts/train_wan_teacher.py", "--out", f"{_td}/wan_timing_t", "--timing", *_args], capture_output=True, text=True,
                     env={**os.environ, "PYTHONPATH": os.getcwd()})
    _msg = _r.stderr + _r.stdout
    if "No module named" in _msg:
        print(f"SKIP CONVERGED repro: {_name} (trainer imports unavailable here; runs in every slurm job)"); continue
    check(f"CONVERGED repro: trainer {_name} -> refused", _r.returncode != 0 and _want in _msg, _msg[-200:])

# re-time rule (CONVERGED item 7 + Astra t1 items 1-9, 11)
CAN = {"train": [f"scene-{i:04d}" for i in range(144)], "dev": [f"scene-{i:04d}" for i in range(900, 906)]}
def _sw():
    return {f"gc{g}_m{m}": {"micro": m, "grad_ckpt": g, "gpu_s": 3.0 + m / 10, "fwd_s": 1.0} for g in (1, 0) for m in (1, 2, 4, 8)}
def _J(**kw):
    J = {"train_drives": 144, "dev_drives": 6, "train_ids_sha": WP.ids_sha(CAN["train"]), "dev_ids_sha": WP.ids_sha(CAN["dev"]),
         "batch": 8, "use_tokens": True, "sweep": _sw(), "evidence_sha": "E", "ckpt_sha16": "C" * 16, "job": "3760001",
         "stage": {"cold": True, "hash_equals_manifest": True, "mismatches": [], "total_files": 600, "total_bytes": 9e10},
         "startup": {"components": {k: 10.0 for k in WP.STARTUP_PARTS}},
         "production_loop": {"updates": 224, "block": 32, "micro": 1, "grad_ckpt": 0,
                             "blocks": WS.block_stats([{"wall_s": 4.0, "gpu_s": 3.9, "queue_wait_s": 0.01}] * 224, 32)},
         "selected_setting": {"key": "gc0_m1", "micro": 1, "grad_ckpt": 0},
         "matched_update": {"method": "per_tensor_adam_delta", "rows": {"gc0_m1": {"ok": True, "delta": {"ok": True}}}},
         "token_geometry": {"pass": True, "manifest_verified": True, "manifest_sha": "m"}, "init_parity": {"pass": True},
         "init_inertness": {"pass": True, "opt_step": 0}, "early_sensitivity": {"pass": True, "opt_step": WP.SENS_STEP, "micro": 1, "grad_ckpt": 0},
         "staged_vs_lustre": {"all_equal": True, "batches": 8},
         "memory": {"rule": {"pass": True, "ratio": 0.7}, "sampled_from_allocation": True,
                    "final": {"pass": True, "includes_rehearsal": True, "sampler_valid": True, "rule": {"pass": True, "ratio": 0.7}}}, "manifest_sha": "m"}
    J.update(kw); return J
FCP = {"donor_plan_ok": True, "donor_plan": {f"r{i}": {} for i in range(6)}, "floor_12k_reachable": True, "updates": 14000, "n_panels": 1,
       "panel_plan_complete": True, "panel_h_total": 2.1, "inputs": {"n_panels": 1, "budget_h": 24.0, "job_h": 12.0, "panel_h": 2.1},
       "startup_info": {"complete": True}, "ledger_evidence": {"ok": True, "timing_allocations": ["3756964", "3760001"]}, "evidence_sha": "E"}
RHP_ = {"pass": True, "why": "byte-equal", "fresh_all_ticks": True, "ckpt_sha": "C" * 16, "inputs_manifest_sha": "m"}
RTa = WP.retime_rules(_J(), FCP, CAN, (True, "ok"), RHP_)
check("re-time: a complete passing record -> all 17 rules pass", RTa["all_pass"] and len(RTa["rules"]) == 17, RTa["failing"])
L48 = {"train": CAN["train"][:48], "dev": CAN["dev"]}
J48 = _J(train_drives=48, train_ids_sha=WP.ids_sha(L48["train"]))
check("T1 item 3 repro (Astra): a 48-drive timing with a 48-drive forecast list -> exact_production_lists FAILS",
      "exact_production_lists" in WP.retime_rules(J48, FCP, CAN, (True, ""), RHP_)["failing"]
      and "exact_production_lists" in WP.retime_rules(J48, FCP, {**L48, "dev": CAN["dev"]}, (True, ""), RHP_)["failing"])
J100 = _J(production_loop={"updates": 200, "block": 100, "micro": 1, "grad_ckpt": 0,
                           "blocks": WS.block_stats([{"wall_s": 4.0, "gpu_s": 3.9, "queue_wait_s": 0.01}] * 200, 100)})
check("T1 item 4 repro (Astra): two 100-update blocks -> blocks_32_consecutive FAILS",
      "blocks_32_consecutive" in WP.retime_rules(J100, FCP, CAN, (True, ""), RHP_)["failing"])
FC0 = {**FCP, "n_panels": 0, "inputs": {**FCP["inputs"], "n_panels": 0}, "updates": 16000}
check("T1 item 5 repro (Astra): a zero-panel forecast with >= 13,200 updates -> forecast rule FAILS",
      "forecast_ge_13200_one_panel" in WP.retime_rules(_J(), FC0, CAN, (True, ""), RHP_)["failing"])
for name_, J_, fc_, sp_, rh_, rule_ in (
        ("T1 item 1: inertness not measured at optimizer step 0", _J(init_inertness={"pass": True, "opt_step": 250}), FCP, (True, ""), RHP_, "gates_final_recipe"),
        ("T1 item 1 repro: 'update-0' sensitivity read after 250 Adam steps", _J(early_sensitivity={"pass": True, "opt_step": 250, "micro": 1, "grad_ckpt": 0}), FCP, (True, ""), RHP_, "gates_final_recipe"),
        ("T1 item 1: early sensitivity on another setting than the selection", _J(early_sensitivity={"pass": True, "opt_step": WP.SENS_STEP, "micro": 8, "grad_ckpt": 1}), FCP, (True, ""), RHP_, "gates_final_recipe"),
        ("T1 item 2 repro: scalar-only matched check (no per-tensor Adam deltas)", _J(matched_update={"rows": {"gc0_m1": {"ok": True}}, "all_ok": True}), FCP, (True, ""), RHP_, "matched_update_selected"),
        ("T1 item 2: selected setting's per-tensor delta failed", _J(matched_update={"method": "per_tensor_adam_delta", "rows": {"gc0_m1": {"ok": True, "delta": {"ok": False}}}}), FCP, (True, ""), RHP_, "matched_update_selected"),
        ("T1 item 3: a duplicated ID padding a 143-drive list to 144", _J(train_ids_sha=WP.ids_sha(CAN["train"][:143] + CAN["train"][:1])), FCP, (True, ""), RHP_, "exact_production_lists"),
        ("T1 item 4: blocks not starting at the first production update", _J(production_loop={**_J()["production_loop"], "blocks": [{**b, "first": b["first"] + 5} for b in _J()["production_loop"]["blocks"]]}), FCP, (True, ""), RHP_, "blocks_32_consecutive"),
        ("T1 item 4: a sweep cell missing (gc0_m8 never measured, no OOM)", _J(sweep={k: v for k, v in _sw().items() if k != "gc0_m8"}), FCP, (True, ""), RHP_, "declared_recipe_and_sweep"),
        ("T1 item 4: global batch 4", _J(batch=4), FCP, (True, ""), RHP_, "declared_recipe_and_sweep"),
        ("T1 item 4: tokens off", _J(use_tokens=False), FCP, (True, ""), RHP_, "declared_recipe_and_sweep"),
        ("T1 item 4: production loop on another setting than the selection", _J(production_loop={**_J()["production_loop"], "micro": 8}), FCP, (True, ""), RHP_, "declared_recipe_and_sweep"),
        ("T1 item 5: budget 30 h", _J(), {**FCP, "inputs": {**FCP["inputs"], "budget_h": 30.0}}, (True, ""), RHP_, "forecast_ge_13200_one_panel"),
        ("T1 item 5: 24 h jobs", _J(), {**FCP, "inputs": {**FCP["inputs"], "job_h": 24.0}}, (True, ""), RHP_, "forecast_ge_13200_one_panel"),
        ("T1 item 5: no ledger evidence for both timing allocations", _J(), {**FCP, "ledger_evidence": {"ok": False}}, (True, ""), RHP_, "forecast_ge_13200_one_panel"),
        ("T1 item 5: panel cost unmeasured", _J(), {**FCP, "panel_h_total": None}, (True, ""), RHP_, "forecast_ge_13200_one_panel"),
        ("T1 item 6 repro: a rehearsal of ANOTHER checkpoint", _J(), FCP, (True, ""), {**RHP_, "ckpt_sha": "D" * 16}, "panel_rehearsal_byte_equal"),
        ("T1 item 6 repro: a rehearsal that reused existing RGB", _J(), FCP, (True, ""), {**RHP_, "fresh_all_ticks": False}, "panel_rehearsal_byte_equal"),
        ("T1 item 7: start-up components incomplete (no frozen snapshot / guard)", _J(startup={"components": {"pre_trainer_s": 1.0, "process_to_ready_s": 800.0}}), FCP, (True, ""), RHP_, "cold_allocation_startup_measured"),
        ("T1 item 7: start-up not from the allocation", _J(startup={"components": {**{k: 10.0 for k in WP.STARTUP_PARTS}, "pre_trainer_s": None}}), FCP, (True, ""), RHP_, "cold_allocation_startup_measured"),
        ("T1 item 8: peak not sampled from the allocation start", _J(memory={"rule": {"pass": True, "ratio": 0.7}, "sampled_from_allocation": False}), FCP, (True, ""), RHP_, "peak_memory_le_85pct_of_request"),
        ("T1 item 8: peak over 85 % of the request", _J(memory={"rule": {"pass": False, "ratio": 0.97}, "sampled_from_allocation": True}), FCP, (True, ""), RHP_, "peak_memory_le_85pct_of_request"),
        ("T1 item 9: geometry read unhashed inputs", _J(token_geometry={"pass": True}), FCP, (True, ""), RHP_, "gates_final_recipe"),
        ("T1 item 11: timing and forecast produced by different evidence code", _J(evidence_sha="E2"), FCP, (True, ""), RHP_, "evidence_code_identity"),
        ("one block with 6 % queue wait", _J(production_loop={**_J()["production_loop"], "blocks": _J()["production_loop"]["blocks"][:6] + [{**_J()["production_loop"]["blocks"][6], "queue_frac": 0.06}]}),
         FCP, (True, ""), RHP_, "queue_wait_le_5pct_each_block"),
        ("one block at wall 1.12 x gpu", _J(production_loop={**_J()["production_loop"], "blocks": _J()["production_loop"]["blocks"][:6] + [{**_J()["production_loop"]["blocks"][6], "wall_over_gpu": 1.12}]}),
         FCP, (True, ""), RHP_, "wall_le_1.10_gpu_each_block"),
        ("a warm (reused) stage", _J(stage={**_J()["stage"], "cold": False}), FCP, (True, ""), RHP_, "cold_allocation_startup_measured"),
        ("only 64 production updates", _J(production_loop={**_J()["production_loop"], "updates": 64, "blocks": _J()["production_loop"]["blocks"][:2]}), FCP, (True, ""), RHP_, "production_updates_ge_200"),
        ("a staged hash mismatch", _J(stage={**_J()["stage"], "mismatches": ["x"]}), FCP, (True, ""), RHP_, "staged_hashes_eq_manifest"),
        ("7 of 8 batches equal", _J(staged_vs_lustre={"all_equal": False, "batches": 8}), FCP, (True, ""), RHP_, "staged_batches_byte_equal_lustre"),
        ("no 2080 Ti scorer parity yet", _J(), FCP, (False, "no record"), RHP_, "scorer_parity_off_slice"),
        ("five valid donors", _J(), {**FCP, "donor_plan_ok": False}, (True, ""), RHP_, "six_valid_donors"),
        ("rehearsal not byte-equal", _J(), FCP, (True, ""), {**RHP_, "pass": False}, "panel_rehearsal_byte_equal"),
        ("12,900 updates (floor met, < 13,200)", _J(), {**FCP, "updates": 12900}, (True, ""), RHP_, "forecast_ge_13200_one_panel")):
    rt_ = WP.retime_rules(J_, fc_, CAN, sp_, rh_)
    check(f"re-time repro: {name_} -> rule {rule_} fails, overall FAIL", not rt_["all_pass"] and rule_ in rt_["failing"], rt_["failing"])
# item 1: init inertness / early sensitivity definitions
check("T1 item 1: init inert = guide exactly 0 and tokens within 1e-3 |v| at optimizer step 0",
      WP.init_inert({"trained": {"finite": True, "guide": 0.0, "tokens": 1e-6, "v_abs": 1.0}})
      and not WP.init_inert({"trained": {"finite": True, "guide": 1e-5, "tokens": 0.0, "v_abs": 1.0}})
      and not WP.init_inert({"trained": {"finite": True, "guide": 0.0, "tokens": 0.01, "v_abs": 1.0}}))
check("T1 item 1: timing probes the untouched init BEFORE any update, restores init weights + a fresh optimizer, then requires "
      "check_sensitivity after exactly SENS_STEP optimizer steps", _trs.index("S0 = sens_probe()") < _trs.index("for gc in GCS:")
      and "model.load_trainable(INIT_W); opt.load_state_dict(copy.deepcopy(INIT_OPT))" in _trs and "prec = probe(WP.SENS_STEP)" in _trs
      and '"opt_step": opt_step(), "required_step": WP.SENS_STEP' in _trs and "update0_sensitivity" not in _trs)
# item 2: per-tensor Adam deltas
_rows = {"a": {"ref": 1.0, "diff": 0.01, "norm": 1.0}, "b": {"ref": 0.5, "diff": 0.001, "norm": 0.5}, "z": {"ref": 0.0, "diff": 0.0, "norm": 0.0}}
check("T1 item 2: matching per-tensor Adam deltas pass", WP.delta_check(_rows)["ok"])
check("T1 item 2 repro: a REVERSED update on one tensor (same loss / grad norm) fails", not WP.delta_check({**_rows, "b": {"ref": 0.5, "diff": 1.0, "norm": 0.5}})["ok"])
check("T1 item 2 repro: a PERMUTED update (same norm, 30 % different) fails", not WP.delta_check({**_rows, "a": {"ref": 1.0, "diff": 0.3, "norm": 1.0}})["ok"])
check("T1 item 2: a moved tensor whose reference did not move fails", not WP.delta_check({**_rows, "z": {"ref": 0.0, "diff": 0.1, "norm": 0.1}})["ok"])
_mu2 = WP.matched_updates({"gc1_m1": {"loss": 0.5, "grad_norm": 1.0}, "gc0_m1": {"loss": 0.5, "grad_norm": 1.0}}, "gc1_m1")
_mu2["rows"]["gc0_m1"]["ok"] = _mu2["rows"]["gc0_m1"]["ok"] and False  # delta failed
check("T1 item 2: identical loss / grad norm but a failed delta -> not selectable",
      WP.select_setting({"gc1_m1": {"micro": 1, "grad_ckpt": 1, "gpu_s": 3.6}, "gc0_m1": {"micro": 1, "grad_ckpt": 0, "gpu_s": 2.8}}, _mu2)["key"] == "gc1_m1")
check("T1 item 2: timing compares per-tensor deltas after ONE Adam step from restored weights + optimizer state, releases the batch",
      "opt.load_state_dict(copy.deepcopy(SNAP_OPT))" in _trs and "WP.delta_check(rows_t)" in _trs and "del BFIX, DREF, SNAP_W, SNAP_OPT" in _trs)
# item 3: list identity
check("T1 item 3: exact canonical 144 + 6 accepted", WP.check_lists(CAN["train"], CAN["dev"], CAN, "full")[0])
for nm_, tr_, dv_, md_ in (("48 train drives (full mode)", CAN["train"][:48], CAN["dev"], "full"),
                           ("143 + one duplicate", CAN["train"][:143] + CAN["train"][:1], CAN["dev"], "full"),
                           ("a dev ID in the train list", CAN["train"][:143] + CAN["dev"][:1], CAN["dev"][1:], "full"),
                           ("a gate subset with a dev drive among train", CAN["train"][:47] + CAN["dev"][:1], CAN["dev"], "gate")):
    check(f"T1 item 3 repro: {nm_} -> refused", not WP.check_lists(tr_, dv_, CAN, md_)[0])
check("T1 item 3: a gate subset inside its original splits is allowed", WP.check_lists(CAN["train"][:48], CAN["dev"], CAN, "gate")[0])
check("T1 item 3: the trainer checks the lists against data/temporal_lists.json and the manifest split",
      'WP.check_lists(list(LISTS["train"]), list(LISTS["dev"]), CANON' in _trs and '(MAN.get("split") or {}).get("train") != sorted(CANON["train"])' in _trs)
# item 4: sweep evidence
_swo = {**_sw(), "gc0_m4": {"micro": 4, "grad_ckpt": 0, "oom": "CUDA out of memory"}, "gc0_m8": {"micro": 8, "grad_ckpt": 0, "skipped_after_oom": "gc0_m4"}}
check("T1 item 4: an OOM row with the larger micro marked skipped-after-OOM is complete evidence", WP.sweep_complete(_swo)[0])
check("T1 item 4 repro: 'skipped' without an OOM at a smaller micro is not evidence",
      not WP.sweep_complete({**_sw(), "gc0_m8": {"micro": 8, "grad_ckpt": 0, "skipped_after_oom": "gc1_m4"}})[0])
check("T1 item 4: blocks_ok on 7 x 32 consecutive", WP.blocks_ok(_J()["production_loop"])[0])
# item 5: forecast inputs
check("T1 item 5: ledger evidence needs both timing allocations, this job included",
      WP.ledger_evidence({"alloc-3756964-1-1": {"kind": "alloc_timing"}, "alloc-3760001-2-2": {"kind": "alloc_timing"}}, "3760001")["ok"]
      and not WP.ledger_evidence({"alloc-3760001-2-2": {"kind": "alloc_timing"}}, "3760001")["ok"]
      and not WP.ledger_evidence({"alloc-3756964-1-1": {"kind": "alloc_timing"}, "alloc-3760001-2-2": {"kind": "alloc_timing"}}, "3770000")["ok"])
_fsrc = open("scripts/wan_forecast.py").read()
check("T1 item 5: a missing ledger refuses the forecast (never zero spend)", "missing: refused (spend cannot be read)" in _fsrc and "WP.ledger_evidence(" in _fsrc)
# item 6
check("T1 item 6: plan_fresh catches a skipped (reused) run", WP.plan_fresh([{"ticks_rendered": 174}, {"ticks_rendered": 0}], [174, 174])[0] is False
      and WP.plan_fresh([{"ticks_rendered": 174}], [174])[0])
_psrc = open("scripts/wan_panel.py").read()
check("T1 item 6: rehearsal needs an empty folder, fresh ticks in both paths and the timing checkpoint's digest; render refuses reuse",
      "a rehearsal must render fresh" in _psrc and "WP.plan_fresh(PF[\"runs\"], [n_r])" in _psrc and "CK_SHA16" in _psrc and "panel not rendered fresh" in _psrc)
check("T1 item 6: a failed rehearsal fails the timing job", '[ $REH -ne 0 ] && { echo "REHEARSAL FAILED' in _tsh)
# item 7
su, si_ = WP.startup_for_forecast(_J())
check("T1 item 7: start-up = sum of the selected recipe's measured production start components", su == 10.0 * len(WP.STARTUP_PARTS) and si_["complete"], (su, si_))
check("T1 item 7: incomplete components -> no start-up (the forecast refuses)", WP.startup_for_forecast(_J(startup={"components": {"pre_trainer_s": 5.0}}))[0] is None)
check("T1 item 7: timing measures frozen snapshot / first update incl. Adam / guard verify with production's own functions; geometry excluded",
      "snap = frozen_snapshot()" in _trs and "guard_verify(0, snap)" in _trs and "SNAP0 = frozen_snapshot()" in _trs and "guard_verify(step, SNAP0)" in _trs
      and "MRV_TIMING_ONLY_S" in _trs and "export MRV_TIMING_ONLY_S" in _tsh)
# item 8
check("T1 item 8: Slurm request from SLURM_MEM_PER_NODE / per-CPU / scontrol", WS.slurm_requested_bytes({"SLURM_MEM_PER_NODE": "148480"}) == 145 * (1 << 30)
      and WS.slurm_requested_bytes({"SLURM_MEM_PER_CPU": "1024", "SLURM_CPUS_ON_NODE": "8"}) == 8 * (1 << 30)
      and WS.slurm_requested_bytes({}, "JobId=1 MinMemoryNode=145G") == 145 * (1 << 30) and WS.slurm_requested_bytes({}, "") is None)
mr_ = WP.memory_rule([140e9, None, 120e9], 145 * (1 << 30) * 0 + 145e9)
check("T1 item 8 repro: 140 GB peak under a 2 TB ancestor limit but a 145 GB request -> FAIL (ratio over the request)",
      WS.peak_rule(140e9, 2e12)[0] is True and mr_["pass"] is False and mr_["ratio"] > 0.85, mr_)
check("T1 item 8: the largest of the allocation sampler, memory.peak and the trainer sampler is used; no request -> unknown",
      WP.memory_rule([100e9, 120e9, None], 145e9)["peak"] == 120e9 and WP.memory_rule([100e9], None)["pass"] is None)
with _tf.TemporaryDirectory() as td:
    check("T1 item 8: job-level cgroup = the job_<id> ancestor", WS.job_cgroup_dir([("v2", "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_77/step_batch/user/task_0")])
          == ("v2", "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_77"))
check("T1 item 8: slurm starts the job-level sampler at allocation start, before staging; trainer divides by the request",
      _tsh.index("mrv.wan_stage sample") < _tsh.index("run_fg $T") and "MEM_REQUEST = WS.slurm_requested_bytes()" in _trs
      and "WP.memory_rule([AS.get(\"peak\"), AS.get(\"max_current\"), CG[\"peak\"], SAMP], MEM_REQUEST)" in _trs)
# item 9: reused staged files are rehashed
with _tf.TemporaryDirectory() as td:
    R9, W9 = _fixture(td)
    mp9 = f"{td}/m/manifest.json"; os.makedirs(f"{td}/m"); _vm(td, R9, W9, mp9); man9, msha9 = WS.load_manifest(mp9)
    roots9 = {k: WS.norm(v) for k, v in R9.items()}
    st9 = f"{td}/stage"; os.makedirs(st9)
    jobs9, _ = WS.stage_plan(man9, ["scene-0001"], roots9, st9)
    r1_ = WS.stage_reuse(jobs9, f"{st9}/STAGED.json", "J1", msha9)
    tgt = [j for j in jobs9 if j[1].endswith("tokens/scene-0001.pt")][0][1]
    b9 = bytearray(open(tgt, "rb").read()); b9[3] ^= 1; open(tgt, "wb").write(bytes(b9))  # same-size edit between resume legs
    r2_ = WS.stage_reuse(jobs9, f"{st9}/STAGED.json", "J1", msha9)
    check("T1 item 9 repro: a same-size edit of a staged file between legs is re-hashed, detected and recopied",
          r1_["cold"] and r2_["rehashed_files"] == len(jobs9) and r2_["recopied_after_rehash"] == 1 and r2_["reused_files"] == len(jobs9) - 1
          and all(WS.sha256_file(j[1]) == j[2] for j in jobs9), (r2_["rehashed_files"], r2_["recopied_after_rehash"]))
    r3_ = WS.stage_reuse(jobs9, f"{st9}/STAGED.json", "J2", msha9)
    check("T1 item 9: another job id never reuses (full copy + hash)", r3_["reused_files"] == 0 and r3_["files"] == len(jobs9))
    _r = _sp.run([sys.executable, "-m", "mrv.wan_stage", "copy", "--manifest", mp9, "--dst", f"{td}/geom", f"{R9['guides']}/scene-0001.pt", f"{R9['tokens']}/scene-0001.pt"],
                 capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("T1 item 9: geometry inputs copied + hashed against the manifest", _r.returncode == 0 and os.path.exists(f"{td}/geom/wan_tok_v1/scene-0001.pt"), _r.stderr[-200:])
    b9 = bytearray(open(f"{R9['guides']}/scene-0002.pt", "rb").read()); b9[0] ^= 1; open(f"{R9['guides']}/scene-0002.pt", "wb").write(bytes(b9))
    _r = _sp.run([sys.executable, "-m", "mrv.wan_stage", "copy", "--manifest", mp9, "--dst", f"{td}/geom2", f"{R9['guides']}/scene-0002.pt"],
                 capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("T1 item 9 repro: a geometry guide file that differs from the manifest is refused", _r.returncode != 0)
check("T1 item 9: the trainer stages through stage_reuse (re-hash) and the geometry check reads the hashed copies",
      "WS.stage_reuse(_jobs, _RECEIPT" in _trs and "--guides $GEOM/guides_v1 --tokens $GEOM/wan_tok_v1" in _tsh)
# item 11 (gate): evidence identity + refreshed forecast
TJok = {"selected_setting": {"micro": 1, "grad_ckpt": 0}, "retime_pass": {"all_pass": True}, "evidence_sha": "E",
        "forecast_final": {"evidence_sha": "E", "inputs": {**T_, "n_panels": 1, "done_kinds": []}}}
check("CONVERGED 7: overfit / train allowed only with the selected setting and an all-pass re-time", WP.retime_gate(TJok, 1, 0, evidence="E")[0])
for nm_, tj_, mc_, gc_ in (("micro mismatch", TJok, 8, 0), ("grad_ckpt mismatch", TJok, 1, 1),
                           ("re-time failed", {**TJok, "retime_pass": {"all_pass": False, "failing": ["x"]}}, 1, 0),
                           ("legacy timing.json (no selection)", {"retime_pass": {"all_pass": True}}, 1, 0), ("no retime_pass block", {"selected_setting": TJok["selected_setting"]}, 1, 0)):
    check(f"CONVERGED 7 repro: {nm_} -> overfit / resume test / train refused", not WP.retime_gate(tj_, mc_, gc_)[0])
check("CONVERGED 7: the trainer gates every non-timing mode on the re-time and the timing's gate key",
      "WP.retime_gate(TJ, a.micro, a.grad_ckpt" in _trs and 'TJ.get("gate_key") != GATE_KEY' in _trs)

# panel cost: rendering only, one model load; scoring priced separately with its cap
check("F3: slice panel cost = ONE load + 5 x ticks x 2 seeds at the load-once rate (+ shared references)",
      abs(WP.panel_render_h(2092, 0.7, 381) - (381 + 5 * 2092 * 0.7) / 3600) < 1e-12
      and abs(WP.panel_render_h(2092, 0.7, 381, donors={"r": {"mode": "shared", "n": 100}, "s": {"mode": "full", "n": None}}) - (381 + (5 * 2092 + 200) * 0.7) / 3600) < 1e-12)
check("F3 repro: the measured 13.9 h panel (scoring on the slice, 5 loads) becomes ~2.1 h of slice time",
      abs(WP.panel_cost_h(2092, 0.70, 381, 2.41, 0.0) - 13.9) < 0.3 and WP.panel_render_h(2092, 0.70, 381) < 2.2)
check("F3: score GPU-h per panel = 7 scorings x ticks x rate; cap = 1.25 x", abs(WP.panel_score_h(2092, 3.0) - 7 * 2092 * 3 / 3600) < 1e-12
      and abs(WP.score_cap_h(2092, 3.0) - 1.25 * WP.panel_score_h(2092, 3.0)) < 1e-12)
_fcs = open("scripts/wan_forecast.py").read()
check("CONVERGED 1: wan_forecast --n_panels defaults to ONE; the two-panel number is recorded with 'no spare for a second read'",
      'p.add_argument("--n_panels", type=int, default=1' in _fcs and '"no spare for a second read"' in _fcs and "two_panels=two" in _fcs)
fc1 = WP.forecast_s1({**T_, "n_panels": 1}); fc2_ = WP.forecast_s1({**T_, "n_panels": 2})
check("CONVERGED 1: one panel in the 24 h buys more updates than two", fc1["updates"] > fc2_["updates"])

# off-slice scoring: parity record, binding, shard merge
_WKEYS = list(WP.METRIC_HF) + list(WP.METRIC_HUB) + ["lpips_alex"]
WRES = {k: _hl.sha256(k.encode()).hexdigest() for k in _WKEYS}  # resolved digests (64 hex) for every metric weight
with _tf.TemporaryDirectory() as td:
    B_ = {"a_metrics": "1", "a_roll": "2", "score_rgb": "3", "temporal_metrics": "4", "sd_vae": "5", "wan_score": "6", "weights": WRES}
    good = {"pass": True, "replay_pass": True, "sharded_equal": True, "device": "NVIDIA GeForce RTX 2080 Ti", "binding": B_, "score_tick_s": 3.0}
    pr_ = f"{td}/p.json"
    json.dump(good, open(pr_, "w"))
    check("F3: bound 2080 Ti parity record accepted", WP.score_parity_ok(pr_, B_)[0])
    for nm_, rec_ in (("run on the H200 slice", {**good, "device": "NVIDIA H200 MIG 3g.71gb"}), ("sharded != unsharded", {**good, "sharded_equal": False}),
                      ("A@20k replay failed", {**good, "replay_pass": False}), ("scorer changed since", {**good, "binding": {**B_, "temporal_metrics": "X"}}),
                      ("wrapper changed since", {**good, "binding": {**B_, "wan_score": "X"}})):
        json.dump(rec_, open(pr_, "w"))
        check(f"F3 repro: parity record {nm_} -> MODE=train / panel decision refused", not WP.score_parity_ok(pr_, B_)[0])
    check("F3: no parity record -> refused", not WP.score_parity_ok(f"{td}/none.json", B_)[0])
# panel intake (CONVERGED item 4; Astra t1 items 12-14)
WT = dict(WRES)
PRr = {"device": "NVIDIA GeForce RTX 2080 Ti", "binding": {"score_rgb": "3", "temporal_metrics": "4", "sd_vae": "5", "wan_score": "6", "weights": WT}}
MANX = {"dirs": {c: f"runs/wroll/x_{c}_dev" for c in ("hybrid", "guide", "tokens", "none")} | {"swap": "runs/wroll/x_swap_dev"},
        "runs": {f"runs/wroll/x_{c}_dev/{d}_s{s}.pt": {"sha256": f"{c}{d}{s}", "ticks": 100} for c in ("hybrid", "guide", "tokens", "none", "swap")
                 for d in ("scene-a", "scene-b") for s in (0, 1)}}
def bnd(c="hybrid", i=0, n=2, **kw):
    fl = WP.SCORE_FLAGS.get(c, (False, False, False)); src = MANX["dirs"]["swap" if c.startswith("swap") else c]
    fs = WP.shard_by_drive([f for f in MANX["runs"] if os.path.dirname(f) == src], f"{i}/{n}")
    b = {"device": "NVIDIA GeForce RTX 2080 Ti", "score_rgb": "3", "temporal_metrics": "4", "sd_vae": "5", "wan_score": "6", "weights": WT,
         "bound_before_scoring": True, "rgb_manifest_sha": "M", "src": src, "shard": f"{i}/{n}", "inputs": {os.path.basename(f): MANX["runs"][f]["sha256"] for f in fs},
         "post_swap_only": fl[0], "as_receiver": fl[1], "lag_ref": "runs/troll/A20k_indep_dev" if fl[2] else None,
         "lag_ref_inputs": {"r.pt": "L"} if fl[2] else None}
    b.update(kw); return b
def part(c="hybrid", i=0, n=2, drives=None, **kw):
    return (f"m_x_{c}_dev.shard{i}of{n}.json", {"drives": drives or {f"scene-{'ab'[i]}_s0": {"car_f1": 0.4}, f"scene-{'ab'[i]}_s1": {"car_f1": 0.5}},
                                               "binding": bnd(c, i, n, **kw)}, i, n)
RC = {f"m_x_{c}_dev.shard{i}of2.json": {"rc": 0, "over_cap": False} for c in WP.SCORE_FLAGS for i in (0, 1)}
mg, why_ = WP.merge_score_shards([part(), part(i=1)], "hybrid", MANX, "M", PRr, RC)
check("F3: complete, bound shards of THIS render merge into one run set", not why_ and len(mg["drives"]) == 4, why_)
mgs, whys = WP.merge_score_shards([part("swap_full"), part("swap_full", 1)], "swap_full", MANX, "M", PRr, RC, {"r.pt": "L"})
check("T1 item 13: a swap_full shard with the lag reference and the signed reference files merges", not whys, whys)
hyb0 = part("hybrid", 0)
for nm_, parts_, what_, lag_ in (
        ("F3: a shard scored another render's RGB", [part(rgb_manifest_sha="OLD"), part(i=1)], "hybrid", None),
        ("F3: a shard scored on another GPU type", [part(device="NVIDIA RTX A6000"), part(i=1)], "hybrid", None),
        ("F3: a shard scored with another scorer", [part(temporal_metrics="X"), part(i=1)], "hybrid", None),
        ("T1 item 12 repro: a shard scored with other Mask2Former weights", [part(weights={**WT, "m2f": "X"}), part(i=1)], "hybrid", None),
        ("T1 item 12 repro: a shard scored by another wrapper version", [part(wan_score="X"), part(i=1)], "hybrid", None),
        ("T1 item 13 repro (Astra): the HYBRID shard copied under the guide filename", [(f"m_x_guide_dev.shard0of2.json", hyb0[1], 0, 2), part("guide", 1)], "guide", None),
        ("T1 item 13: a shard that scored only part of its partition", [part(inputs={"scene-a_s0.pt": "hybridscene-a0"}), part(i=1)], "hybrid", None),
        ("T1 item 13: a shard file claiming another partition", [part(i=0, shard="1/2"), part(i=1)], "hybrid", None),
        ("T1 item 13: a post-donor scoring run without --post_swap_only", [part("swap_postdonor", post_swap_only=False), part("swap_postdonor", 1)], "swap_postdonor", None),
        ("T1 item 13: a post-receiver scoring run without --as_receiver", [part("swap_postrecv", as_receiver=False), part("swap_postrecv", 1)], "swap_postrecv", None),
        ("T1 item 13: swap_full scored without the lag reference", [part("swap_full", lag_ref=None), part("swap_full", 1)], "swap_full", {"r.pt": "L"}),
        ("T1 item 13: swap_full against other lag reference files", [part("swap_full"), part("swap_full", 1)], "swap_full", {"r.pt": "OTHER"}),
        ("T1 item 13: a missing shard (folder not covered)", [part()], "hybrid", None),
        ("F3: a run scored twice", [part(), part(i=1, drives={"scene-a_s0": {"car_f1": 0.4}})], "hybrid", None)):
    check(f"{nm_} -> the panel decision refuses", bool(WP.merge_score_shards(parts_, what_, MANX, "M", PRr, RC, lag_)[1]))
for nm_, rc_ in (("T1 item 14 repro: a shard whose receipt says it finished OVER the cap", {**RC, "m_x_hybrid_dev.shard1of2.json": {"rc": 0, "over_cap": True}}),
                 ("T1 item 12: a shard with a failed receipt", {**RC, "m_x_hybrid_dev.shard1of2.json": {"rc": 1}}),
                 ("T1 item 12: a shard without a receipt", {k: v for k, v in RC.items() if k != "m_x_hybrid_dev.shard1of2.json"})):
    check(f"{nm_} -> refused", bool(WP.merge_score_shards([part(), part(i=1)], "hybrid", MANX, "M", PRr, rc_)[1]))
# item 12: parity parts bound at execution
CUR = {"score_rgb": "3", "temporal_metrics": "4", "sd_vae": "5", "wan_score": "6", "weights": WT}
AR_ = {"a_s0.pt": "1", "a_s1.pt": "2", "b_s0.pt": "3", "b_s1.pt": "4"}
pb = lambda shard, ins, **kw: {"binding": {**CUR, "shard": shard, "inputs": ins, "parity_ref_sha": "SIG" if shard == "0/1" else None,
                                          "bound_before_scoring": True, **kw}}
PP = [("u", pb("0/1", AR_), {"rc": 0}), ("s0", pb("0/2", {"a_s0.pt": "1", "a_s1.pt": "2"}), {"rc": 0}), ("s1", pb("1/2", {"b_s0.pt": "3", "b_s1.pt": "4"}), {"rc": 0})]
check("T1 item 12: parity parts bound at execution to the current scorer / weights / references pass", WP.parity_parts_ok(PP, CUR, AR_, "SIG")[0])
for nm_, pp_, ar_, sig_ in (("a shard receipt failed (rc 1)", [PP[0], PP[1], ("s1", PP[2][1], {"rc": 1})], AR_, "SIG"),
                            ("scores made with weights that changed since (current stamped over old)", [PP[0], PP[1], ("s1", pb("1/2", {"b_s0.pt": "3", "b_s1.pt": "4"}, weights={**WT, "raft": "OLD"}), {"rc": 0})], AR_, "SIG"),
                            ("reference rollouts changed after scoring", PP, {**AR_, "b_s1.pt": "NEW"}, "SIG"),
                            ("unsharded replay against another signed metrics file", PP, AR_, "OTHER"),
                            ("wrapper changed after scoring", [("u", pb("0/1", AR_, wan_score="OLD"), {"rc": 0}), PP[1], PP[2]], AR_, "SIG")):
    check(f"T1 item 12 repro: {nm_} -> parity check FAILS", not WP.parity_parts_ok(pp_, CUR, ar_, sig_)[0])
_wl = WP.metric_weights()
check("T1 item 12: metric weights cover every model the signed scorer loads (SD VAE, Mask2Former, DINOv2, RAFT, AlexNet, LPIPS)",
      set(_wl) == set(WP.METRIC_HF) | set(WP.METRIC_HUB) | {"lpips_alex"})
# item 14: aggregate headroom across live workers
now_ = time.time()
JB = {"alloc-101-1-1": {"kind": "score_x", "t0": now_ - 1800, "t": now_ - 10, "ended": False, "beat_s": 60},   # live, 0.5 h in
      "alloc-102-1-1": {"kind": "score_x", "t0": now_ - 7200, "t": now_ - 3600, "ended": True, "beat_s": 60},  # finished
      "alloc-103-1-1": {"kind": "score_x", "t0": now_ - 9000, "t": now_ - 8000, "ended": False, "beat_s": 60}}  # dead
RV = [{"job": "101", "est_h": 2.0, "t": now_ - 1800}, {"job": "102", "est_h": 1.0, "t": now_ - 7200}, {"job": "103", "est_h": 3.0, "t": now_ - 9000},
      {"job": "104", "est_h": 1.0, "t": now_}]
ar_h = WP.active_reserved_h(RV, JB, "score_x", now_)
check("T1 item 14: only LIVE workers' remaining reservations count (2.0 - 0.5 h)", abs(ar_h - 1.5) < 1e-3, ar_h)
check("T1 item 14 repro: spent 3 h + live reservations 1.5 h + this shard 1 h > cap 5 h -> refused before scoring",
      not WP.score_headroom(3.0, ar_h, 1.0, 5.0)[0] and WP.score_headroom(3.0, ar_h, 0.4, 5.0)[0])
_wsc = open("scripts/wan_score.py").read(); _pan = open("scripts/wan_panel.py").read()
check("T1 item 14: wan_score reserves under a cross-node lock, re-checks after finishing and sets an over-cap output aside",
      "os.mkdir(LOCK)" in _wsc and "WP.score_headroom(" in _wsc and 'os.replace(out, out + ".overcap")' in _wsc and '"over_cap": over' in _wsc)
check("T1 item 14: the decision refuses publication on a missing or over-cap scoring ledger", "no publication" in _pan and "WP.reconcile_scoring(" in _pan)
check("T1 item 12: score_rgb binds wrapper / weights / signed reference / lag reference files at execution; parity_check verifies them",
      '"weights": W_BEFORE' in open("scripts/score_rgb.py").read())
check("T1 item 12: parity_check uses parity_parts_ok (receipts + execution bindings)", "WP.parity_parts_ok(" in _wsc)
# item 15: checkpoint / donor plan digests
MR15 = {"ckpt_sha256": "A" * 64, "donors_sha256": "D" * 64, "donor_plan": {"donors": {}}, "dirs": {"swap": "w/swap"},
        "runs": {"w/hyb/f_s0.pt": {"ckpt_sha": "A" * 16, "ckpt_sha256": "A" * 64}, "w/swap/f_s0.pt": {"ckpt_sha": "A" * 16, "ckpt_sha256": "A" * 64, "donors_sha256": "D" * 64}}}
check("T1 item 15: digests recorded at render and unchanged -> decision allowed", WP.render_binding_ok(MR15, "A" * 64, "D" * 64)[0])
for nm_, args_ in (("the rolling checkpoint changed between render and decision", (MR15, "B" * 64, "D" * 64)),
                   ("the donor plan was regenerated", (MR15, "A" * 64, "E" * 64)),
                   ("a rendered file from another checkpoint", ({**MR15, "runs": {**MR15["runs"], "w/hyb/f_s0.pt": {"ckpt_sha": "B" * 16, "ckpt_sha256": "B" * 64}}}, "A" * 64, "D" * 64)),
                   ("no donor plan stored at render", ({**MR15, "donor_plan": None}, "A" * 64, "D" * 64))):
    check(f"T1 item 15 repro: {nm_} -> decision refused", not WP.render_binding_ok(*args_)[0])
check("T1 item 15: render stores ckpt / donor digests + the plan; decide verifies and uses the stored plan",
      '"ckpt_sha256": CK_SHA256, "ckpt_pinned": CKP, "donors_sha256": DON_SHA256' in _pan and 'DON = M["donor_plan"]["donors"]' in _pan
      and "WP.render_binding_ok(" in _pan)
U_ = {"drives": {"a_s0": {"car_f1": 0.4, "placement_ticks": [0, 5]}, "b_s0": {"car_f1": float("nan"), "placement_ticks": [5]}},
      "binding": {"inputs": {"a_s0.pt": "x", "b_s0.pt": "y"}}}
S1_ = {"drives": {"a_s0": {"car_f1": 0.4, "placement_ticks": [0, 5]}}, "binding": {"inputs": {"a_s0.pt": "x"}}}
S2_ = {"drives": {"b_s0": {"car_f1": float("nan"), "placement_ticks": [5]}}, "binding": {"inputs": {"b_s0.pt": "y"}}}
check("F3: sharded == unsharded (NaN == NaN, same accepted ticks, same inputs)", WP.compare_sharded(U_, [S1_, S2_])[0])
check("F3 repro: a shard with different accepted ticks -> sharded != unsharded",
      not WP.compare_sharded(U_, [S1_, {**S2_, "drives": {"b_s0": {"car_f1": float("nan"), "placement_ticks": [5, 10]}}}])[0])
check("F3 repro: a missing shard / different input bytes -> not equal", not WP.compare_sharded(U_, [S1_])[0]
      and not WP.compare_sharded(U_, [S1_, {**S2_, "binding": {"inputs": {"b_s0.pt": "z"}}}])[0])
fl = [f"d/scene-000{i}_s{s}.pt" for i in range(6) for s in (0, 1)]
sh2 = [WP.shard_by_drive(fl, f"{i}/2") for i in range(2)]
check("F3: shards by drive partition the runs and keep both seeds of a drive together",
      sorted(sh2[0] + sh2[1]) == sorted(fl) and not set(sh2[0]) & set(sh2[1]) and all(f.replace("_s0", "_s1") in sh2[0] for f in sh2[0] if "_s0" in f))
_scr = open("scripts/score_rgb.py").read(); _wsc = open("scripts/wan_score.py").read(); _pan = open("scripts/wan_panel.py").read()
check("F3: score_rgb verifies every input against the slice's RGB manifest and records the binding",
      "differs from the slice's sha manifest" in _scr and 'OUTJ["binding"]' in _scr and "shard_by_drive(" in _scr)
check("F3: scoring has its own ledger file with a 1.25 x cap, refusal / termination at the cap",
      'default="runs/wan_score_ledger.jsonl"' in _wsc and "WP.score_cap_h(" in _wsc and "SCORE_CAP_EXCEEDED" in _wsc and "sys.exit(10)" in _wsc)
check("F3: wan_score.sh charges the 2080 Ti allocation to the score ledger, never the S1 slice ledger",
      "SL=runs/wan_score_ledger.jsonl" in open("slurm/wan_score.sh").read() and "wan_s1_ledger" not in open("slurm/wan_score.sh").read())
check("F3: the panel renders every run in ONE rollout process and the decision reads only shards of its RGB manifest",
      'plan_run(runs, f"{a.wroot}/{a.name}_plan"' in _pan and "WP.merge_score_shards(" in _pan and "score_parity_ok(PREC" in _pan
      and "temporal_compare.py" in _pan and '--phase", default=""' in _pan)
_rol = open("scripts/wan_rollout.py").read()
check("F3: load-once rollout resets per-run state (sensitivity, RNG) and uses a fresh solver per window",
      "SENS = None\n    torch.manual_seed(0)" in _rol and "sch = make_unipc()" in _rol and "SCHED" not in _rol and '"rgb_sha": hashlib.sha256(rgb.numpy().tobytes())' in _rol)
check("F3: rehearsal = load-once (after a different run) vs fresh-load byte-equality on RGB and SD latents",
      'roll_cmd(f"{a.out}/loop_tokens", "tokens"' in _pan and 'torch.equal(A_["rgb"], B_["rgb"])' in _pan and 'torch.equal(A_["lat"], B_["lat"])' in _pan)

# ---- Astra t1 item 10: overlapping modes / unsigned overfit gate
for _flags, _ok in (((True, 8, False, False), False), ((False, 8, True, False), False), ((True, 0, False, True), False),
                    ((True, 0, False, False), True), ((False, 8, False, False), True), ((False, 0, False, False), True)):
    check(f"T1 item 10 repro: modes timing/overfit/resume/production = {_flags} -> {'accepted' if _ok else 'refused'}", (not _refused(WP.check_modes, *_flags)) == _ok)
check("T1 item 10: the signed overfit gate is accepted", WP.overfit_signed_ok(8, 2000, 0.25, 0.8)[0])
for _a, _nm in (((4, 2000, 0.25, 0.8), "4 clips"), ((8, 1000, 0.25, 0.8), "1,000 updates"), ((8, 2000, 0.5, 0.8), "loss ratio 0.5"),
                ((8, 2000, 0.25, 0.5), "F1 fraction 0.5"), ((8, 2000, 0.25, 0.8, 0.0), "none margin 0")):
    check(f"T1 item 10 repro: overfit gate with {_nm} -> no verdict can be registered", not WP.overfit_signed_ok(*_a)[0])
_trs = open("scripts/train_wan_teacher.py").read()
check("T1 item 10: the trainer rejects overlapping modes first and re-checks the signed gate before gate_append",
      _trs.index("MODE_ = WP.check_modes(") < _trs.index("TEST = a.timing or a.overfit") and "a PASS is registered only under the signed" in _trs)
# ---- Astra t1 item 11: evidence identity + refreshed forecast against the actual ledger
with _tf.TemporaryDirectory() as td:
    for f_ in WP.EVIDENCE_FILES:
        os.makedirs(os.path.dirname(f"{td}/{f_}"), exist_ok=True); _sh_.copyfile(f_, f"{td}/{f_}")
    e0 = WP.evidence_sha(td)
    open(f"{td}/mrv/wan_stage.py", "a").write("\n# edit\n"); e1 = WP.evidence_sha(td)
    open(f"{td}/scripts/wan_forecast.py", "a").write("\n# edit\n"); e2 = WP.evidence_sha(td)
check("T1 item 11 repro: staging / forecast code edits change the evidence identity (they were outside the timing identity)", len({e0, e1, e2}) == 3)
TJe = {"selected_setting": {"micro": 1, "grad_ckpt": 0}, "retime_pass": {"all_pass": True}, "evidence_sha": "E",
       "forecast_final": {"evidence_sha": "E", "inputs": {**T_, "budget_h": 24.0, "used_h": 1.0, "n_panels": 1, "panel_h": 2.0, "wall_s": 2.0, "done_kinds": []}}}
check("T1 item 11 repro: re-time evidence from older staging / forecast code -> overfit refused", not WP.retime_gate(TJe, 1, 0, evidence="E2")[0])
ok_a, r_a = WP.refresh_forecast(TJe["forecast_final"], 1.0, set())
ok_b, r_b = WP.refresh_forecast(TJe["forecast_final"], 15.0, set())
check("T1 item 11 repro: a stored PASS whose headroom was consumed (ledger 1 h -> 15 h) is refused at the next stage",
      ok_a and not ok_b and WP.retime_gate(TJe, 1, 0, evidence="E", used_h=1.0)[0] and not WP.retime_gate(TJe, 1, 0, evidence="E", used_h=15.0)[0], (r_a["updates"], r_b["updates"]))
ok_c, r_c = WP.refresh_forecast(TJe["forecast_final"], 15.0, set(), start_step=9000)
check("T1 item 11: a production resume counts the updates already done (start + affordable >= 12k)", ok_c == (9000 + r_c["updates"] >= 12000))
check("T1 item 11: the trainer refreshes the forecast with the live ledger and gate registry before every non-timing stage",
      "WP.retime_gate(TJ, a.micro, a.grad_ckpt, evidence=EVIDENCE_SHA, used_h=LEDGER.hours(), done_kinds=_done" in _trs)

# =========================================================================================================================
# Astra t2 (council/codereview-wan-t2-astra.md): timing items 3, 4, 5, 7, 8, 9, 11 + the additional rehearsal blocker
# =========================================================================================================================
def _try(fn, *a_, **k_):
    try:
        return fn(*a_, **k_)
    except Exception as e_:  # noqa: BLE001  (an old signature / missing helper counts as a failed repro)
        return e_
# item 3: the forecast checks its own lists against the canonical ones BEFORE reading any encoding
with _tf.TemporaryDirectory() as td:
    os.makedirs(f"{td}/rehearsal")
    json.dump({"production_loop": {"wall_s": 4.0}}, open(f"{td}/timing.json", "w"))
    json.dump({"window_latents": 5, "roll_tick_s": 0.7, "load_s": 380, "pass": True}, open(f"{td}/rehearsal/rehearsal.json", "w"))
    json.dump(CAN, open(f"{td}/canon.json", "w")); open(f"{td}/ledger.jsonl", "w").write("")
    json.dump({"train": CAN["train"], "dev": [f"scene-{i:04d}" for i in range(950, 956)]}, open(f"{td}/sub.json", "w"))
    _r = _sp.run([sys.executable, "scripts/wan_forecast.py", "--timing_dir", td, "--canon", f"{td}/canon.json", "--lists", f"{td}/sub.json",
                  "--ledger", f"{td}/ledger.jsonl"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("T2 item 3 repro: six substitute dev drives in the forecast's --lists -> refused BEFORE any encoding is read",
          _r.returncode != 0 and "not the canonical" in (_r.stdout + _r.stderr) and "torch" not in (_r.stdout + _r.stderr), (_r.stdout + _r.stderr)[-200:])
_fsrc = open("scripts/wan_forecast.py").read()
check("T2 item 3: lists are checked before torch / encodings, and the dev drives priced are the canonical ones",
      -1 < _fsrc.find("WP.check_lists(list(L_[\"train\"]), list(L_[\"dev\"]), CANON, \"full\")") < _fsrc.find("import torch")
      and 'dev = list(CANON["dev"])' in _fsrc)
# item 4: exact grid
_sw2 = {**_sw(), "gc2_m1": {"micro": 1, "grad_ckpt": 2, "gpu_s": 0.5, "fwd_s": 0.2}}
_mu4 = {"rows": {k: {"ok": True} for k in _sw2}}
_sel4 = WP.select_setting(_sw2, _mu4)
check("T2 item 4 repro (Astra): full grid + a faster gc2_m1 -> grad_ckpt 2 is never selected", isinstance(_sel4, dict) and _sel4["grad_ckpt"] in (0, 1), _sel4)
check("T2 item 4 repro: an extra sweep cell fails the declared-sweep rule", not WP.sweep_complete(_sw2)[0]
      and "declared_recipe_and_sweep" in WP.retime_rules(_J(sweep=_sw2), FCP, CAN, (True, ""), RHP_)["failing"])
_csd = getattr(WP, "check_sweep_declared", None)
check("T2 item 4: the exact grid is validated before the sweep (other grids refused)",
      _csd is not None and _refused(_csd, [2, 1, 0], [1, 2, 4, 8]) and _refused(_csd, [1, 0], [1, 2, 4]) and not _refused(_csd, [1, 0], [1, 2, 4, 8])
      and "if a.timing:  # Astra t2 item 4" in open("scripts/train_wan_teacher.py").read())
# item 5: full precision once; the charged ORIGINAL timing id
FC5 = {**FCP, "panel_h_total": 2.3010425, "inputs": {**FCP["inputs"], "panel_h": 2.3010425}}
check("T2 item 5: a valid 14,000-update forecast with full-precision panel hours (2.3010425 h) passes", WP.retime_rules(_J(), FC5, CAN, (True, ""), RHP_)["all_pass"])
check("T2 item 5 repro (Astra): the forecast no longer stores rounded panel hours beside the raw input (2.3010425 vs 2.301)",
      "round(panel_h, 3)" not in _fsrc and "round(panel_base_h, 3)" not in _fsrc and "panel_h_total=panel_h" in _fsrc)
_le = _try(WP.ledger_evidence, {"alloc-3700000-1-1": {"kind": "alloc_timing"}, "alloc-3760001-2-2": {"kind": "alloc_timing"}}, "3760001")
check("T2 item 5 repro: an earlier timing id other than the charged original 3756964 is not ledger evidence", isinstance(_le, dict) and not _le["ok"], _le)
check("T2 item 5: the original 3756964 + this re-time is evidence",
      _try(WP.ledger_evidence, {"alloc-3756964-1-1": {"kind": "alloc_timing"}, "alloc-3760001-2-2": {"kind": "alloc_timing"}}, "3760001")["ok"])
# item 7: production's parity-check I/O is a start-up component
_c7 = {k: 10.0 for k in ("pre_trainer_s", "process_to_ready_s", "frozen_snapshot_s", "first_update_s", "guard_verify_s", "first_probe_s", "resume_load_s")}
check("T2 item 7 repro: start-up without the production parity-check I/O is incomplete (forecast refuses)",
      WP.startup_for_forecast(_J(startup={"components": _c7}))[0] is None and "parity_check_s" in WP.STARTUP_PARTS)
check("T2 item 7: timing times production's score_parity_ok(score_binding(...)) as parity_check_s",
      '"parity_check_s": t_par' in open("scripts/train_wan_teacher.py").read())
# item 8: valid job-level samples only; the final peak includes the rehearsal
_rs = {"t0": 0, "dir": "/nonexistent/job_1", "max_current": None, "peak": None, "n": 0, "n_valid": 0}
_r8 = _try(getattr(WS, "sample_once", None), dict(_rs), "/nonexistent/job_1", ("memory.peak", "memory.current"))
check("T2 item 8 repro: a sample whose job-level reads both failed does not count as a valid sample",
      isinstance(_r8, dict) and _r8["n"] == 1 and _r8["n_valid"] == 0 and not _try(getattr(WP, "sampler_valid", None), _r8), _r8)
with _tf.TemporaryDirectory() as td:
    os.makedirs(f"{td}/job_9"); open(f"{td}/job_9/memory.current", "w").write("123")
    _r8b = _try(getattr(WS, "sample_once", None), dict(_rs, dir=f"{td}/job_9"), f"{td}/job_9", ("memory.peak", "memory.current"))
    check("T2 item 8: a job-level memory.current read is a valid sample", isinstance(_r8b, dict) and _r8b["n_valid"] == 1 and _r8b["max_current"] == 123)
_MEM = {"rule": {"pass": True, "peak": 100e9}, "request_bytes": 145e9}
_AS8 = {"n_valid": 50, "dir": "/sys/fs/cgroup/x/job_9", "job": "9", "peak": 110e9, "max_current": 105e9, "t": 2000.0, "t_valid": 2000.0}
check("T2 item 8: a valid sampler read after the rehearsal finalises the peak over the request",
      isinstance(_try(getattr(WP, "memory_final", None), _MEM, _AS8, 1500.0, "9"), dict) and _try(getattr(WP, "memory_final", None), _MEM, _AS8, 1500.0, "9").get("pass") is True)
for _nm, _as, _rt in (("no valid job-level read (trainer-only peak)", {**_AS8, "n_valid": 0}, 1500.0),
                      ("sampler last read BEFORE the rehearsal ended", _AS8, 2500.0),
                      ("the rehearsal pushed the peak over 85 % of the request", {**_AS8, "peak": 140e9}, 1500.0),
                      ("another job's sampler", {**_AS8, "job": "8"}, 1500.0)):
    _mf = _try(getattr(WP, "memory_final", None), _MEM, _as, _rt, "9")
    check(f"T2 item 8 repro: {_nm} -> peak rule FAILS", isinstance(_mf, dict) and not _mf["pass"], _mf)
_J8 = _J(); _J8["memory"] = {"rule": {"pass": True, "ratio": 0.7}, "sampled_from_allocation": True}
check("T2 item 8 repro: a trainer-only peak (no allocation-final incl. rehearsal) fails the memory rule",
      "peak_memory_le_85pct_of_request" in WP.retime_rules(_J8, FCP, CAN, (True, ""), RHP_)["failing"])
# item 9: geometry manifest digest == the trainer's; forwarded --manifest refused
check("T2 item 9 repro: geometry verified against another manifest (digest differs from the trainer's) -> gates rule FAILS",
      "gates_final_recipe" in WP.retime_rules(_J(token_geometry={"pass": True, "manifest_verified": True, "manifest_sha": "OTHER"}), FCP, CAN, (True, ""), RHP_)["failing"]
      and "gates_final_recipe" in WP.retime_rules(_J(token_geometry={"pass": True, "manifest_verified": True}), FCP, CAN, (True, ""), RHP_)["failing"])
_tsh = open("slurm/wan_teacher.sh").read(); _trs = open("scripts/train_wan_teacher.py").read()
check("T2 item 9: slurm records the geometry manifest digest and exports MRV_MANIFEST; the trainer refuses a different --manifest",
      '"manifest_sha": "$GEOM_MSHA"' in _tsh and "export MRV_MANIFEST=$MANIFEST" in _tsh and "forwarded override refused" in _trs)
with _tf.TemporaryDirectory() as _td:
    _r = _sp.run([sys.executable, "scripts/train_wan_teacher.py", "--out", f"{_td}/wan_timing_t", "--timing", "--micro", "1", "--grad_ckpt", "1",
                  "--manifest", "data/other.json"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd(), "MRV_MANIFEST": "data/wan_manifest_v1.json"})
_msg = _r.stderr + _r.stdout
if "No module named" in _msg:
    print("SKIP T2 item 9 repro: forwarded --manifest (trainer imports unavailable here; runs in every slurm job)")
else:
    check("T2 item 9 repro: a forwarded --manifest different from MRV_MANIFEST -> refused", _r.returncode != 0 and "forwarded override refused" in _msg, _msg[-200:])
# item 11: bound ledger, both charges at refresh, missing ledger is an error, mrv/guide.py in the evidence list
with _tf.TemporaryDirectory() as td:
    lp = f"{td}/s1_ledger.jsonl"
    with open(lp, "w") as f_:
        for jid in ("3756964", "3760001"):
            f_.write(json.dumps({"job": f"alloc-{jid}-1-1", "kind": "alloc_timing", "t0": 0, "t": 3600, "note": "end"}) + "\n")
    TJ11 = {"selected_setting": {"micro": 1, "grad_ckpt": 0}, "retime_pass": {"all_pass": True}, "evidence_sha": "E", "job": "3760001",
            "forecast_final": {"evidence_sha": "E", "ledger_path": lp, "inputs": {**T_, "n_panels": 1, "panel_h": 2.0, "done_kinds": []}}}
    _g = lambda **kw: _try(WP.retime_gate, TJ11, 1, 0, evidence="E", used_h=1.0, **kw)
    _ok = lambda r: isinstance(r, tuple) and r[0]
    _no = lambda r: isinstance(r, tuple) and not r[0]  # a real refusal (an exception from an old signature is not one)
    check("T2 item 11: the timing's own ledger with both charges -> stage authorised", _ok(_g(ledger_path=lp)), _g(ledger_path=lp))
    open(f"{td}/other.jsonl", "w").write("")
    check("T2 item 11 repro: a caller-selected ledger (not the timing's) -> refused", _no(_g(ledger_path=f"{td}/other.jsonl")))
    os.rename(lp, lp + ".gone")
    check("T2 item 11 repro: the timing's ledger missing -> refused (never zero spend)", _no(_g(ledger_path=lp)))
    with open(lp, "w") as f_:
        f_.write(json.dumps({"job": "alloc-3760001-1-1", "kind": "alloc_timing", "t0": 0, "t": 3600, "note": "end"}) + "\n")
    check("T2 item 11 repro: the ledger lost the original timing charge -> refused at refresh", _no(_g(ledger_path=lp)))
check("T2 item 11: the trainer passes its --ledger to the refresh; mrv/guide.py (geometry check) is evidence code",
      "start_step=_start0 if PROD else 0, ledger_path=a.ledger)" in _trs and "mrv/guide.py" in WP.EVIDENCE_FILES)
check("T2 item 11: the forecast refuses a ledger other than the timing's", "is not the timing's ledger" in _fsrc and "ledger_path=os.path.normpath(a.ledger)" in _fsrc)
# additional blocker: rehearsal inputs vs the trainer's manifest digest
check("T2 extra repro: a rehearsal whose inputs were checked against sidecars only (no manifest digest) -> rehearsal rule FAILS",
      "panel_rehearsal_byte_equal" in WP.retime_rules(_J(), FCP, CAN, (True, ""), {**RHP_, "inputs_manifest_sha": None})["failing"]
      and "panel_rehearsal_byte_equal" in WP.retime_rules(_J(), FCP, CAN, (True, ""), {**RHP_, "inputs_manifest_sha": "OLD"})["failing"])
_rol = open("scripts/wan_rollout.py").read(); _pan = open("scripts/wan_panel.py").read()
check("T2 extra: rollout --manifest/--manifest_sha hash-on-load of enc / guide / token (+ sidecars); the rehearsal passes the trainer's digest",
      '_pinned(f"{a.enc}/{sc}.pt")' in _rol and '_pinned(f"{a.guides}/{sc}.pt")' in _rol and '_pinned(f"{a.tokens}/{sc}.pt")' in _rol
      and '--manifest_sha {a.manifest_sha[:12]' in _rol and 'MAN_ARGS[:] = ["--manifest", _TJ["manifest_path"], "--manifest_sha", _TJ["manifest_sha"]]' in _pan)
# ---- Astra t2 production items 12, 14, 15
WMISS = {k: "missing" for k in _WKEYS}
PRm = {"device": "NVIDIA GeForce RTX 2080 Ti", "binding": {"score_rgb": "3", "temporal_metrics": "4", "sd_vae": "5", "wan_score": "6", "weights": WMISS}}
_pm = {"binding": {"device": "NVIDIA GeForce RTX 2080 Ti", "score_rgb": "3", "temporal_metrics": "4", "sd_vae": "5", "wan_score": "6", "weights": WMISS}}
check("T2 item 12 repro (Astra): 'missing' weight sentinels on both sides do NOT match", not WP.score_binding_matches(_pm, PRm)[0])
CURm = {**CUR, "weights": WMISS}
PPm = [(n_, {"binding": {**j_["binding"], "weights": WMISS}}, r_) for n_, j_, r_ in PP]
check("T2 item 12 repro: parity parts with 'missing' weights (equal to the current 'missing') FAIL", not WP.parity_parts_ok(PPm, CURm, AR_, "SIG")[0])
with _tf.TemporaryDirectory() as td:
    Bm = {**B_, "weights": WMISS}
    json.dump({"pass": True, "replay_pass": True, "sharded_equal": True, "device": "NVIDIA GeForce RTX 2080 Ti", "binding": Bm}, open(f"{td}/p.json", "w"))
    check("T2 item 12 repro: a parity record whose weights are unresolved sentinels is refused", not WP.score_parity_ok(f"{td}/p.json", Bm)[0])
check("T2 item 12: parts not bound BEFORE scoring are refused",
      not WP.parity_parts_ok([(n_, {"binding": {k: v for k, v in j_["binding"].items() if k != "bound_before_scoring"}}, r_) for n_, j_, r_ in PP], CUR, AR_, "SIG")[0])
_wr = getattr(WP, "weights_resolved", None)
check("T2 item 12: weights_resolved needs every expected key with a 64-hex digest", _wr is not None and _wr(WRES) and not _wr(WMISS)
      and not _wr({k: v for k, v in WRES.items() if k != "lpips_alex"}))
_scr = open("scripts/score_rgb.py").read()
check("T2 item 12: score_rgb binds code / weights / signed reference BEFORE scoring and hashes the bytes it parses (inputs, lag / cold refs)",
      -1 < _scr.find("W_BEFORE = metric_weights()") < _scr.find("exec(compile(TM_SRC") and "W_AFTER != W_BEFORE" in _scr
      and "R, _fsha = _consume(f)" in _scr and "R, sha = _consume(f); REF_IN[name]" in _scr and "json.loads(PREF_RAW)" in _scr and "runpy" not in _scr)
# item 14
now_ = time.time()
JB14 = {"alloc-201-1-1": {"kind": "score_x", "t0": now_ - 1800, "t": now_ - 5, "ended": False, "beat_s": 60}}
ar14 = WP.active_reserved_h([{"job": "201", "est_h": 1.0, "t": now_}], JB14, "score_x", now_)
check("T2 item 14 repro (Astra): a fresh 1 h reservation made after 0.5 h of setup holds the full 1 h", abs(ar14 - 1.0) < 1e-3, ar14)
_rec = getattr(WP, "reconcile_scoring", None)
_JL = {"alloc-101-1-1": {"kind": "score_x", "t0": 0, "t": 3600, "ended": True, "beat_s": 60},
       "alloc-102-1-1": {"kind": "score_x", "t0": 0, "t": 1800, "ended": True, "beat_s": 60}}
check("T2 item 14: every receipt job charged and finished, total within cap -> publication allowed",
      _rec is not None and _rec([{"job": "101"}, {"job": "102"}], _JL, "score_x", 5.0)[0])
for _nm, _rc, _jl, _cap in (("a partial ledger with only one of the two workers", [{"job": "101"}, {"job": "102"}], {"alloc-101-1-1": _JL["alloc-101-1-1"]}, 5.0),
                            ("a worker still live", [{"job": "101"}], {**_JL, "alloc-103-1-1": {"kind": "score_x", "t0": 0, "t": time.time(), "ended": False, "beat_s": 60}}, 5.0),
                            ("final charges over the cap", [{"job": "101"}, {"job": "102"}], _JL, 1.0),
                            ("no charges at all", [{"job": "101"}], {}, 5.0)):
    check(f"T2 item 14 repro: {_nm} -> publication refused", _rec is not None and not _rec(_rc, _jl, "score_x", _cap)[0])
check("T2 item 14: the decision reconciles accepted receipts with the final score ledger", "WP.reconcile_scoring(USED" in open("scripts/wan_panel.py").read())
# item 15
MR15b = {**MR15, "runs": {**MR15["runs"], "w/swap/f_s0.pt": {"ckpt_sha": "A" * 16, "ckpt_sha256": "A" * 64, "donors_sha256": "X" * 64}}}
check("T2 item 15 repro: the swap render consumed a different donor-plan snapshot than the one recorded -> refused", not WP.render_binding_ok(MR15b, "A" * 64, "D" * 64)[0])
MR15c = {**MR15, "runs": {**MR15["runs"], "w/hyb/f_s0.pt": {"ckpt_sha": "A" * 16, "ckpt_sha256": "A" * 16 + "B" * 48}}}
check("T2 item 15 repro: a rollout that consumed other checkpoint bytes (same 16-hex prefix) -> refused", not WP.render_binding_ok(MR15c, "A" * 64, "D" * 64)[0])
_pan = open("scripts/wan_panel.py").read(); _rol = open("scripts/wan_rollout.py").read()
check("T2 item 15: render reads the plan / checkpoint once, pins those bytes and hands the PINNED copies to the rollouts; rollout records consumed digests",
      'DJP = pin(_draw' in _pan and 'CKP = pin(_craw' in _pan and '"--donors", DJP' in _pan and '"--ckpt", CKP' in _pan
      and '"ckpt_sha256": CKPT_SHA256' in _rol and "DONORS_SHA256 = hashlib.sha256(_draw).hexdigest(); DONORS = json.loads(_draw)" in _rol)
check("T2 item 15: decide loads the checkpoint from the verified pinned bytes", 'CK = torch.load(io.BytesIO(_cr)' in _pan)

# ---- Neon 11:30 (round 3) A: memory request formula + source page-cache drop
_st = int(97.56e9)  # measured: tokens 86.59 + latents 4.78 + Wan snapshot 6.18 GB
_rss = 38.5 * (1 << 30)  # timing 3756964 trainer RSS
check("Neon A repro: the old staged + 48 GB request (~136G) puts staged + measured RSS above 85 % -> must be refused now",
      WS.mem_check(_st, 136 * (1 << 30))[0] is False and (_st + _rss) / (136 * (1 << 30)) > 0.85)
_g = WS.mem_request_g(_st)
check("Neon A: need = (97.56 GB + 45 GB) / 0.80 rounded up to 10 G = 170G, and the measured peak stays under 85 % of it",
      _g == 170 and WS.mem_check(_st, _g * (1 << 30))[0] is True and (_st + _rss) / (_g * (1 << 30)) < 0.85, (_g, (_st + _rss) / (_g * (1 << 30))))
_calls = []
_had = (hasattr(os, "posix_fadvise"), hasattr(os, "POSIX_FADV_DONTNEED"))
_orig = (getattr(os, "posix_fadvise", None), getattr(os, "POSIX_FADV_DONTNEED", None))
os.posix_fadvise = lambda fd, off, ln, adv: _calls.append((fd, off, ln, adv)); os.POSIX_FADV_DONTNEED = 4
try:
    with _tf.TemporaryDirectory() as td:
        open(f"{td}/src.bin", "wb").write(b"x" * 100000)
        _sha, _n = WS.copy_hash(f"{td}/src.bin", f"{td}/dst/out.bin")
finally:
    for _nm, _hv, _ov in (("posix_fadvise", _had[0], _orig[0]), ("POSIX_FADV_DONTNEED", _had[1], _orig[1])):
        if _hv:
            setattr(os, _nm, _ov)
        else:
            delattr(os, _nm)
check("Neon A repro: copy_hash drops the SOURCE file's page cache (posix_fadvise DONTNEED on the read fd, whole file)",
      len(_calls) == 1 and _calls[0][1:] == (0, 0, 4) and _n == 100000, _calls)
check("Neon A: slurm usage and docstring state the formula", "(staged bytes + 45 GB measured trainer RSS) / 0.80, rounded up to 10 G" in open("slurm/wan_teacher.sh").read()
      and "(staged bytes + 45 GB measured trainer RSS allowance) / 0.80" in open("mrv/wan_stage.py").read())
# ---- Neon 11:30 B: score ledger rows exactly as the cluster wrote them ("proc-<job>-..." with kind score_*)
now_ = time.time()
_CL = {"proc-3757121-48211-1764329000": {"kind": "score_parity", "t0": now_ - 1800, "t": now_ - 20, "ended": False, "beat_s": 60.0}}
check("Neon B repro: a live 2080 Ti worker written as proc-3757121-... holds its reservation (headroom not a no-op)",
      abs(WP.active_reserved_h([{"job": "3757121", "est_h": 1.0, "t": now_}], _CL, "score_parity", now_) - 1.0) < 1e-3)
_CL2 = {"proc-3757121-48211-1764329000": {"kind": "score_x", "t0": 0, "t": 3600, "ended": True, "beat_s": 60.0}}
check("Neon B repro: decide reconciles a receipt of job 3757121 with the cluster's proc-3757121-... charge",
      WP.reconcile_scoring([{"job": "3757121"}], _CL2, "score_x", 5.0)[0])
with _tf.TemporaryDirectory() as td:
    _lp = f"{td}/score_ledger.jsonl"
    with open(_lp, "w") as f_:  # the rows as written on the cluster (old Ledger naming)
        f_.write(json.dumps({"job": "proc-3757121-48211-1764329000", "kind": "score_parity", "t0": now_ - 600, "t": now_ - 30, "beat_s": 60.0}) + "\n")
    _jobs = WP.Ledger.read(_lp)
    _lsi = getattr(WP, "ledger_slurm_id", None)
    check("Neon B: Ledger.read of cluster rows + ledger_slurm_id", _lsi is not None and _lsi(next(iter(_jobs))) == "3757121" and _lsi("bogus") is None)
    os.environ["SLURM_JOB_ID"] = "3799999"
    _L = WP.Ledger(_lp, "score_s1_12k", write=True)
    del os.environ["SLURM_JOB_ID"]
    check("Neon B: an outer score_* heartbeat is named as an allocation from now on (alloc-<job>-...)", _L.job.startswith("alloc-3799999-"), _L.job)
# ---- Neon 11:30 C: guide encoding cached per frame sequence inside the load-once rollout process
_rol = open("scripts/wan_rollout.py").read()
check("Neon C: the guide Wan-VAE encoding + fold_src are cached per exact (drive, tick) frame sequence and reused across seeds / modes",
      'ekey = tuple((src[i][0]["sc"], int(src[i][1])) for i in fr)' in _rol and "extra = _ENC.get(ekey)" in _rol and "_ENC[ekey] = extra" in _rol
      and _rol.find("extra = _ENC.get(ekey)") < _rol.find("zg = WC.wan_encode(vae, gvid)"))
# ---- Astra T3 (last pre-GPU review) repros
# item 8: one valid read at t=100, rehearsal ends at 200, both reads fail at 300 -> coverage must NOT include the rehearsal
_rs8 = {"t0": 0, "dir": "/x/job_9", "version": "v2", "max_current": None, "peak": None, "n": 0, "n_valid": 0, "job": "9"}
import unittest.mock as _um
with _um.patch.object(WS, "_read_int", side_effect=[100, None]), _um.patch.object(WS.time, "time", return_value=100.0):
    WS.sample_once(_rs8, "/x/job_9", ("memory.peak", "memory.current"))
with _um.patch.object(WS, "_read_int", side_effect=[None, None]), _um.patch.object(WS.time, "time", return_value=300.0):
    WS.sample_once(_rs8, "/x/job_9", ("memory.peak", "memory.current"))
_mf8 = WP.memory_final({"rule": {"peak": 100}, "request_bytes": 170}, _rs8, 200.0, "9")
check("T3 item 8 repro (Astra): a failed read after the rehearsal does not extend coverage -> includes_rehearsal False, no PASS",
      _rs8.get("t_valid") == 100.0 and _rs8["t"] == 300.0 and _mf8["includes_rehearsal"] is False and _mf8["pass"] is False, (_rs8, _mf8))
with _um.patch.object(WS, "_read_int", side_effect=[120, 120]), _um.patch.object(WS.time, "time", return_value=310.0):
    WS.sample_once(_rs8, "/x/job_9", ("memory.peak", "memory.current"))
check("T3 item 8: a successful read after the rehearsal covers it", WP.memory_final({"rule": {"peak": 100}, "request_bytes": 170}, _rs8, 200.0, "9")["includes_rehearsal"] is True)
# item 12: a panel shard explicitly unbound before scoring is refused at panel intake
_ok12, _w12 = WP.score_binding_matches({"binding": {**bnd("hybrid", 0, 2), "bound_before_scoring": False}}, PRr)
_ok12b, _w12b = WP.score_binding_matches({"binding": bnd("hybrid", 0, 2)}, PRr)
check("T3 item 12: the same shard bound before scoring is admitted", _ok12b, _w12b)
check("T3 item 12 repro (Astra): a panel shard marked bound_before_scoring=False is refused", not _ok12 and "before scoring" in _w12, _w12)
# Neon C: cache fills priced separately (20 s encode + 100 s other per pass of 100 ticks, 8 ordinary renders -> 820 s, not 880 s)
_hit, _fill = 1.0, 0.2   # per tick: repeat work 1.0 s, fill 0.2 s
_h = WP.panel_render_h(200, _hit, 0.0, n_modes=3, enc_fill_tick_s=_fill)   # 100 dev ticks x 2 seeds; 3 modes + swap = 8 renders of 100 ticks
check("T3 Neon C repro (Astra): 8 ordinary-like renders of a 100-tick drive = 800 s repeat + one fill per distinct sequence (ordinary + swap)",
      abs(_h * 3600 - (8 * 100 * _hit + 2 * 100 * _fill)) < 1e-6, _h * 3600)
_src = open("scripts/wan_forecast.py").read() + open("scripts/wan_panel.py").read()
check("T3 Neon C: forecast prices roll_tick_hit_s + enc_fill_tick_s from the rehearsal; the rehearsal requires fill-then-hit",
      "roll_tick_hit_s" in _src and "enc_fill_tick_s=enc_fill" in _src and "guide-encoding cache did not fill then hit" in _src)
# Astra T3b repro: six drives 200, 160 x 5; the 200-tick receiver has a SHARED donor of n = 160 (40 unused ticks)
_dt3 = {"r0": 200, "r1": 160, "r2": 160, "r3": 160, "r4": 160, "r5": 160}
_dn3 = {"r0": {"donor": "r1", "mode": "shared", "n": 160}, **{f"r{i}": {"donor": f"r{(i % 5) + 1}", "mode": "full", "n": None} for i in range(1, 6)}}
_old3 = WP.panel_render_h(2 * 1000, 1.0, 0.0, donors=_dn3, enc_fill_tick_s=0.2) * 3600
_new3 = WP.panel_render_h(2 * 1000, 1.0, 0.0, donors=_dn3, enc_fill_tick_s=0.2, drive_ticks=_dt3) * 3600
_exp3 = (4 * 2000 + 2 * (160 + 5 * 160) + 2 * 160) * 1.0 + (1000 + (160 + 5 * 160) + 160) * 0.2  # = 10,664 s (Astra T3b)
check("T3b Neon C repro (Astra): a shared swap is priced at its planned n, not the receiver's full length (88 s less here)",
      abs(_new3 - _exp3) < 1e-6 and abs(_new3 - 10664.0) < 1e-6 and abs((_old3 - _new3) - 88.0) < 1e-6, (_old3, _new3, _exp3))
check("T3b Neon C: the forecast passes per-receiver lengths", "drive_ticks=_dt" in open("scripts/wan_forecast.py").read())

# ---- exit-6 adjudicator (council/review-20261128-1330-swap2-astra.md): synthetic pass, boundaries, refusals, repeat, wrong job / key
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("wan_gate_adjudicate", "scripts/wan_gate_adjudicate.py"); ADJ = _ilu.module_from_spec(_spec); _spec.loader.exec_module(ADJ)
ADJ_SHA = ADJ.sha256_file("scripts/wan_gate_adjudicate.py")
GK_A = "a1b2c3d4e5f60718"


def _adj_fixture(td, **kw):
    """an overfit run directory + gate registry exactly as scripts/train_wan_teacher.py writes them (NOT_REACHED, job 3757187)"""
    o = dict(kw)
    hist = o.pop("hist", [[0, 1.0]] + [[s, 1.0 - s / 4000] for s in range(100, 2001, 100)])  # 2000 -> 0.5 (ratio 0.5 boundary)
    counts = o.pop("counts", {"sample": [2, 3, 3], "roundtrip": [1, 1, 1], "tokens_only": [1, 2, 2], "none": [37, 63, 63]})
    f1 = {k: 2 * v[0] / max(1, 2 * v[0] + v[1] + v[2]) for k, v in counts.items()}
    l0 = hist[0][1]; lf = o.pop("final", dict((s, v) for s, v in hist).get(2000, 0.5))
    run = f"{td}/runs/wan_ctest_overfit_3757187"; os.makedirs(run, exist_ok=True)
    status = o.pop("status", "NOT_REACHED (loss ratio missed with placement passing): rerun longer / lr 3e-4")
    O = {"eval_loss_update0": l0, "eval_loss_final": lf, "ratio": lf / l0, "declared_ratio": 0.25, "loss_pass": False,
         "car_f1_sample": f1["sample"], "car_f1_roundtrip": f1["roundtrip"], "declared_f1_frac": 0.8, "f1_pass": True,
         "car_f1_controls": {"hybrid": f1["sample"], "tokens_only": f1["tokens_only"], "none": f1["none"]}, "roundtrip_positive": True,
         "counts": counts, "eval_history": hist, "clips": [["mid", ["scene-0001", 0, i]] for i in range(6)] + [["start", ["scene-0002", i]] for i in range(2)],
         "updates": 2000, "declared_updates": 2000, "status": status, "PASS": False, "gate_key": GK_A, "prior_not_reached": 0, "none_margin": 0.02}
    O.update({k: v for k, v in o.items() if k not in ("gates_extra", "gate_rec", "pin", "no_samples", "log_skip")})
    json.dump(O, open(f"{run}/overfit.json", "w"), indent=1)
    with open(f"{run}/log.jsonl", "w") as f_:
        for s, v in hist:
            if s not in o.get("log_skip", ()):
                f_.write(json.dumps({"update": s, "overfit_eval": [v, v, v], "mean": round(v, 5)}) + "\n")
    if not o.get("no_samples"):
        open(f"{run}/overfit_samples.png", "wb").write(b"\x89PNG fake")
    gp = f"{td}/gates.jsonl"
    rec = {"kind": "overfit", "gate_key": GK_A, "status": status, "out": "runs/wan_ctest_overfit_3757187" if not os.path.isabs(run) else run,
           "f1": O["car_f1_controls"], "ratio": O["ratio"], "job": "3757187", "time": 1.0}
    rec["out"] = run
    rec.update(o.get("gate_rec", {}))
    with open(gp, "w") as f_:
        f_.write(json.dumps({"kind": "resume_test", "gate_key": "otherkey", "status": "PASS", "time": 0.5}) + "\n")
        for r in o.get("gates_extra", []):
            f_.write("\n" + json.dumps(r) + "\n")
        f_.write("\n" + json.dumps(rec) + "\n")
    fz = f"{td}/FREEZE.md"
    open(fz, "w").write(f"```\n{ADJ_SHA if o.get('pin', True) else '0' * 64}  scripts/wan_gate_adjudicate.py\n```\n")
    return run, gp, fz


def _adj(td, job="3757187", key=GK_A, **kw):
    run, gp, fz = _adj_fixture(td, **kw)
    return ADJ.main(["--run_dir", run, "--gates", gp, "--job", job, "--gate_key", key, "--freeze", fz]), run, gp, fz


import contextlib as _cl, io as _io
_ADJ_TD = _tf.mkdtemp()
with _cl.redirect_stdout(_io.StringIO()):
    run, gp, fz = _adj_fixture(_ADJ_TD); _ADJ_B0 = open(gp, "rb").read()
    rc = ADJ.main(["--run_dir", run, "--gates", gp, "--job", "3757187", "--gate_key", GK_A, "--freeze", fz])
    b1 = open(gp, "rb").read()
    rc2 = ADJ.main(["--run_dir", run, "--gates", gp, "--job", "3757187", "--gate_key", GK_A, "--freeze", fz])
    b2 = open(gp, "rb").read()
G_ = [json.loads(l) for l in open(gp) if l.strip()]
added = [r for r in G_ if r.get("adjudicated")]
check("adjudicator: synthetic qualifying NOT_REACHED (ratio 0.50, hybrid = 0.80 x round trip) -> exactly ONE adjudicated PASS appended",
      rc == 0 and len(added) == 1 and added[0]["status"] == "PASS" and added[0]["kind"] == "overfit" and added[0]["gate_key"] == GK_A
      and added[0]["job"] == "3757187" and added[0]["adjudicator_sha256"] == ADJ_SHA and added[0]["original_verdict"] == "NOT_REACHED"
      and added[0]["measured_ratio"] == 0.5 and added[0]["car_f1_hybrid"] == 0.4 and added[0]["car_f1_roundtrip"] == 0.5 and added[0]["car_f1_none"] == 0.37, added)
check("adjudicator: existing registry lines unchanged (append only), the original NOT_REACHED kept",
      b1.startswith(_ADJ_B0) and sum(1 for r in G_ if str(r.get("status", "")).startswith("NOT_REACHED")) == 1 and len(G_) == 3)
check("adjudicator: a repeat call refuses and appends nothing (one adjudicated PASS max)", rc2 != 0 and b1 == b2)
WP.gate_append(gp, {"kind": "resume_test", "gate_key": GK_A, "status": "PASS"})
check("adjudicator: the frozen trainer's MODE=train gate check (mrv.wan_plan.gates_ok) accepts the adjudicated PASS under the same key",
      WP.gates_ok(gp, GK_A)[0] and not WP.gates_ok(gp, "otherkey")[0])
_sh_.rmtree(_ADJ_TD, ignore_errors=True)
_H = lambda tail: [[0, 1.0]] + [[s, 0.8 - s / 10000] for s in range(100, 1700, 100)] + [[s, v] for s, v in zip((1700, 1800, 1900, 2000), tail)]
for nm_, kw_, want in (
        ("boundary: ratio exactly 0.50 passes", {}, 0),
        ("boundary: ratio 0.5000001 refused", {"hist": [[0, 1.0]] + [[s, 1.0 - s / 4000] for s in range(100, 2000, 100)] + [[2000, 0.5000001]]}, 1),
        ("boundary: hybrid exactly 0.80 x round trip passes", {}, 0),
        ("boundary: hybrid just below 0.80 x round trip refused", {"counts": {"sample": [2, 3, 4], "roundtrip": [1, 1, 1], "tokens_only": [0, 0, 0], "none": [1, 30, 30]}}, 1),
        ("boundary: hybrid == no-input + 0.02 refused (strictly greater needed)", {"counts": {"sample": [2, 3, 3], "roundtrip": [1, 1, 1], "tokens_only": [0, 0, 0], "none": [19, 30, 32]}}, 1),
        ("boundary: hybrid > no-input + 0.02 by a hair passes", {"counts": {"sample": [2, 3, 3], "roundtrip": [1, 1, 1], "tokens_only": [0, 0, 0], "none": [37, 63, 63]}}, 0),
        ("boundary: 1,900 == 2,000 (not strictly decreasing) refused", {"hist": _H([0.45, 0.44, 0.43, 0.43])}, 1),
        ("boundary: 1,700 < 1,800 refused", {"hist": _H([0.44, 0.45, 0.43, 0.42])}, 1),
        ("refusal: status FAIL", {"status": "FAIL"}, 1),
        ("refusal: already PASS", {"PASS": True}, 1),
        ("refusal: read at update 1,999", {"updates": 1999}, 1),
        ("refusal: prior_not_reached 1 (second NOT_REACHED)", {"prior_not_reached": 1}, 1),
        ("refusal: seven clips", {"clips": [["mid", ["s", 0, i]] for i in range(7)]}, 1),
        ("refusal: duplicate clips", {"clips": [["mid", ["s", 0, 0]]] * 8}, 1),
        ("refusal: unsigned declared ratio", {"declared_ratio": 0.5}, 1),
        ("refusal: no key cars", {"counts": {"sample": [0, 0, 0], "roundtrip": [0, 0, 0], "tokens_only": [0, 0, 0], "none": [0, 0, 0]}}, 1),
        ("refusal: round-trip F1 0 (cars present, none kept)", {"counts": {"sample": [0, 0, 5], "roundtrip": [0, 3, 5], "tokens_only": [0, 0, 0], "none": [0, 0, 5]}}, 1),
        ("refusal: non-finite final loss", {"final": float("nan")}, 1),
        ("refusal: recorded F1 inconsistent with its counts", {"car_f1_sample": 0.9}, 1),
        ("refusal: recorded ratio inconsistent with the losses", {"ratio": 0.3}, 1),
        ("refusal: eval at 1,700 missing", {"hist": [e for e in _H([0.44, 0.43, 0.42, 0.41]) if e[0] != 1700]}, 1),
        ("refusal: log.jsonl lacks the 1,900 eval", {"log_skip": (1900,)}, 1),
        ("refusal: samples missing", {"no_samples": True}, 1),
        ("refusal: registry record ratio differs from overfit.json", {"gate_rec": {"ratio": 0.49}}, 1),
        ("refusal: registry record for another output dir", {"gate_rec": {"out": "runs/wan_ctest_overfit_other"}}, 1),
        ("refusal: registry record of another job", {"gate_rec": {"job": "3757999"}}, 1),
        ("refusal: an earlier NOT_REACHED for the same key (not the first)",
         {"gates_extra": [{"kind": "overfit", "gate_key": GK_A, "status": "NOT_REACHED (x)", "job": "3750000", "out": "runs/old"}]}, 1),
        ("refusal: an overfit PASS already exists for the key", {"gates_extra": [{"kind": "overfit", "gate_key": GK_A, "status": "PASS", "job": "3750001"}]}, 1),
        ("refusal: adjudicator sha not pinned (Neon has not verified it)", {"pin": False}, 1),
        # Neon verification fixes (council/adjudicator-verify-neon.md)
        ("Neon fix 1: NaN tokens_only F1 in both overfit.json and the registry refused", {"car_f1_controls": {"hybrid": 0.4, "tokens_only": float("nan"), "none": 0.37}}, 1),
        ("Neon fix 1: Infinity tokens_only F1 refused", {"car_f1_controls": {"hybrid": 0.4, "tokens_only": float("inf"), "none": 0.37}}, 1),
        ("Neon fix 1: tokens_only F1 inconsistent with its counts refused", {"car_f1_controls": {"hybrid": 0.4, "tokens_only": 0.99, "none": 0.37}}, 1),
        ("Neon fix 2: loss_pass True refused", {"loss_pass": True}, 1),
        ("Neon fix 2: f1_pass False refused", {"f1_pass": False}, 1),
        ("Neon fix 2: roundtrip_positive False refused", {"roundtrip_positive": False}, 1),
        ("Neon fix 3: prior_not_reached False (bool) refused", {"prior_not_reached": False}, 1),
        ("Neon fix 3: boolean counts refused", {"counts": {"sample": [2, 3, 3], "roundtrip": [1, 1, 1], "tokens_only": [True, True, True], "none": [37, 63, 63]}}, 1),
        ("Neon fix 3: boolean eval_history update refused", {"hist": [[False, 1.0]] + [[s, 1.0 - s / 4000] for s in range(100, 2001, 100)]}, 1)):
    with _tf.TemporaryDirectory() as td:
        with _cl.redirect_stdout(_io.StringIO()):
            rc_, run_, gp_, _ = _adj(td, **kw_)
        n_adj = sum(1 for l in open(gp_) if '"adjudicated": true' in l)
    check(f"adjudicator {nm_}", rc_ == want and n_adj == (1 if want == 0 else 0), (rc_, n_adj))
with _tf.TemporaryDirectory() as td:  # Neon fix 3: non-dict overfit.json is refused, not a crash
    run_, gp_, fz_ = _adj_fixture(td); json.dump([], open(f"{run_}/overfit.json", "w"))
    with _cl.redirect_stdout(_io.StringIO()):
        try:
            rc_ = ADJ.main(["--run_dir", run_, "--gates", gp_, "--job", "3757187", "--gate_key", GK_A, "--freeze", fz_]); crash_ = False
        except Exception:  # noqa: BLE001
            rc_, crash_ = None, True
    check("adjudicator Neon fix 3: a non-dict overfit.json is refused without a crash, nothing appended",
          not crash_ and rc_ != 0 and sum(1 for l in open(gp_) if '"adjudicated": true' in l) == 0, (rc_, crash_))
check("adjudicator Neon fix 1: the appended line is written with allow_nan=False", "allow_nan=False" in open("scripts/wan_gate_adjudicate.py").read())
for nm_, job_, key_ in (("wrong job 3757188", "3757188", GK_A), ("wrong gate key", "3757187", "ffffffffffffffff")):
    with _tf.TemporaryDirectory() as td:
        with _cl.redirect_stdout(_io.StringIO()):
            rc_, run_, gp_, _ = _adj(td, job=job_, key=key_)
        n_adj = sum(1 for l in open(gp_) if '"adjudicated": true' in l)
    check(f"adjudicator refusal: {nm_} -> nothing appended", rc_ != 0 and n_adj == 0)
check("adjudicator: no frozen file is touched (it imports nothing from the repo and writes only the registry append)",
      "import mrv" not in open("scripts/wan_gate_adjudicate.py").read() and "from mrv" not in open("scripts/wan_gate_adjudicate.py").read())

# ---- S1 resume control (council/s1-resume-r1-sign-astra.md + amendment): restore check, uncapped summary, distance, verdict
_tsrc = open("scripts/train_wan_teacher.py").read()
check("resume control: --save_at is outside the recipe and the gate key (numbered step-8 files do not change identity)",
      "save_at" not in WP.GATE_RECIPE_KEYS and '"save_at"' not in _tsrc[_tsrc.index("RECIPE = {k: getattr(a, k)"):_tsrc.index("GATE_KEY = WP.gate_key(")])
_rcs = open("slurm/wan_resume_control.sh").read()
check("resume control slurm: the exact frozen resume-test recipe, step-8 files kept, restore before forks, forks resume a sha-checked COPY",
      'C="--resume_test --kind resume_test --steps 16 --save_every 8 --val_every 0"' in _rcs and "$C --save_at 8,16" in _rcs
      and _rcs.index("wan_restore_check2.py restore") < _rcs.index("for i in 1 2 3 4")
      and "scripts/wan_fork_copy.py --src $A1/ckpt_8.pt --want $S8 --dst $F/ckpt.pt" in _rcs and "$C --save_at 16 --resume" in _rcs and "exit 5 ;;" in _rcs)
check("resume control slurm: one outer heartbeat on the S1 ledger, staging reused, no --gates anywhere in the allocation, refuses unpinned files",
      "beat $LEDGER alloc_resume_control" in _rcs and "--stage_dir $STAGE --keep_stage 1" in _rcs and "--gates" not in _rcs
      and "not pinned in council/FREEZE-s1.md" in _rcs and "MICRO=${MICRO:-1}; GRAD_CKPT=${GRAD_CKPT:-0}" in _rcs)
_vds = open("scripts/wan_resume_control_verdict.py").read()
check("resume control verdict: the frozen checker gets --gates ONLY in the all-pass branch (F1 vs A1, once); no adjudicated PASS",
      _vds.count("gates=a.gates") == 1 and 'if v == "PASS_ELIGIBLE":' in _vds and "adjudicated" not in _vds.split('"""', 2)[2])
with _tf.TemporaryDirectory() as td:
    _r = _sp.run([sys.executable, "scripts/wan_resume_control_verdict.py", "--job", "1", "--freeze", f"{td}/none.md", "--root", td],
                 capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("resume control verdict: refuses (exit 2) unless its files are pinned in FREEZE-s1.md", _r.returncode == 2 and "REFUSED" in _r.stdout, _r.stdout[-200:])
from mrv import wan_resume_ctl as RCm
_fc = lambda **kw: {"step": [16, 16], "expect_step": 16, "chain_equal": True, "init_equal": True, "adam_per_param_equal": True, "adam_max_is_expected": True,
                    "gate_key": ["k", "k"], "PASS": True, **kw}
_5u = {"focus_unique_farthest": True, "tie_for_top": False}; _5t = {"focus_unique_farthest": False, "tie_for_top": True}; _5o = {"focus_unique_farthest": False, "tie_for_top": False}
for nm_, args_, want in (("all four forks pass + restore + update 9", (True, True, [_fc()] * 4, False, _5o), "PASS_ELIGIBLE"),
                         ("restore not bitwise", (False, True, [_fc()] * 4, False, _5o), "FAIL_RESTORE"),
                         ("update-9 batch / lr differ", (True, False, [_fc()] * 4, False, _5o), "FAIL_RESTORE"),
                         ("a structural checker condition (chain) failed", (True, True, [_fc(), _fc(chain_equal=False), _fc(), _fc()], False, _5o), "FAIL_RESTORE"),
                         ("only three fork results", (True, True, [_fc()] * 3, False, _5o), "FAIL_RESTORE"),
                         ("a non-finite tensor", (True, True, [_fc()] * 4, True, _5o), "FAIL_RESTORE"),
                         ("a tolerance miss + A1 uniquely farthest", (True, True, [_fc(PASS=False)] + [_fc()] * 3, False, _5u), "DIAGNOSE"),
                         ("a tolerance miss + tie for farthest", (True, True, [_fc(PASS=False)] + [_fc()] * 3, False, _5t), "INCONCLUSIVE"),
                         ("a tolerance miss + another endpoint farthest", (True, True, [_fc(PASS=False)] * 4, False, _5o), "INCONCLUSIVE")):
    check(f"resume control verdict: {nm_} -> {want}", RCm.verdict(*args_)[0] == want, RCm.verdict(*args_))
_fw = RCm.five_way({("A1", "F1"): 5.0, ("A1", "F2"): 5.0, ("A1", "F3"): 5.0, ("A1", "F4"): 5.0, ("F1", "F2"): 1.0, ("F1", "F3"): 1.0, ("F1", "F4"): 1.0,
                    ("F2", "F3"): 1.0, ("F2", "F4"): 1.0, ("F3", "F4"): 1.0}, ["A1", "F1", "F2", "F3", "F4"])
check("five-way: A1 far from four mutually close forks -> uniquely farthest (mean of its four distances)", _fw["focus_unique_farthest"] and _fw["scores"]["A1"] == 5.0)
_d2 = {k: 1.0 for k in [("A1", "F1"), ("A1", "F2"), ("A1", "F3"), ("A1", "F4"), ("F1", "F2"), ("F1", "F3"), ("F1", "F4"), ("F2", "F3"), ("F2", "F4"), ("F3", "F4")]}
_fw2 = RCm.five_way(_d2, ["A1", "F1", "F2", "F3", "F4"])
check("five-way: all distances equal -> five-way tie, NOT an outlier (strict unique maximum required)", not _fw2["focus_unique_farthest"] and _fw2["tie_for_top"] and len(_fw2["leaders"]) == 5)
_d3 = dict(_d2); _d3[("F4", "A1")] = _d3.pop(("A1", "F4")); _d3[("F1", "F4")] = 9.0
check("five-way: a fork farther than A1 -> not an outlier; pairs read in either order", not RCm.five_way(_d3, ["A1", "F1", "F2", "F3", "F4"])["focus_unique_farthest"])
with _tf.TemporaryDirectory() as td:
    def _lg(path, recs):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write("".join(json.dumps(r) + "\n" for r in recs))
    base = {"update": 9, "batch_sha": "abc123", "lr": 1.8e-6, "loss": 0.3, "gn": 2.1}
    for i in range(1, 5):
        _lg(f"{td}/F{i}/log.jsonl", [{"startup": {}}, base])
    _lg(f"{td}/B/log.jsonl", [{"update": 1, "batch_sha": "x", "lr": 2e-7}, base])
    L9 = {f"F{i}": f"{td}/F{i}/log.jsonl" for i in range(1, 5)}
    check("update 9: equal batch hash / lr across forks, = old leg B, = the warm-up formula -> ok", RCm.update9_report(L9, f"{td}/B/log.jsonl", 1e-4 * 9 / 500)["ok"])
    _lg(f"{td}/F3/log.jsonl", [{**base, "batch_sha": "zzz"}])
    check("update 9 repro: one fork's batch hash differs -> fail", not RCm.update9_report(L9, f"{td}/B/log.jsonl", 1e-4 * 9 / 500)["ok"])
    _lg(f"{td}/F3/log.jsonl", [base])
    check("update 9 repro: lr differs from the warm-up value (off by one update) -> fail", not RCm.update9_report(L9, f"{td}/B/log.jsonl", 1e-4 * 10 / 500)["ok"])
    _lg(f"{td}/B/log.jsonl", [{**base, "batch_sha": "other"}])
    check("update 9 repro: forks agree but differ from old leg B's update 9 -> fail", not RCm.update9_report(L9, f"{td}/B/log.jsonl", 1e-4 * 9 / 500)["ok"])
    _lg(f"{td}/F2/log.jsonl", [{"update": 16, "batch_sha": "q", "lr": 1.0}])
    check("update 9 repro: a fork without an update-9 record -> fail", not RCm.update9_report(L9, f"{td}/B/log.jsonl", 1e-4 * 9 / 500)["ok"])
try:
    import torch as _torch
except ImportError:
    _torch = None
if _torch is None:
    print("SKIP resume control restore / summary tensors (torch unavailable here; runs in every slurm job)")
else:
    import copy as _cp, random as _rnd
    import numpy as _np
    nn_ = _torch.nn

    class _Tiny(nn_.Module):
        """trainable layout like WanCond: same-shape attn1 to_k / to_q LoRA-B, a gate, a frozen base weight"""
        def __init__(s):
            super().__init__()
            g = _torch.Generator().manual_seed(0)
            s.base = nn_.Parameter(_torch.randn(4, 4, generator=g), requires_grad=False)
            s.k_B = nn_.Parameter(_torch.zeros(4, 3)); s.q_B = nn_.Parameter(_torch.zeros(4, 3))
            s.gate = nn_.Parameter(_torch.zeros(4)); s.lora_A = nn_.Parameter(_torch.randn(3, 4, generator=g))
            s.many = nn_.ParameterList([nn_.Parameter(_torch.zeros(2)) for _ in range(30)])

        def named_parameters(s, *a, **k):
            for n, p_ in super().named_parameters(*a, **k):
                yield n.replace("k_B", "blocks.0.attn1.to_k.lora_B.default.weight").replace("q_B", "blocks.0.attn1.to_q.lora_B.default.weight"), p_

        def trainable(s):
            return [(n, p_) for n, p_ in s.named_parameters() if p_.requires_grad]

        def trainable_state(s):
            return {n: p_.detach().float().cpu().clone() for n, p_ in s.trainable()}

        def load_trainable(s, sd):
            own = dict(s.named_parameters())
            with _torch.no_grad():
                for n, v in sd.items():
                    own[n].copy_(v.to(own[n].dtype))

    def _train_ck(steps=8, seed=1):
        _torch.manual_seed(seed); _rnd.seed(seed); _np.random.seed(seed)
        m = _Tiny(); params = [q for _, q in m.trainable()]
        opt = _torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        g = _torch.Generator().manual_seed(seed)
        for _ in range(steps):
            for q in params:
                q.grad = _torch.randn(q.shape, generator=g) * 1e-2
            opt.step()
        return m, {"trainable": m.trainable_state(), "opt": opt.state_dict(), "step": steps,
                   "rng": {"torch": _torch.get_rng_state(), "cuda": None, "python": _rnd.getstate(), "numpy": _np.random.get_state()}}

    def _restore(ck):
        m = _Tiny(); params = [q for _, q in m.trainable()]
        opt = _torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        m.load_trainable(ck["trainable"]); opt.load_state_dict(ck["opt"])
        _torch.set_rng_state(ck["rng"]["torch"]); _rnd.setstate(ck["rng"]["python"]); _np.random.set_state(ck["rng"]["numpy"])
        return RCm.restore_report(ck, m.trainable(), opt.state_dict(), {"torch": _torch.get_rng_state(), "cuda": None, "python": _rnd.getstate(),
                                                                        "numpy": _np.random.get_state()})
    _, CK8 = _train_ck()
    rr = _restore(CK8)
    check("restore check: a trainer-format step-8 file restores bitwise by name (values, fp32, Adam slots / steps, groups, RNG)", rr["ok"], rr["why"])
    check("restore check: same-shape groups and the to_k / to_q pair are flagged as swap risks", rr["to_k_to_q_pairs"] == 1 and rr["same_shape_groups"] >= 1)
    sw = _cp.deepcopy(CK8)
    ks = list(sw["trainable"]); i_k = ks.index("blocks.0.attn1.to_k.lora_B.default.weight"); i_q = ks.index("blocks.0.attn1.to_q.lora_B.default.weight")
    ks[i_k], ks[i_q] = ks[i_q], ks[i_k]
    sw["trainable"] = {k: sw["trainable"][k] for k in ks}   # the saving process's order swapped, Adam state indices unchanged
    rsw = _restore(sw)
    check("restore check repro: a to_k / to_q order swap (same shape, loads without error) is caught by the name-order check",
          not rsw["ok"] and not rsw["order_equal"], rsw["why"])
    for nm_, mut in (("one weight bit flipped", lambda c: c["trainable"]["gate"].view(_torch.int32).__setitem__(0, c["trainable"]["gate"].view(_torch.int32)[0] ^ 1)),
                     ("a weight saved in bf16", lambda c: c["trainable"].__setitem__("gate", c["trainable"]["gate"].bfloat16())),
                     ("an Adam exp_avg_sq element changed", lambda c: c["opt"]["state"][2]["exp_avg_sq"].__setitem__(0, 7.0)),
                     ("an Adam step count changed", lambda c: c["opt"]["state"][1].__setitem__("step", _torch.tensor(7.0))),
                     ("a param-group lr changed", lambda c: c["opt"]["param_groups"][0].__setitem__("lr", 2e-4)),
                     ("the python RNG state changed", lambda c: c["rng"].__setitem__("python", (_rnd.seed(99), _rnd.getstate())[1]))):
        c_ = _cp.deepcopy(CK8)
        mut(c_)
        # a defective load path: the restoring process ends up with state c_ while the file says CK8 -> must be reported
        m2 = _Tiny(); p2 = [q for _, q in m2.trainable()]; o2 = _torch.optim.AdamW(p2, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        m2.load_trainable(c_["trainable"]); o2.load_state_dict(c_["opt"])
        r_ = RCm.restore_report(CK8, m2.trainable(), o2.state_dict(), {"torch": c_["rng"]["torch"], "cuda": None, "python": c_["rng"]["python"], "numpy": c_["rng"]["numpy"]})
        ok_ = not r_["ok"]
        check(f"restore check repro: {nm_} -> mismatch reported", ok_, r_["why"])
    bad = _cp.deepcopy(CK8); bad["opt"]["state"][1]["exp_avg"] = _torch.zeros(5)
    try:
        RCm.adam_by_name(bad); ok_ = False
    except ValueError:
        ok_ = True
    check("adam_by_name: an index whose moment shape does not match the saved name's tensor is refused", ok_)
    # uncapped counts + distance
    _, X = _train_ck(16, seed=1); Y = _cp.deepcopy(X)
    for j in range(30):
        Y["trainable"][f"many.{j}"] = Y["trainable"][f"many.{j}"] + 1e-3
    Y["opt"]["state"][0]["exp_avg"] = Y["opt"]["state"][0]["exp_avg"] + 1.0
    fcnt = RCm.family_counts(X, Y)
    check("summary: 30 failing weight tensors counted (the frozen checker prints at most 20); exp_avg failure counted apart",
          fcnt["weights"]["failing"] == 30 and fcnt["exp_avg"]["failing"] == 1 and fcnt["exp_avg_sq"]["failing"] == 0, {k: v["failing"] for k, v in fcnt.items()})
    check("summary: identical checkpoints -> zero failing, all bitwise", all(v["failing"] == 0 and v["bitwise"] == v["tensors"] for v in RCm.family_counts(X, X).values()))
    Z = _cp.deepcopy(X); Z["trainable"]["gate"] = Z["trainable"]["gate"].clone(); Z["trainable"]["gate"][0] += 1e-6
    nx = X["trainable"]["gate"].abs().max().item(); nz = Z["trainable"]["gate"].abs().max().item()
    exp_d = (Z["trainable"]["gate"] - X["trainable"]["gate"]).abs().max().item() / (1e-6 + 1e-3 * min(nx, nz))
    check("distance: Astra's d = max ||xi - xj||_inf / (1e-6 + 1e-3 min norms) over weights + both moments", abs(RCm.distance(X, Z) - exp_d) < 1e-6 * exp_d + 1e-9
          and RCm.distance(X, X) == 0.0, (RCm.distance(X, Z), exp_d))
    W_ = _cp.deepcopy(X); W_["opt"]["state"][3]["exp_avg_sq"][0] = float("nan")
    check("distance / summary: a non-finite moment -> infinite distance and a non-finite count", RCm.distance(X, W_) == float("inf")
          and RCm.family_counts(X, W_)["exp_avg_sq"]["nonfinite"] == 1)

# ---- deterministic replay (council/review-20261128-1730-fable.md option (iii) as amended by -swap-astra.md; prepared, not signed)
_dls = open("scripts/wan_det_launch.py").read(); _dsh = open("slurm/wan_det_resume.sh").read(); _dcs = open("scripts/wan_det_compare.py").read()
check("det launcher: the frozen trainer is executed unchanged by path (runpy, original argv; its bytes only read), so CODE_SHA / evidence / gate key "
      "are unchanged", 'runpy.run_path(target, run_name="__main__")' in _dls and 'TRAINER = "scripts/train_wan_teacher.py"' in _dls
      and 'open(target, "rb")' in _dls and "open(target, \"w" not in _dls and "CODE_SHA = WC.code_sha(__file__," in open("scripts/train_wan_teacher.py").read()
      and not any(f in WP.EVIDENCE_FILES for f in ("scripts/wan_det_launch.py", "scripts/wan_det_compare.py", "slurm/wan_det_resume.sh")))
check("det launcher: strict mode only (warn_only=False), default attention left to torch's deterministic FA2 / efficient paths, math only on request",
      "torch.use_deterministic_algorithms(True, warn_only=False)" in _dls and "warn_only=True)" not in _dls and '"--sdpa": "default"' in _dls
      and 'if sdpa == "math":' in _dls)
check("det slurm: tests BEFORE the billed heartbeat; strict 2-update smoke with dispatch record; S straight (--save_at 8,9,16); D1 / D2 resume "
      "SHA-verified copies of S's step-8 file (--save_at 9,16); refused op stops cleanly; nothing passed to the gate registry; pins required",
      _dsh.index("scripts/wan_tests.py") < _dsh.index("mrv.wan_plan beat") and "leg smoke 1 $SM --steps 2 --save_at 2" in _dsh
      and "leg S 0 $S --steps 16 --save_at 8,9,16" in _dsh and "leg D$n 0 $F --steps 16 --save_at 9,16 --resume" in _dsh
      and "scripts/wan_fork_copy.py --src $S/ckpt_8.pt --want $S8 --dst $F/ckpt.pt" in _dsh and "exit 11; fi" in _dsh and " --gates " not in _dsh
      and "not pinned in council/FREEZE-s1.md" in _dsh and 'C="--resume_test --kind resume_test --save_every 8 --val_every 0"' in _dsh
      and "beat $LEDGER alloc_det_resume" in _dsh and 'SDPA=${SDPA:-default}' in _dsh)
check("det compare: the frozen checker runs WITHOUT --gates and nothing is written to the gate registry",
      '[sys.executable, "scripts/wan_resume_check.py", a_ck, b_ck, "--expect_step", str(expect_step)]' in _dcs and '"--gates"' not in _dcs and "gate_append" not in _dcs
      and '"deterministic replay (no --gates)"' in _dcs)
_spec2 = _ilu.spec_from_file_location("wan_det_compare", "scripts/wan_det_compare.py"); DCMP = _ilu.module_from_spec(_spec2); _spec2.loader.exec_module(DCMP)
_ok = {"status": "ok", "exit_code": 0}
_T = {"S_D1": True, "S_D2": True, "D1_D2": True}
for nm_, eq_, sc_, st_, want in (("S == D1 == D2 at 9 and 16", {9: _T, 16: _T}, [_ok] * 4, True, "EXACT"),
                                 ("D1 == D2 != S at 16 only", {9: _T, 16: {"S_D1": False, "S_D2": False, "D1_D2": True}}, [_ok] * 4, True, "RESTART_CHANGES"),
                                 ("D1 == D2 != S already at 9", {9: {"S_D1": False, "S_D2": False, "D1_D2": True}, 16: {"S_D1": False, "S_D2": False, "D1_D2": True}},
                                  [_ok] * 4, True, "RESTART_CHANGES"),
                                 ("D1 != D2", {9: _T, 16: {"S_D1": True, "S_D2": False, "D1_D2": False}}, [_ok] * 4, True, "NOT_REPEATABLE"),
                                 ("an op refused deterministic mode", {9: _T, 16: _T}, [_ok, {"status": "DET_OP_REFUSED", "exit_code": 11, "refused_op": "index_add_cuda_"}, _ok, _ok],
                                  True, "NOT_REPEATABLE"),
                                 ("a leg missing / crashed (Fable 18:30: a crash never gets a result label)", {9: _T, 16: _T}, [_ok, _ok, _ok, {"status": "missing", "exit_code": -1}], True, "INVALID"),
                                 ("step-9 files missing", {16: _T}, [_ok] * 4, True, "INVALID"),
                                 ("bitwise but a frozen structural check failed", {9: _T, 16: _T}, [_ok] * 4, False, "INVALID")):
    check(f"det compare reading: {nm_} -> {want}", DCMP.reading(eq_, sc_, st_)[0] == want, DCMP.reading(eq_, sc_, st_))
check("det compare reading: RESTART_CHANGES says whether the divergence is already at update 9",
      "already at update 9" in DCMP.reading({9: {"S_D1": False, "S_D2": False, "D1_D2": True}, 16: {"S_D1": False, "S_D2": False, "D1_D2": True}}, [_ok] * 4)[1])
if _torch is None:
    print("SKIP det launcher / compare tensors (torch unavailable here; runs in every slurm job)")
else:
    with _tf.TemporaryDirectory() as td:
        tgt = f"{td}/dummy_trainer.py"
        open(tgt, "w").write(
            "import json, os, sys, torch, torch.nn.functional as F\n"
            "mode = sys.argv[1]\n"
            "q = torch.randn(1, 2, 8, 4, requires_grad=True); F.scaled_dot_product_attention(q, q, q).sum().backward()\n"
            "rec = {'file': __file__, 'argv': sys.argv, 'det': torch.are_deterministic_algorithms_enabled(),\n"
            "       'warn_only': torch.is_deterministic_algorithms_warn_only_enabled(), 'cudnn_det': torch.backends.cudnn.deterministic,\n"
            "       'cudnn_bench': torch.backends.cudnn.benchmark, 'cublas': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),\n"
            "       'math': torch.backends.cuda.math_sdp_enabled(), 'flash': torch.backends.cuda.flash_sdp_enabled(),\n"
            "       'mem': torch.backends.cuda.mem_efficient_sdp_enabled()}\n"
            "json.dump(rec, open(sys.argv[2], 'w'))\n"
            "if mode == 'refuse': raise RuntimeError(\"index_add_cuda_ does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'\")\n"
            "if mode == 'thread': raise SystemExit(\"data producer failed: RuntimeError('scatter_add_cuda_kernel does not have a deterministic implementation')\")\n"
            "if mode == 'four': raise SystemExit(4)\n")
        def _launch(mode, *extra):
            r = _sp.run([sys.executable, "scripts/wan_det_launch.py", "--sidecar", f"{td}/side_{mode}.json", "--target", tgt, *extra, "--", mode, f"{td}/seen_{mode}.json"],
                        capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}, "PYTHONPATH": os.getcwd()})
            return r, json.load(open(f"{td}/side_{mode}.json")), (json.load(open(f"{td}/seen_{mode}.json")) if os.path.exists(f"{td}/seen_{mode}.json") else {})
        r0, s0, seen = _launch("ok")
        check("det launcher: the target runs with strict deterministic algorithms (errors, not warnings), cudnn deterministic / no benchmark, "
              "CUBLAS_WORKSPACE_CONFIG=:4096:8; default attention flags untouched (FA2 / efficient allowed)",
              r0.returncode == 0 and seen.get("det") is True and seen.get("warn_only") is False and seen.get("cudnn_det") is True
              and seen.get("cudnn_bench") is False and seen.get("cublas") == ":4096:8" and seen.get("flash") is True and seen.get("mem") is True, (r0.stderr[-300:], seen))
        check("det launcher: the target sees its own path as __file__ and the original argv (so it hashes its own bytes as usual)",
              seen.get("file") == tgt and seen.get("argv") == [tgt, "ok", f"{td}/seen_ok.json"])
        check("det launcher: the sidecar records what torch reports was set, the target sha256, the label and exit 0",
              s0["status"] == "ok" and s0["exit_code"] == 0 and s0["switches"]["deterministic_algorithms"] is True and s0["switches"]["deterministic_warn_only"] is False
              and s0["switches"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and s0["switches"]["sdpa_mode"] == "default" and s0["target_sha256"] == WS.sha256_file(tgt)
              and s0["label"] == "deterministic replay")
        rm, sm, seenm = _launch("mathmode", "--sdpa", "math")
        check("det launcher: --sdpa math restricts attention to the math backend (flash / efficient / cuDNN off)",
              rm.returncode == 0 and seenm.get("math") is True and seenm.get("flash") is False and seenm.get("mem") is False and sm["switches"]["sdp_enabled_flags"]["flash"] is False)
        rs, ss, _ = _launch("smoke", "--smoke", "1")
        disp = ss.get("attention_dispatch") or {}
        check("det launcher --smoke: the ACTUAL attention ops dispatched on forward and backward are recorded from the profiler",
              rs.returncode == 0 and disp.get("ops") and disp.get("backward_seen") is True and "DET_SMOKE" in rs.stdout, disp)
        r1, s1, _ = _launch("refuse")
        check("det launcher: an op refusing deterministic mode -> exit 11, DET_OP_REFUSED, the op named (index_add_cuda_)",
              r1.returncode == 11 and s1["status"] == "DET_OP_REFUSED" and s1["refused_op"] == "index_add_cuda_" and "DET_OP_REFUSED" in r1.stdout, (r1.returncode, s1))
        r2, s2, _ = _launch("thread")
        check("det launcher: a refusal inside the trainer's data thread (SystemExit text) is also caught and named",
              r2.returncode == 11 and s2["refused_op"] == "scatter_add_cuda_kernel", (r2.returncode, s2))
        r3, s3, _ = _launch("four")
        check("det launcher: the trainer's own exit code passes through (4)", r3.returncode == 4 and s3["exit_code"] == 4 and s3["status"] == "exit")
    _, K16 = _train_ck(16, seed=3)
    K16.setdefault("pick_chain", "x"); K16.setdefault("gate_key", "6a01139c7338c56b")
    beq = DCMP.bit_equal(K16, _cp.deepcopy(K16))
    check("det compare: identical checkpoints are bit-equal (weights, Adam by name, groups, four RNG states, step, finite)", beq["equal"] and beq["finite"] and all(beq["rng_equal"].values()), beq)
    K2 = _cp.deepcopy(K16); K2["trainable"]["gate"] = K2["trainable"]["gate"].clone(); K2["trainable"]["gate"][0] = _torch.nextafter(K2["trainable"]["gate"][0], _torch.tensor(1.0))
    b2 = DCMP.bit_equal(K16, K2)
    check("det compare repro: ONE ulp in one weight -> not equal, uncapped counts show 1 not-bitwise weight tensor (within the frozen tolerance)",
          not b2["equal"] and b2["families"]["weights"]["not_bitwise"] == 1 and b2["families"]["weights"]["failing"] == 0, b2)
    for nm_, mut in (("an Adam exp_avg element", lambda c: c["opt"]["state"][0]["exp_avg"].__setitem__(0, c["opt"]["state"][0]["exp_avg"][0] + 1e-9)),
                     ("an Adam step count", lambda c: c["opt"]["state"][1].__setitem__("step", _torch.tensor(15.0))),
                     ("the torch RNG state", lambda c: c["rng"].__setitem__("torch", _torch.zeros_like(c["rng"]["torch"]))),
                     ("the pick chain", lambda c: c.__setitem__("pick_chain", "other")),
                     ("a non-finite weight in both", None)):
        c_ = _cp.deepcopy(K16)
        if mut is None:
            c_["trainable"]["gate"] = c_["trainable"]["gate"].clone(); c_["trainable"]["gate"][1] = float("nan")
            check(f"det compare repro: {nm_} -> not equal (finite required)", not DCMP.bit_equal(c_, _cp.deepcopy(c_))["equal"])
            continue
        mut(c_)
        check(f"det compare repro: {nm_} differs -> not bit-equal", not DCMP.bit_equal(K16, c_)["equal"])

# ---- deterministic replay: Neon's fixes F1-F3 (council/det-replay-verify-neon.md)
_dsh = open("slurm/wan_det_resume.sh").read(); _dcs = open("scripts/wan_det_compare.py").read()
check("det F1: the slurm job runs the exact restore check on S's ckpt_8.pt BEFORE D1 / D2 and stops on a mismatch",
      _dsh.index("leg S 0 $S") < _dsh.index("wan_restore_check2.py restore --ckpt $S/ckpt_8.pt") < _dsh.index("for n in 1 2; do")
      and "DET_RESUME FAIL_RESTORE" in _dsh and "exit 5 ;;" in _dsh and 'DET_RESUME INVALID (tooling)' in _dsh)
check("det F1: the comparator requires the restore record for exactly S's ckpt_8.pt and runs the update-9 report on D1 / D2",
      'rst.get("ckpt_sha256") != s8_sha' in _dcs and "RC.update9_report({k: f\"{dirs[k]}/log.jsonl\" for k in (\"D1\", \"D2\")}" in _dcs)
for nm_, kw_, want in (("setup (pins / switches) failed", {"setup_ok": False}, "INVALID"), ("restore / update 9 failed", {"restore_ok": False}, "FAIL_RESTORE"),
                       ("structure failed", {"structural_ok": False}, "INVALID")):
    check(f"det compare reading: {nm_} -> {want}", DCMP.reading({9: _T, 16: _T}, [_ok] * 4, **kw_)[0] == want)
if _torch is not None:
    _spec3 = _ilu.spec_from_file_location("wan_det_compare3", "scripts/wan_det_compare.py"); DC3 = _ilu.module_from_spec(_spec3); _spec3.loader.exec_module(DC3)
    pz, nz = _torch.tensor([0.0, 1.0]), _torch.tensor([-0.0, 1.0])
    check("det F2 repro: +0.0 vs -0.0 -> torch.equal says equal, raw-byte equality says NOT equal", _torch.equal(pz, nz) and not DC3.raw_equal(pz, nz)
          and DC3.raw_equal(pz, pz.clone()) and not DC3.raw_equal(pz, pz.double()) and DC3.raw_equal(_torch.tensor(3.0), _torch.tensor(3.0)))
    def _mk(steps, seed=3):
        _, ck = _train_ck(steps, seed=seed)
        ck.update(pick_chain="chain", gate_key="6a01139c7338c56b", init_sha="init", args={"lr": 1e-4, "warmup": 500})
        return ck
    K9, K16b = _mk(9), _mk(16)
    Kz = _cp.deepcopy(K16b); Kz["trainable"]["gate"] = Kz["trainable"]["gate"].clone(); Kz["trainable"]["gate"][2] = 0.0
    Kn = _cp.deepcopy(Kz); Kn["trainable"]["gate"] = Kn["trainable"]["gate"].clone(); Kn["trainable"]["gate"][2] = -0.0
    bz = DC3.bit_equal(Kz, Kn)
    check("det F2 repro: a checkpoint pair differing only by +0.0 / -0.0 in one weight -> not bit-equal (raw bytes), counted", not bz["equal"]
          and bz["families"]["raw_byte_differences"]["weights"] == 1, bz)
    Ma = _cp.deepcopy(K16b); Mb = _cp.deepcopy(K16b)
    Ma["opt"]["state"][0]["exp_avg"] = Ma["opt"]["state"][0]["exp_avg"].clone(); Ma["opt"]["state"][0]["exp_avg"][0] = 0.0
    Mb["opt"]["state"][0]["exp_avg"] = Mb["opt"]["state"][0]["exp_avg"].clone(); Mb["opt"]["state"][0]["exp_avg"][0] = -0.0
    check("det F2 repro: an Adam moment differing only by +0.0 / -0.0 -> not bit-equal", not DC3.bit_equal(Ma, Mb)["equal"])
    ok9, _w = DC3.explicit_structure({"S": K9, "D1": _cp.deepcopy(K9), "D2": _cp.deepcopy(K9)}, 9)
    check("det F2: explicit structure at 9 (step 9, max Adam step 9, init_sha equal, gate key 6a01139c7338c56b) passes on a true step-9 set", ok9, _w)
    for nm_, mut in (("a file at step 16 read as step 9", lambda c: c.update(step=16)), ("another gate key", lambda c: c.update(gate_key="ffff")),
                     ("a different init_sha", lambda c: c.update(init_sha="other")), ("a missing init_sha", lambda c: c.pop("init_sha")),
                     ("max Adam step 8", lambda c: [st.__setitem__("step", _torch.tensor(8.0)) for st in c["opt"]["state"].values()])):
        c_ = _cp.deepcopy(K9); mut(c_)
        check(f"det F2 repro: explicit structure at 9 with {nm_} -> fails", not DC3.explicit_structure({"S": K9, "D1": c_, "D2": _cp.deepcopy(K9)}, 9)[0])
    good_sc = {"status": "ok", "exit_code": 0, "target": "scripts/train_wan_teacher.py", "target_sha256": "T" * 64, "launcher_sha256": "L" * 64,
               "switches": {"deterministic_algorithms": True, "deterministic_warn_only": False, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                            "cuda_initialized_before_switches": False, "cudnn_deterministic": True, "cudnn_benchmark": False}}
    check("det F3: a sidecar with the strict switches on the frozen trainer passes", DC3.sidecar_ok(good_sc, "T" * 64, "L" * 64)[0])
    for nm_, mut in (("warn_only True", lambda c: c["switches"].__setitem__("deterministic_warn_only", True)),
                     ("deterministic algorithms off", lambda c: c["switches"].__setitem__("deterministic_algorithms", False)),
                     ("CUDA initialised before the switches", lambda c: c["switches"].__setitem__("cuda_initialized_before_switches", True)),
                     ("CUBLAS_WORKSPACE_CONFIG unset", lambda c: c["switches"].__setitem__("CUBLAS_WORKSPACE_CONFIG", None)),
                     ("cudnn benchmark on", lambda c: c["switches"].__setitem__("cudnn_benchmark", True)),
                     ("a target that is not the frozen trainer", lambda c: c.__setitem__("target_sha256", "X" * 64)),
                     ("another launcher", lambda c: c.__setitem__("launcher_sha256", "Y" * 64)),
                     ("a non-zero exit", lambda c: c.__setitem__("exit_code", 4))):
        c_ = _cp.deepcopy(good_sc); mut(c_)
        check(f"det F3 repro: sidecar with {nm_} -> rejected", not DC3.sidecar_ok(c_, "T" * 64, "L" * 64)[0])
    with _tf.TemporaryDirectory() as td:
        fz = f"{td}/FREEZE.md"
        open(fz, "w").write("```\n" + "".join(f"{x}  {y}\n" for x, y in ((WS.sha256_file(f_), f_) for f_ in
                                                                     ("scripts/train_wan_teacher.py", "scripts/wan_det_compare.py", "scripts/wan_det_launch.py", "scripts/wan_restore_check2.py"))) + "```\n")
        check("det F3: pin_of reads the frozen trainer's pin", DC3.pin_of(fz, "scripts/train_wan_teacher.py") == WS.sha256_file("scripts/train_wan_teacher.py")
              and DC3.pin_of(fz, "nope.py") is None)
        J9, R_ = "9999", td
        D_ = f"{td}/wan_det_resume_{J9}"; os.makedirs(D_)
        for k in ("S", "D1", "D2"):
            d = f"{td}/wan_ctest_det{k}_{J9}"; os.makedirs(d)
            _torch.save(K9, f"{d}/ckpt_9.pt"); _torch.save(K16b, f"{d}/ckpt_16.pt")
            if k == "S":
                _torch.save(_mk(8), f"{d}/ckpt_8.pt")
            open(f"{d}/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "b9", "lr": 1e-4 * 9 / 500, "loss": 0.3, "gn": 2.0}) + "\n"
                                              + json.dumps({"update": 16, "step_s": 3.1, "e2e_s": 3.3, "batch_sha": "b16", "lr": 1.0}) + "\n")
        os.makedirs(f"{td}/wan_ctest_resB_3757188")
        open(f"{td}/wan_ctest_resB_3757188/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "b9", "lr": 1e-4 * 9 / 500}) + "\n")
        s8sha = WS.sha256_file(f"{td}/wan_ctest_detS_{J9}/ckpt_8.pt")
        def _write_sidecars(**over):
            for k in ("smoke", "S", "D1", "D2"):
                sc = _cp.deepcopy(good_sc); sc.update(target_sha256=WS.sha256_file("scripts/train_wan_teacher.py"), launcher_sha256=WS.sha256_file("scripts/wan_det_launch.py"))
                if k == "smoke":
                    sc["attention_dispatch"] = {"backends": ["flash"], "backward_seen": True}
                sc["switches"].update(over)
                json.dump(sc, open(f"{D_}/det_{k}.json", "w"))
        def _write_restore(ok=True, ck=s8sha, ran=True):
            json.dump({"ok": ok, "ran": ran, "ckpt_sha256": ck, "restore_check_sha256": WS.sha256_file("scripts/wan_restore_check2.py")}, open(f"{D_}/restore.json", "w"))
        def _run():
            with _cl.redirect_stdout(_io.StringIO()):
                rc_ = DC3.main(["--job", J9, "--root", R_, "--freeze", fz])
            return rc_, json.load(open(f"{D_}/compare.json"))
        _write_sidecars(); _write_restore()
        rc_e, cj = _run()
        check("det compare end to end: pinned, strict sidecars, restore PASS for S's ckpt_8.pt, update 9 equal, structure at 9 and 16, raw bytes equal "
              "-> EXACT; S/ckpt_8.pt sha, both frozen reports at 9 and 16, dispatch recorded; no gate file",
              rc_e == 0 and cj["reading"] == "EXACT" and cj["S_ckpt_8_sha256"] == s8sha and len(cj["frozen_checker_reports"]) == 4
              and all(r.get("PASS") for r in cj["frozen_checker_reports"].values()) and cj["attention_dispatch"]["backends"] == ["flash"]
              and cj["update9"]["ok"] and not any("gates" in f_ for f_ in os.listdir(td)), (cj.get("reading"), cj.get("why"), cj.get("sidecar_checks")))
        _write_restore(ok=False); rc_r, cj = _run()
        check("det F1 repro: restore record not PASS -> FAIL_RESTORE", rc_r == 1 and cj["reading"] == "FAIL_RESTORE", cj.get("reading"))
        for _k in ("D1", "D2"):  # Neon F1b: the job stops before D1 / D2 on a restore mismatch -> their sidecars are absent
            os.rename(f"{D_}/det_{_k}.json", f"{D_}/det_{_k}.json.bak")
        rc_r, cj = _run()
        check("det F1b repro (Neon): restore record not PASS and D1 / D2 never ran (sidecars absent) -> FAIL_RESTORE, not NOT_REPEATABLE",
              rc_r == 1 and cj["reading"] == "FAIL_RESTORE", (cj.get("reading"), cj.get("why")))
        for _k in ("D1", "D2"):
            os.rename(f"{D_}/det_{_k}.json.bak", f"{D_}/det_{_k}.json")
        _write_restore(ck="0" * 64); rc_r, cj = _run()
        check("det F1 repro: a restore record for ANOTHER file than S's ckpt_8.pt -> INVALID (tooling: wrong input), not a restore result",
              cj["reading"] == "INVALID", cj.get("reading"))
        _write_restore(ok=False, ran=False); rc_r, cj = _run()
        check("det 3757463 repro: the restore check could NOT run (ran false) -> INVALID, never FAIL_RESTORE", cj["reading"] == "INVALID" and cj["restore_tooling"], cj.get("reading"))
        for _k in ("D1", "D2"):
            os.rename(f"{D_}/det_{_k}.json", f"{D_}/det_{_k}.json.bak")
        rc_r, cj = _run()
        check("det 3757463 repro: could-not-run and D1 / D2 never ran -> still INVALID (not FAIL_RESTORE, not NOT_REPEATABLE)", cj["reading"] == "INVALID", cj.get("reading"))
        for _k in ("D1", "D2"):
            os.rename(f"{D_}/det_{_k}.json.bak", f"{D_}/det_{_k}.json")
        os.remove(f"{D_}/restore.json"); rc_r, cj = _run()
        check("Neon 18:41 F2 repro (det compare): smoke and S finished, NO restore.json (the check died without a record) -> INVALID (tooling), "
              "never FAIL_RESTORE / NOT_REPEATABLE", cj["reading"] == "INVALID" and cj["restore_tooling"], (cj.get("reading"), cj.get("why")))
        for _k in ("D1", "D2"):
            os.rename(f"{D_}/det_{_k}.json", f"{D_}/det_{_k}.json.bak")
        rc_r, cj = _run()
        check("Neon 18:41 F2 repro (det compare): S finished, no restore.json, D1 / D2 never ran -> INVALID", cj["reading"] == "INVALID", cj.get("reading"))
        for _k in ("D1", "D2"):
            os.rename(f"{D_}/det_{_k}.json.bak", f"{D_}/det_{_k}.json")
        _write_restore()
        open(f"{td}/wan_ctest_detD2_{J9}/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "OTHER", "lr": 1e-4 * 9 / 500}) + "\n")
        rc_r, cj = _run()
        check("det F1 repro: D2's update-9 batch hash differs -> FAIL_RESTORE", cj["reading"] == "FAIL_RESTORE" and not cj["update9"]["ok"], cj.get("reading"))
        open(f"{td}/wan_ctest_detD2_{J9}/log.jsonl", "w").write("")
        rc_r, cj = _run()
        check("guard F3 repro (det compare): restore PASS, D2's log has NO update-9 record -> INVALID (tooling), not FAIL_RESTORE",
              cj["reading"] == "INVALID" and cj["restore_tooling"], (cj.get("reading"), cj.get("why")))
        os.rename(f"{td}/wan_ctest_resB_3757188/log.jsonl", f"{td}/refB.bak"); rc_r, cj = _run()
        check("guard F3 repro (det compare): the reference leg B update-9 record missing -> INVALID", cj["reading"] == "INVALID", cj.get("reading"))
        os.rename(f"{td}/refB.bak", f"{td}/wan_ctest_resB_3757188/log.jsonl")
        open(f"{td}/wan_ctest_detD2_{J9}/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "b9", "lr": 1e-4 * 9 / 500}) + "\n")
        _write_sidecars(deterministic_warn_only=True); rc_r, cj = _run()
        check("det F3 repro: a leg ran with warn_only True -> INVALID", cj["reading"] == "INVALID", cj.get("reading"))
        _write_sidecars()
        open(fz, "w").write("```\n```\n"); rc_r, cj = _run()
        check("det F3 repro: launcher / comparator / restore check not pinned -> INVALID", cj["reading"] == "INVALID" and not all(cj["pins"].values()), cj.get("reading"))
        open(fz, "w").write("```\n" + "".join(f"{x}  {y}\n" for x, y in ((WS.sha256_file(f_), f_) for f_ in
                                                                     ("scripts/train_wan_teacher.py", "scripts/wan_det_compare.py", "scripts/wan_det_launch.py", "scripts/wan_restore_check2.py"))) + "```\n")
        _torch.save(Kn, f"{td}/wan_ctest_detS_{J9}/ckpt_16.pt"); _torch.save(Kz, f"{td}/wan_ctest_detD1_{J9}/ckpt_16.pt"); _torch.save(Kz, f"{td}/wan_ctest_detD2_{J9}/ckpt_16.pt")
        rc_r, cj = _run()
        check("det F2 repro end to end: S differs from D1 / D2 only by a -0.0 at 16 -> RESTART_CHANGES (torch.equal would have said EXACT)",
              cj["reading"] == "RESTART_CHANGES", (cj.get("reading"), cj.get("why")))
        bad = _cp.deepcopy(K9); bad["gate_key"] = "ffff"
        for k in ("S", "D1", "D2"):
            _torch.save(bad, f"{td}/wan_ctest_det{k}_{J9}/ckpt_9.pt")
        _torch.save(Kz, f"{td}/wan_ctest_detS_{J9}/ckpt_16.pt")
        rc_r, cj = _run()
        check("det F2 repro end to end: step-9 files under another gate key -> INVALID (structure at 9)", cj["reading"] == "INVALID"
              and not cj["structure"]["9"]["explicit_ok"], (cj.get("reading"), cj.get("structure")))

# ---- job 3757463 fix: restore check v2 (could-not-run vs mismatch), verdict v2 (INVALID for tooling), reuse mode
_r2 = open("scripts/wan_restore_check2.py").read(); _rcs = open("slurm/wan_resume_control.sh").read()
check("3757463: the pinned v1 restore check / verdict stay untouched; v2 files are new",
      WS.sha256_file("scripts/wan_restore_check.py") == "7d94dd7fe85fda204c0aeab3065ad791df870a56c8201e5db0ab74f79b80f0c6"
      and WS.sha256_file("scripts/wan_resume_control_verdict.py") == "926a0672afd2939c6ff6253f49de58110945d8f58a1c0edb59ec11dcdae9746f")
check("3757463: restore check v2 exits 0 PASS / 5 MISMATCH / 3 COULD_NOT_RUN and wraps every pre-comparison step",
      "EXIT_OK, EXIT_MISMATCH, EXIT_COULD_NOT_RUN = 0, 5, 3" in _r2 and _r2.count("could_not_run(") >= 4 and 'resolve_wan(a.wan, A["wan"])' in _r2)
check("3757463: the control slurm maps restore exit 3 -> INVALID (tooling), 5 -> FAIL_RESTORE, and uses the v2 files + reuse check",
      '3) echo "RESUME_CONTROL INVALID (tooling)' in _rcs and '5) echo "RESUME_CONTROL FAIL_RESTORE' in _rcs and "wan_restore_check2.py restore" in _rcs
      and "wan_resume_control_verdict2.py" in _rcs and "wan_resume_reuse_check.py --job $REUSE_JOB" in _rcs and "wan_restore_check.py " not in _rcs
      and _rcs.index("scripts/wan_tests.py") < _rcs.index("mrv.wan_plan beat"))
with _tf.TemporaryDirectory() as td:
    _r = _sp.run([sys.executable, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{td}/missing.pt", "--out", f"{td}/r.json"], capture_output=True, text=True,
                 env={**os.environ, "PYTHONPATH": os.getcwd()})
    _j = json.load(open(f"{td}/r.json")) if os.path.exists(f"{td}/r.json") else {}
    check("3757463 repro: a restore check that cannot load its input exits 3 with ran false / COULD_NOT_RUN (not 5, not 1)",
          _r.returncode == 3 and _j.get("ran") is False and _j.get("status") == "COULD_NOT_RUN", (_r.returncode, _j.get("status"), _r.stdout[-200:]))
    os.makedirs(f"{td}/rc"); open(f"{td}/rc/control.sh", "w").write("")
    # reuse check: a tampered step-8 file is refused before anything runs
    J7 = "7777"
    for k in ("A1", "A2"):
        os.makedirs(f"{td}/wan_ctest_ctl{k}_{J7}")
        open(f"{td}/wan_ctest_ctl{k}_{J7}/ckpt_8.pt", "wb").write(k.encode() * 100)
    os.makedirs(f"{td}/wan_resume_control_{J7}")
    open(f"{td}/wan_resume_control_{J7}/step8.sha256", "w").write("".join(f"{WS.sha256_file(f'{td}/wan_ctest_ctl{k}_{J7}/ckpt_8.pt')}  {td}/wan_ctest_ctl{k}_{J7}/ckpt_8.pt\n" for k in ("A1", "A2")))
    open(f"{td}/wan_ctest_ctlA2_{J7}/ckpt_8.pt", "ab").write(b"x")
    _r = _sp.run([sys.executable, "scripts/wan_resume_reuse_check.py", "--job", J7, "--root", td, "--out", f"{td}/reuse.json"], capture_output=True, text=True,
                 env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("3757463 reuse repro: an A2 step-8 file that differs from step8.sha256 -> refused (exit 2) before anything runs, no record",
          _r.returncode == 2 and "REUSE refused" in _r.stdout and not os.path.exists(f"{td}/reuse.json"), _r.stdout[-200:])
    os.remove(f"{td}/wan_resume_control_{J7}/step8.sha256")
    _r = _sp.run([sys.executable, "scripts/wan_resume_reuse_check.py", "--job", J7, "--root", td, "--out", f"{td}/reuse.json"], capture_output=True, text=True,
                 env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("3757463 reuse repro: no step8.sha256 -> refused", _r.returncode == 2)
    _r = _sp.run([sys.executable, "scripts/wan_resume_control_verdict2.py", "--job", "1", "--freeze", f"{td}/none.md", "--root", td],
                 capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    check("3757463: verdict v2 refuses (exit 2) unless its files are pinned", _r.returncode == 2 and "REFUSED" in _r.stdout)
if _torch is not None:
    with _tf.TemporaryDirectory() as td:
        # restore check v2 with a model that cannot be built (bogus Wan path) -> exit 3, path source recorded; a staged folder with
        # both configs is preferred, one without them is not
        ck8 = _mk(8); ck8["args"] = {"wan": f"{td}/nowhere", "rank": 4, "tok_ticks": "last", "use_tokens": True, "grad_ckpt": False, "seed": 0,
                                     "lr": 1e-4, "warmup": 500, "prompt_embed": ""}
        _torch.save(ck8, f"{td}/c8.pt")
        os.makedirs(f"{td}/staged/transformer"); os.makedirs(f"{td}/staged/vae")
        for sub in ("transformer", "vae"):
            open(f"{td}/staged/{sub}/config.json", "w").write("not json: fails fast")  # never a buildable config (a {} config builds a full-size Wan)
        os.makedirs(f"{td}/empty")
        for nm_, wan_, src_ in (("a loadable-looking staged folder", f"{td}/staged", "staged folder"), ("a staged folder without configs", f"{td}/empty", "recipe repo id")):
            _r = _sp.run([sys.executable, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{td}/c8.pt", "--wan", wan_, "--out", f"{td}/r.json"],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd(), "HF_HUB_OFFLINE": "1"})
            _j = json.load(open(f"{td}/r.json"))
            check(f"3757463 repro: model not buildable from {nm_} -> exit 3 COULD_NOT_RUN, source '{src_}' recorded",
                  _r.returncode == 3 and _j.get("status") == "COULD_NOT_RUN" and str(_j.get("wan_source", "")).startswith(src_), (_r.returncode, _j.get("wan_source"), _j.get("error")))
        # verdict v2 end to end: could-not-run -> INVALID; a real mismatch -> FAIL_RESTORE; all equal -> the FROZEN checker appends a plain PASS
        R_, JF, JA = td, "8888", "7777"
        K16v = _mk(16)
        for k, j in (("A1", JA), ("A2", JA)):
            os.makedirs(f"{td}/wan_ctest_ctl{k}_{j}", exist_ok=True); _torch.save(K16v, f"{td}/wan_ctest_ctl{k}_{j}/ckpt.pt")
        _torch.save(_mk(8), f"{td}/wan_ctest_ctlA1_{JA}/ckpt_8.pt")
        for i in range(1, 5):
            os.makedirs(f"{td}/wan_ctest_ctlF{i}_{JF}"); _torch.save(K16v, f"{td}/wan_ctest_ctlF{i}_{JF}/ckpt.pt")
            _torch.save(K16v, f"{td}/wan_ctest_ctlF{i}_{JF}/ckpt_16.pt")   # the fork's own update-16 output (--save_at 16)
        for k in ("A", "B"):
            os.makedirs(f"{td}/wan_ctest_res{k}_3757188"); _torch.save(K16v, f"{td}/wan_ctest_res{k}_3757188/ckpt.pt")
        Dv = f"{td}/wan_resume_control_{JF}"; os.makedirs(Dv)
        fzv = f"{td}/FREEZE.md"
        open(fzv, "w").write("```\n" + "".join(f"{WS.sha256_file(f_)}  {f_}\n" for f_ in ("scripts/wan_resume_control_verdict2.py", "scripts/wan_restore_check2.py",
                                                                                         "scripts/wan_resume_summary.py", "mrv/wan_resume_ctl.py")) + "```\n")
        a18 = WS.sha256_file(f"{td}/wan_ctest_ctlA1_{JA}/ckpt_8.pt"); v2sha = WS.sha256_file("scripts/wan_restore_check2.py")
        def _vrun(restore, u9):
            json.dump(restore, open(f"{Dv}/restore.json", "w")); json.dump(u9, open(f"{Dv}/update9.json", "w"))
            with _cl.redirect_stdout(_io.StringIO()):
                _spv = _ilu.spec_from_file_location("vd2", "scripts/wan_resume_control_verdict2.py"); VD2 = _ilu.module_from_spec(_spv); _spv.loader.exec_module(VD2)
                rc_ = VD2.main(["--job", JF, "--ab_job", JA, "--root", R_, "--freeze", fzv, "--gates", f"{td}/gates.jsonl"])
            return rc_, json.load(open(f"{Dv}/verdict.json"))
        okU9 = {"ok": True, "ran": True, "restore_check_sha256": v2sha}
        rc_, vj = _vrun({"ok": False, "ran": False, "status": "COULD_NOT_RUN", "restore_check_sha256": v2sha, "stage": "build model", "error": "OSError"}, okU9)
        check("3757463 repro (verdict v2): the restore check could NOT run -> INVALID (tooling), nothing appended",
              vj["verdict"] == "INVALID" and vj["tooling"] and not os.path.exists(f"{td}/gates.jsonl"), (vj["verdict"], vj["why"]))
        rc_, vj = _vrun({"ok": False, "ran": True, "status": "MISMATCH", "restore_check_sha256": v2sha, "ckpt_sha256": a18}, okU9)
        check("verdict v2: the restore RAN and found a mismatch -> FAIL_RESTORE, nothing appended", vj["verdict"] == "FAIL_RESTORE" and not os.path.exists(f"{td}/gates.jsonl"), vj["verdict"])
        rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": "0" * 64}, okU9)
        check("verdict v2: a restore PASS for another file than A1's ckpt_8.pt -> INVALID (tooling)", vj["verdict"] == "INVALID", vj["verdict"])
        rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": a18}, {"ok": False, "ran": False, "status": "COULD_NOT_RUN", "restore_check_sha256": v2sha})
        check("verdict v2: the update-9 check could not run (forks present) -> INVALID (tooling)", vj["verdict"] == "INVALID", vj["verdict"])
        rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": a18}, okU9)
        gl = [json.loads(l) for l in open(f"{td}/gates.jsonl") if l.strip()] if os.path.exists(f"{td}/gates.jsonl") else []
        check("verdict v2 (reuse: A1 / A2 from another job): restore + update 9 + four forks equal -> PASS appended by the FROZEN checker itself (plain, once)",
              rc_ == 0 and vj["verdict"] == "PASS" and vj["ab_job"] == JA and len(gl) == 1 and gl[0]["kind"] == "resume_test" and gl[0]["status"] == "PASS"
              and "adjudicated" not in gl[0], (vj["verdict"], vj["why"], gl))
        if os.path.exists(f"{td}/gates.jsonl"):
            os.remove(f"{td}/gates.jsonl")
        os.rename(f"{td}/wan_ctest_ctlF4_{JF}/ckpt_16.pt", f"{td}/F4.bak")   # fork 4 crashed / timed out after a PASSING restore: no update-16 file
        # (its F4/ckpt.pt, the step-8 copy placed before the fork started, is still there: guard non-blocking item)
        rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": a18}, okU9)
        check("Neon 18:41 F1 repro (verdict v2): restore PASS but fork 4 crashed (no ckpt_16.pt; its pre-copied ckpt.pt present) -> INVALID (tooling), never FAIL_RESTORE, nothing appended",
              vj["verdict"] == "INVALID" and vj["tooling"] and not os.path.exists(f"{td}/gates.jsonl"), (vj["verdict"], vj["why"]))
        os.remove(f"{Dv}/update9.json")
        json.dump({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": a18}, open(f"{Dv}/restore.json", "w"))
        with _cl.redirect_stdout(_io.StringIO()):
            _spv = _ilu.spec_from_file_location("vd2b", "scripts/wan_resume_control_verdict2.py"); VD2b = _ilu.module_from_spec(_spv); _spv.loader.exec_module(VD2b)
            VD2b.main(["--job", JF, "--ab_job", JA, "--root", R_, "--freeze", fzv, "--gates", f"{td}/gates.jsonl"])
        vj = json.load(open(f"{Dv}/verdict.json"))
        check("Neon 18:41 F1 repro (verdict v2): restore PASS, fork crashed, no update9.json -> INVALID (tooling)", vj["verdict"] == "INVALID", (vj["verdict"], vj["why"]))
        os.rename(f"{td}/F4.bak", f"{td}/wan_ctest_ctlF4_{JF}/ckpt_16.pt")
        # guard F3: the frozen update9_report lists a MISSING update-9 record as a failure (no "ran" field) -> INVALID, never FAIL_RESTORE
        for _w in (["missing update-9 records: ['F3']"], ["reference update-9 record missing"]):
            rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": a18},
                            {"ok": False, "why": _w, "restore_check_sha256": v2sha})
            check(f"guard F3 repro (verdict v2): update-9 record {_w[0][:30]!r} (frozen report, no ran field) -> INVALID (tooling), not FAIL_RESTORE",
                  vj["verdict"] == "INVALID" and vj["tooling"] and not os.path.exists(f"{td}/gates.jsonl"), (vj["verdict"], vj["why"]))
        rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha, "ckpt_sha256": a18},
                        {"ok": False, "ran": True, "status": "MISMATCH", "why": ["forks disagree on the update-9 batch hash: ['a', 'b']"], "restore_check_sha256": v2sha})
        check("guard F3 (verdict v2): a real update-9 disagreement (all records present) still reads FAIL_RESTORE", vj["verdict"] == "FAIL_RESTORE", vj["verdict"])
        # guard F3 (restore check v2 update9): a fork without an update-9 record -> ran false, exit 3
        for i in range(1, 5):
            open(f"{td}/wan_ctest_ctlF{i}_{JF}/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "b9", "lr": 1e-4 * 9 / 500}) + "\n" if i != 3 else "")
        os.makedirs(f"{td}/refB", exist_ok=True); open(f"{td}/refB/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "b9", "lr": 1e-4 * 9 / 500}) + "\n")
        _u9cmd = [sys.executable, "scripts/wan_restore_check2.py", "update9", "--ckpt", f"{td}/c8.pt", "--forks"] + [f"F{i}={td}/wan_ctest_ctlF{i}_{JF}" for i in range(1, 5)] \
                 + ["--ref_log", f"{td}/refB/log.jsonl", "--out", f"{td}/u9.json"]
        _r = _sp.run(_u9cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        _j = json.load(open(f"{td}/u9.json")) if os.path.exists(f"{td}/u9.json") else {}
        check("guard F3 repro (restore check v2 update9): fork F3 logged no update 9 -> ran false / COULD_NOT_RUN, exit 3 (was MISMATCH exit 5)",
              _r.returncode == 3 and _j.get("ran") is False and _j.get("status") == "COULD_NOT_RUN", (_r.returncode, _j.get("status"), _j.get("why")))
        open(f"{td}/wan_ctest_ctlF3_{JF}/log.jsonl", "w").write(json.dumps({"update": 9, "batch_sha": "OTHER", "lr": 1e-4 * 9 / 500}) + "\n")
        _r = _sp.run(_u9cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        _j = json.load(open(f"{td}/u9.json"))
        check("guard F3 (restore check v2 update9): all records present, F3's batch hash differs -> MISMATCH exit 5", _r.returncode == 5 and _j.get("status") == "MISMATCH",
              (_r.returncode, _j.get("status")))
        os.rename(f"{td}/wan_ctest_ctlA1_{JA}/ckpt_8.pt", f"{td}/A18.bak")    # A1's step-8 file gone: a None sha must never 'match'
        rc_, vj = _vrun({"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": v2sha}, okU9)
        check("Neon 18:41 F1 repro (verdict v2): A1's ckpt_8.pt missing and a restore record without ckpt_sha256 (None == None) -> INVALID",
              vj["verdict"] == "INVALID" and not os.path.exists(f"{td}/gates.jsonl"), (vj["verdict"], vj["why"]))
        os.rename(f"{td}/A18.bak", f"{td}/wan_ctest_ctlA1_{JA}/ckpt_8.pt")
        # Neon 18:41 F2: a SystemExit raised while the model is built (WC.build / check_parity / load_trainable sys.exit) -> record, ran false, exit 3
        _drv = ("import sys, runpy; import mrv.wan_cond as W\n"
                "def _boom(*a, **k): raise SystemExit(7)\n"
                "W.build = _boom\n"
                f"sys.argv = ['scripts/wan_restore_check2.py', 'restore', '--ckpt', {td + '/c8.pt'!r}, '--out', {td + '/rx.json'!r}]\n"
                "runpy.run_path('scripts/wan_restore_check2.py', run_name='__main__')\n")
        _r = _sp.run([sys.executable, "-c", _drv], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd(), "HF_HUB_OFFLINE": "1"})
        _j = json.load(open(f"{td}/rx.json")) if os.path.exists(f"{td}/rx.json") else {}
        check("Neon 18:41 F2 repro (restore check v2): SystemExit(7) from the model build -> restore.json written with ran false / COULD_NOT_RUN and exit 3 (not 7, not 1)",
              _r.returncode == 3 and _j.get("ran") is False and _j.get("status") == "COULD_NOT_RUN" and "SystemExit" in str(_j.get("error")),
              (_r.returncode, _j.get("status"), _j.get("error"), _r.stderr[-300:]))
if _torch is not None:
    with _tf.TemporaryDirectory() as td:
        J6 = "6666"
        k8, k16 = _mk(8), _mk(16)
        for k in ("A1", "A2"):
            d = f"{td}/wan_ctest_ctl{k}_{J6}"; os.makedirs(d)
            _torch.save(k8, f"{d}/ckpt_8.pt"); _torch.save(k16, f"{d}/ckpt_16.pt"); _torch.save(k16, f"{d}/ckpt.pt")
            open(f"{d}/log.jsonl", "w").write(json.dumps({"update": 1, "batch_sha": "a"}) + "\n" + json.dumps({"update": 16, "batch_sha": "b"}) + "\n")
        os.makedirs(f"{td}/wan_resume_control_{J6}")
        open(f"{td}/wan_resume_control_{J6}/step8.sha256", "w").write("".join(f"{WS.sha256_file(f'{td}/wan_ctest_ctl{k}_{J6}/ckpt_8.pt')}  {td}/wan_ctest_ctl{k}_{J6}/ckpt_8.pt\n" for k in ("A1", "A2")))
        _rr = lambda: _sp.run([sys.executable, "scripts/wan_resume_reuse_check.py", "--job", J6, "--root", td, "--out", f"{td}/reuse.json"], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": os.getcwd()})
        _r = _rr()
        check("3757463 reuse: intact A1 / A2 (step-8 hashes, step-16 files under the same key, update-16 logs) -> verified, hashes recorded",
              _r.returncode == 0 and len(json.load(open(f"{td}/reuse.json"))["files"]) == 6, _r.stdout[-300:])
        kx = _cp.deepcopy(k16); kx["init_sha"] = "other"; _torch.save(kx, f"{td}/wan_ctest_ctlA2_{J6}/ckpt_16.pt")
        check("3757463 reuse repro: an A2 step-16 file from another run (init sha differs) -> refused", _rr().returncode == 2)
# ---- Fable 18:30 signed dry-run rule: REHEARSAL mode + record check (slurm/wan_det_resume.sh, scripts/wan_det_dryrun.py)
_dsh = open("slurm/wan_det_resume.sh").read()
_specd = _ilu.spec_from_file_location("wan_det_dryrun", "scripts/wan_det_dryrun.py"); DRY = _ilu.module_from_spec(_specd); _specd.loader.exec_module(DRY)
check("dry-run rule: REHEARSAL=1 runs tests + scripts/wan_det_dryrun.py --make and exits BEFORE the pin check, the heartbeat, memcheck and any trainer leg",
      'if [ "$REHEARSAL" = 1 ]' in _dsh and _dsh.index('if [ "$REHEARSAL" = 1 ]') < _dsh.index("for f in slurm/wan_det_resume.sh scripts/wan_det_launch.py") < _dsh.index("mrv.wan_plan beat")
      and "wan_det_dryrun.py --make" in _dsh[_dsh.index('if [ "$REHEARSAL" = 1 ]'):_dsh.index("for f in slurm/wan_det_resume.sh scripts/wan_det_launch.py")]
      and "exit $RC" in _dsh[_dsh.index('if [ "$REHEARSAL" = 1 ]'):_dsh.index("for f in slurm/wan_det_resume.sh scripts/wan_det_launch.py")])
check("dry-run rule: the real run checks the record (wan_det_dryrun.py --check, exit 2) after the pin check and BEFORE the billed heartbeat / any leg",
      _dsh.index("for f in slurm/wan_det_resume.sh scripts/wan_det_launch.py") < _dsh.index("$PY scripts/wan_det_dryrun.py --check") < _dsh.index("mrv.wan_plan beat") < _dsh.index("leg smoke 1")
      and "scripts/wan_det_dryrun.py \\\n         scripts/wan_det_smoke_model.py scripts/wan_fork_copy.py mrv/wan_scratch.py scripts/wan_tests.py scripts/wan_s1_guards.py; do" in _dsh)
check("dry-run rule (iv): S/ckpt_8.pt is checked at the moment of use (before its sha; before each restart copy inside scripts/wan_fork_copy.py)",
      _dsh.count("[ -s $S/ckpt_8.pt ]") == 1 and _dsh.index("[ -s $S/ckpt_8.pt ]") < _dsh.index("S8=$(sha256sum")
      and "missing or empty at the moment of use" in open("scripts/wan_fork_copy.py").read())
check("dry-run rule: the record pins the script and every helper it calls",
      set(DRY.HELPERS) >= {"slurm/wan_det_resume.sh", "scripts/wan_det_launch.py", "scripts/wan_det_compare.py", "scripts/wan_restore_check2.py", "scripts/wan_det_dryrun.py"})
with _tf.TemporaryDirectory() as td:
    ok_, why_ = DRY.check(td)
    check("dry-run rule repro: no record for the current script sha -> refused", not ok_ and "no dry-run record" in why_, why_)
    cur_ = DRY.helper_shas()
    rp_ = DRY.record_path(td)
    json.dump({"ok": True, "helpers": {**cur_, "scripts/wan_restore_check2.py": "0" * 64}, "steps": []}, open(rp_, "w"))
    ok_, why_ = DRY.check(td)
    check("dry-run rule repro: a record made for another helper hash (restore check edited since) -> refused, the helper named",
          not ok_ and "wan_restore_check2.py" in why_, why_)
    json.dump({"ok": False, "helpers": cur_, "steps": [{"name": "restore PASS on the reference step-8 file", "ok": False}]}, open(rp_, "w"))
    ok_, why_ = DRY.check(td)
    check("dry-run rule repro: a record whose steps did not pass -> refused, the failed step named", not ok_ and "restore PASS" in why_, why_)
    json.dump({"ok": True, "helpers": cur_, "steps": []}, open(rp_, "w"))
    check("dry-run rule: a passing record for exactly the current hashes -> accepted", DRY.check(td)[0])
    _r = _sp.run([sys.executable, "scripts/wan_det_dryrun.py", "--check", "--out_dir", f"{td}/none"], capture_output=True, text=True)
    check("dry-run rule: --check without a record exits 2 with REFUSED", _r.returncode == 2 and "REFUSED" in _r.stdout, _r.stdout[-200:])
# ---- /disk/scratch staging (council/shm-r1-fable.md C1-C7, signed by Fable) + guard F4a / F4b (council/det-fix-verify-guard.md)
from mrv import wan_scratch as SC
import argparse, collections as _co
with _tf.TemporaryDirectory() as td:
    root = os.path.realpath(td) + "/scratch_u"; os.makedirs(f"{root}/reds-v1/seq"); open(f"{root}/reds-v1/seq/f.png", "w").write("x")
    for d in ("mrv_stage_111", "mrv_stage_222", "mrv_stage_s1", "mrv_probe_5", "mrv_other_1"):
        os.makedirs(f"{root}/{d}"); open(f"{root}/{d}/f", "w").write("x")
    os.symlink(f"{root}/reds-v1", f"{root}/mrv_stage_333")
    check("C1: the job's stage folder is <scratch root>/mrv_stage_<job id>", SC.stage_path(4242, root) == f"{root}/mrv_stage_4242")
    for nm_, bad in (("the parent", root), ("the parent with a slash", root + "/"), ("the sibling dataset reds-v1", f"{root}/reds-v1"),
                     ("a wildcard", f"{root}/mrv_stage_*"), ("a character class", f"{root}/mrv_stage_[0-9]"), ("a relative climb", f"{root}/mrv_stage_111/../reds-v1"),
                     ("a nested path", f"{root}/mrv_stage_111/sub"), ("another name", f"{root}/mrv_other_1"), ("a prefix-only name", f"{root}/mrv_stage_"),
                     ("a symlink named like a stage (-> reds-v1)", f"{root}/mrv_stage_333"), ("a relative path", "mrv_stage_111"),
                     ("another root", "/tmp/mrv_stage_111"), ("an empty string", ""), ("a variable left unexpanded", f"{root}/mrv_stage_$J")):
        rc_, msg_ = SC.rm(bad, root)
        check(f"C2 repro: rm refuses {nm_} (exit 2, nothing touched)", rc_ == 2 and "REFUSED" in msg_, (rc_, msg_))
    check("C2: after every refusal reds-v1, the other folders and the symlink target are intact",
          os.path.exists(f"{root}/reds-v1/seq/f.png") and all(os.path.exists(f"{root}/{d}/f") for d in ("mrv_stage_111", "mrv_stage_222", "mrv_stage_s1", "mrv_probe_5", "mrv_other_1")))
    rc_, msg_ = SC.rm(f"{root}/mrv_stage_111", root)
    check("C2: rm of exactly <root>/mrv_stage_111 removes that folder only", rc_ == 0 and not os.path.exists(f"{root}/mrv_stage_111")
          and os.path.exists(f"{root}/reds-v1/seq/f.png") and os.path.exists(f"{root}/mrv_stage_222/f"), msg_)
    check("C2: rm of an absent exact folder is a no-op success", SC.rm(f"{root}/mrv_stage_999", root)[0] == 0)
    os.makedirs(f"{root}/mrv_stage_111"); os.makedirs(f"{root}/mrv_stage_444")
    out_ = SC.sweep(root, ids={"222", "444"})
    check("C2: sweep removes only mrv_stage_<id> whose job is NOT in squeue (111); keeps live jobs (222, 444), mrv_stage_s1, probes, reds-v1, "
          "other names, and refuses the symlink (333)", not os.path.exists(f"{root}/mrv_stage_111") and all(os.path.exists(f"{root}/{d}") for d in
          ("mrv_stage_222", "mrv_stage_444", "mrv_stage_s1", "mrv_probe_5", "mrv_other_1", "reds-v1/seq/f.png")) and os.path.islink(f"{root}/mrv_stage_333")
          and any("REFUSED" in m for _, m in out_), out_)
    os.makedirs(f"{root}/mrv_stage_555")
    check("C2: squeue did not answer -> nothing swept", SC.sweep(root, ids=None)[0][0] is None and os.path.exists(f"{root}/mrv_stage_555"))
    check("C2: the job's own folder is never swept (--keep)", not SC.sweep(root, ids=set(), keep=["555"]) or os.path.exists(f"{root}/mrv_stage_555"))
    _r = _sp.run([sys.executable, "-m", "mrv.wan_scratch", "rm", root], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd(), "MRV_SCRATCH_ROOT": root})
    check("C2 CLI repro: python -m mrv.wan_scratch rm <the parent> -> exit 2, parent intact", _r.returncode == 2 and os.path.exists(f"{root}/reds-v1/seq/f.png"), _r.stdout)
    # C3: free space
    _U = _co.namedtuple("_U", "total used free")
    ok_, rec_ = SC.free_check(root, 150, usage=lambda p: _U(2000e9, 1900e9, 100e9))
    check("C3 repro: 100 GB free < 150 GB -> refused", not ok_ and rec_["free_gb"] == 100.0, rec_)
    ok_, rec_ = SC.free_check(root, 150, usage=lambda p: _U(2000e9, 1800e9, 200e9))
    check("C3: 200 GB free -> ok", ok_, rec_)
    _tb = SC.tree_bytes; SC.tree_bytes = lambda p: 60e9
    try:
        ok_, rec_ = SC.free_check(root, 150, reuse=f"{root}/mrv_stage_s1", usage=lambda p: _U(2000e9, 1900e9, 100e9))
        check("C3: 100 GB free + 60 GB already in the job's own reusable folder -> ok", ok_ and rec_["reusable_gb"] == 60.0, rec_)
        ok_, rec_ = SC.free_check(root, 150, reuse=f"{root}/reds-v1", usage=lambda p: _U(2000e9, 1900e9, 100e9))
        check("C3 repro: another folder (reds-v1) never counts as reusable -> refused", not ok_ and rec_["reusable_gb"] == 0.0, rec_)
    finally:
        SC.tree_bytes = _tb
    _r = _sp.run([sys.executable, "-m", "mrv.wan_scratch", "free", "--min_gb", "1e12"], capture_output=True, text=True,
                 env={**os.environ, "PYTHONPATH": os.getcwd(), "MRV_SCRATCH_ROOT": root})
    check("C3 CLI repro: free below the minimum -> exit 2 with SCRATCH_FREE FAIL", _r.returncode == 2 and "SCRATCH_FREE FAIL" in _r.stdout, _r.stdout)
    # C5: the stage state each leg's trainer saw
    os.makedirs(f"{td}/legW"); os.makedirs(f"{td}/legC")
    open(f"{td}/legW/log.jsonl", "w").write(json.dumps({"startup": {"stage_cold": False}}) + "\n" + json.dumps({"update": 1}) + "\n")
    open(f"{td}/legC/log.jsonl", "w").write(json.dumps({"startup": {"stage_cold": False}}) + "\n" + json.dumps({"startup": {"stage_cold": True}}) + "\n")
    check("C5: leg_cold reads the LAST startup record (warm False, cold True, none None)",
          SC.leg_cold(f"{td}/legW") is False and SC.leg_cold(f"{td}/legC") is True and SC.leg_cold(f"{td}/nothing") is None)
    _rc = lambda d: _sp.run([sys.executable, "-m", "mrv.wan_scratch", "cold", d], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()}).returncode
    check("C5 CLI: cold exits 0 warm / 4 cold / 3 no startup record", (_rc(f"{td}/legW"), _rc(f"{td}/legC"), _rc(f"{td}/nothing")) == (0, 4, 3))
    os.makedirs(f"{root}/mrv_stage_777/wan"); json.dump({"job": "777", "manifest_sha": "m", "files": {"a": 1, "b": 2}}, open(f"{root}/mrv_stage_777/STAGED.json", "w"))
    r_ = SC.report(f"{root}/mrv_stage_777")
    check("C5: report shows the folder, its wan/ and the receipt", r_["exists"] and r_["wan"] and r_["receipt"] == {"job": "777", "manifest_sha": "m", "files": 2}, r_)
    # C7 pass lines
    _p1 = {"cold": True, "hash_equals_manifest": True, "files": 900, "total_files": 900, "mb_s": 70.0, "mem": {"peak": 120e9, "oom_kill": 0}, "mem_request": 170 * (1 << 30)}
    _p2 = {"cold": False, "files": 0, "total_files": 900, "reused_files": 900, "recopied_after_rehash": 0, "rehash_s": 200.0, "mem": {"peak": 125e9, "oom_kill": 0}}
    check("C7: the signed pass lines pass a good rehearsal", SC.rehearsal_verdict(_p1, _p2)[0])
    for nm_, a1, a2 in (("stage-in 50 MB/s", {"mb_s": 50.0}, {}), ("re-hash 6 min", {}, {"rehash_s": 360.0}), ("one file re-copied", {}, {"recopied_after_rehash": 1, "files": 1}),
                        ("process 2 cold", {}, {"cold": True}), ("an OOM kill", {}, {"mem": {"peak": 125e9, "oom_kill": 1}}),
                        ("peak above the request", {}, {"mem": {"peak": 190e9, "oom_kill": 0}}), ("OOM count unreadable", {"mem": {"peak": 1e9}}, {"mem": {"peak": 1e9}})):
        check(f"C7 repro: {nm_} -> FAIL", not SC.rehearsal_verdict({**_p1, **a1}, {**_p2, **a2})[0])
# shell sources: replay + control on scratch, production chain, probe, rehearsal
_dsh = open("slurm/wan_det_resume.sh").read(); _rcs = open("slurm/wan_resume_control.sh").read()
for nm_, sh_, kind in (("det replay", _dsh, "DET_RESUME"), ("resume control", _rcs, "RESUME_CONTROL")):
    check(f"C1/C2/C3 ({nm_}): stage from mrv.wan_scratch path, no /dev/shm stage, sweep + exists-refusal + >= 150 GB check after memcheck and BEFORE the "
          "billed heartbeat; cleanup removes the folder through the name-checked rm (no rm -rf of a variable)",
          "STAGE=$($PY -m mrv.wan_scratch path $J)" in sh_ and "STAGE=/dev/shm" not in sh_ and "rm -rf" not in sh_
          and sh_.index("mrv.wan_stage memcheck") < sh_.index("$PY -m mrv.wan_scratch sweep") < sh_.index("$PY -m mrv.wan_scratch free --min_gb 150")
          < sh_.index("mrv.wan_plan beat") and 'cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }' in sh_ and f"{kind} refused (unbilled)" in sh_)
check("C5 (det replay): folder + receipt printed after every leg and the restore; every leg after smoke must be warm, else INVALID exit 3",
      _dsh.count('$PY -m mrv.wan_scratch report "$STAGE"') >= 2 and 'if [ "$name" != smoke ]' in _dsh and "$PY -m mrv.wan_scratch cold $out" in _dsh
      and "DET_RESUME INVALID (stage vanished" in _dsh)
check("C5 (resume control): folder + receipt after every trainer process; after the job's first process every one must be warm",
      "staged $A1 A1" in _rcs and "staged $A2 A2" in _rcs and "staged $F F$i" in _rcs and "if [ $NPROC -gt 1 ]" in _rcs and "RESUME_CONTROL INVALID (stage vanished" in _rcs)
check("guard F4b: both scripts run the restart copy check through the ONE helper scripts/wan_fork_copy.py (6 -> exit 6, else INVALID exit 3)",
      "scripts/wan_fork_copy.py --src $S/ckpt_8.pt --want $S8" in _dsh and "scripts/wan_fork_copy.py --src $A1/ckpt_8.pt --want $S8" in _rcs
      and "sha256sum $F/ckpt.pt" not in _dsh and "sha256sum $F/ckpt.pt" not in _rcs and all("[ $CP -eq 6 ]" in x for x in (_dsh, _rcs)))
with _tf.TemporaryDirectory() as td:
    open(f"{td}/src.pt", "wb").write(b"step8" * 1000); want_ = WS.sha256_file(f"{td}/src.pt")
    _fc = lambda *a_: _sp.run([sys.executable, "scripts/wan_fork_copy.py", *a_], capture_output=True, text=True)
    r0 = _fc("--src", f"{td}/src.pt", "--want", want_, "--dst", f"{td}/D1/ckpt.pt", "--name", "D1")
    open(f"{td}/src2.pt", "wb").write(b"step8" * 1000 + b"x")
    r6 = _fc("--src", f"{td}/src2.pt", "--want", want_, "--dst", f"{td}/D2/ckpt.pt", "--name", "D2")
    r3 = _fc("--src", f"{td}/missing.pt", "--want", want_, "--dst", f"{td}/D3/ckpt.pt", "--name", "D3")
    check("guard F4b repro: the copy helper exits 0 on a true copy, 6 with the label on a differing source, 3 on a missing source",
          r0.returncode == 0 and WS.sha256_file(f"{td}/D1/ckpt.pt") == want_ and r6.returncode == 6 and "D2 copy differs from" in r6.stdout and r3.returncode == 3,
          (r0.returncode, r6.returncode, r3.returncode))
_drs = open("scripts/wan_det_dryrun.py").read()
check("guard F4b: the rehearsal drives the REAL helper (scripts/wan_fork_copy.py) into exit 6 and requires the printed label (no sha re-implementation)",
      '"scripts/wan_fork_copy.py", "--src", f"{D}/D1/ckpt.pt", "--want", want' in _drs and '(6,), fc)' in _drs and '"copy differs from" in steps[-1]["tail"]' in _drs
      and "!= want" not in _drs)
check("guard (non-blocking): the rehearsal's restore steps pass --wan <stage>/wan like the real run and require the staged folder to be used",
      _drs.count('"--wan", wan') == 3 and 'rj.get("wan_source") == "staged folder"' in _drs)
check("guard (non-blocking): the rehearsal record binds scripts/wan_tests.py, the copy helper and the scratch module",
      {"scripts/wan_tests.py", "scripts/wan_fork_copy.py", "mrv/wan_scratch.py"} <= set(DRY.HELPERS))
# guard F4a: a smoke exit 11 (op refused) must FAIL the record, name the op, and make the real run refuse
with _tf.TemporaryDirectory() as td:
    _old_run, _env0 = DRY.run, os.environ.get("MRV_SCRATCH_ROOT")
    os.environ["MRV_SCRATCH_ROOT"] = os.path.realpath(td) + "/root"; os.makedirs(os.environ["MRV_SCRATCH_ROOT"])
    def _fake_run(cmd, env_extra=None):
        if "scripts/wan_det_launch.py" in cmd:
            json.dump({"refused_op": "aten::index_add_ (cuda)", "attention_dispatch": {}}, open(cmd[cmd.index("--sidecar") + 1], "w"))
            return 11, "DET_OP_REFUSED aten::index_add_", 0.1
        return 0, "", 0.0
    try:
        DRY.run = _fake_run
        with _cl.redirect_stdout(_io.StringIO()) as _o:
            rc_ = DRY.make(f"{td}/dry", f"{td}/none.pt", f"{td}/none.sha", stage=os.environ["MRV_SCRATCH_ROOT"] + "/mrv_stage_1")
        rec_ = json.load(open(DRY.record_path(f"{td}/dry")))
        sm_ = next(x for x in rec_["steps"] if x["name"].startswith("strict smoke"))
        check("guard F4a repro: smoke exit 11 (op refused under strict mode) -> the step and the record FAIL, the op is named, make exits 1",
              rc_ == 1 and not sm_["ok"] and sm_["expect_rc"] == [0] and not rec_["ok"] and rec_["refused_op"] == "aten::index_add_ (cuda)"
              and "refused op aten::index_add_" in _o.getvalue(), (rc_, sm_.get("ok"), rec_.get("refused_op")))
        ok_, why_ = DRY.check(f"{td}/dry")
        check("guard F4a repro: the real run then refuses (record not ok, the failed smoke step named)", not ok_ and "strict smoke" in why_, why_)
    finally:
        DRY.run = _old_run
        if _env0 is None:
            os.environ.pop("MRV_SCRATCH_ROOT", None)
        else:
            os.environ["MRV_SCRATCH_ROOT"] = _env0
# production chain (slurm/wan_teacher.sh frozen): --stage_dir forwarded after the script's own; argparse keeps the last
_tsh = open("slurm/wan_teacher.sh").read(); _tsrc = open("scripts/train_wan_teacher.py").read()
check("production: the frozen wan_teacher.sh puts the sbatch script arguments AFTER its own --stage_dir in MODE=train, and the trainer's "
      "--stage_dir is a plain store option used only for STAGE",
      'T="$PY scripts/train_wan_teacher.py --ledger $LEDGER --manifest $MANIFEST --micro $MICRO --grad_ckpt $GRAD_CKPT --stage_dir $STAGE --keep_stage 1"' in _tsh
      and 'train)  run_fg $T --out runs/wan_s1' in _tsh and '--resume "$@" --production; rc=$? ;;' in _tsh
      and 'p.add_argument("--stage_dir", default="", help=' in _tsrc and _tsrc.count("a.stage_dir") == 1 and "stage_dir" not in WP.GATE_RECIPE_KEYS
      and '"stage_dir"' not in _tsrc[_tsrc.index("RECIPE = {k: getattr(a, k)"):_tsrc.index("CFG = {")])
_ap = argparse.ArgumentParser(); _ap.add_argument("--stage_dir", default=""); _ap.add_argument("--resume", action="store_true")
check("production: argparse keeps the LAST --stage_dir", _ap.parse_args(["--stage_dir", "/dev/shm/mrv_1", "--resume", "--stage_dir", "/disk/scratch/u/mrv_stage_s1"]).stage_dir
      == "/disk/scratch/u/mrv_stage_s1")
# Fable 00:30 PLAN (2): the submit now runs scripts/wan_s1_guards.py (caps file, --time vs sinfo's partition limit and the budget,
# resume PASS scope): a fake sinfo on PATH and this python as $PY (no cluster here)
_fbin = _tf.mkdtemp()
open(f"{_fbin}/sinfo", "w").write("#!/bin/bash\nprintf 'gpu* 2-00:00:00\\n'\n"); os.chmod(f"{_fbin}/sinfo", 0o755)
_subenv = {**os.environ, "MICRO": "1", "GRAD_CKPT": "0", "MEM": "170G", "SCRATCH_USER": "u", "PY": sys.executable, "PATH": _fbin + os.pathsep + os.environ["PATH"]}
_r = _sp.run(["bash", "slurm/wan_s1_submit.sh", "--dry"], capture_output=True, text=True, env=_subenv)
_lines = [l for l in _r.stderr.splitlines() if l.startswith("sbatch ")]
_tr = [l for l in _lines if "slurm/wan_teacher.sh" in l]
check("resume-r2 (3)(i)(ii) production chain (--dry, default): ONE train job (wan-s1) afterok its prep, --kill-on-invalid-dep=yes, --no-requeue, "
      "MODE=train, --mem 170G, `slurm/wan_teacher.sh --stage_dir /disk/scratch/u/mrv_stage_s1` (forwarded, last); an audit job -d after:<train>; "
      "ONE cleanup afterany train + audit; no wan-s1b",
      _r.returncode == 0 and len(_tr) == 1 and _tr[0].endswith("slurm/wan_teacher.sh --stage_dir /disk/scratch/u/mrv_stage_s1") and "--kill-on-invalid-dep=yes" in _tr[0]
      and "--no-requeue" in _tr[0] and "-d afterok:DRY_wan-s1-prep" in _tr[0] and "MODE=train" in _tr[0] and "--mem=170G" in _tr[0] and "-J wan-s1 " in _tr[0]
      and "wan-s1b" not in _r.stderr and "-d after:DRY_wan-s1 " in _lines[2] and "slurm/wan_stage_audit.sh" in _lines[2] and "TRAIN_JOB=DRY_wan-s1," in _lines[2]
      and "--gres" not in _lines[2] and "ACTION=clean,STAGE=/disk/scratch/u/mrv_stage_s1" in _lines[-1] and "-d afterany:DRY_wan-s1:DRY_wan-s1-audit " in _lines[-1]
      and len(_lines) == 4, (_r.returncode, _lines))
# Fable 19:30 (a5): the continuation needs Astra's SIGNED artefact (fixed name, exact last line, sha pinned), never "a file with the word"
_CSL = "COUNTERSIGNED (resume adjudication): yes"
def _cs_run(setup):
    with _tf.TemporaryDirectory() as td:
        os.makedirs(f"{td}/slurm"); os.makedirs(f"{td}/council"); _sh_.copy("slurm/wan_s1_submit.sh", f"{td}/slurm/wan_s1_submit.sh")
        os.makedirs(f"{td}/scripts"); _sh_.copy("scripts/wan_s1_guards.py", f"{td}/scripts/wan_s1_guards.py"); os.symlink(os.path.abspath("mrv"), f"{td}/mrv")
        os.makedirs(f"{td}/runs/wan_gates")   # a FULL resume PASS on record, so only the countersign decides here (the scope check: wan_tests_r2.py)
        open(f"{td}/runs/wan_gates/gates.jsonl", "w").write("\n" + json.dumps({"kind": "resume_test", "gate_key": "6a01139c7338c56b", "status": "PASS", "adjudicated": True}) + "\n")
        open(f"{td}/council/FREEZE-s1.md", "w").write("```\n```\n")
        setup(td)
        r = _sp.run(["bash", f"{td}/slurm/wan_s1_submit.sh", "--jobs", "2", "--dry"], capture_output=True, text=True, env=_subenv)
        return r, [l for l in r.stderr.splitlines() if l.startswith("sbatch ")]
def _pin(td, rel):
    open(f"{td}/council/FREEZE-s1.md", "w").write(f"```\n{WS.sha256_file(f'{td}/{rel}')}  {rel}\n```\n")
def _good(td, pin=True):
    open(f"{td}/council/astra-countersign-resume.md", "w").write("# Astra countersign, resume r2\nRead: council/resume-r2-fable.md, the adjudicator record.\n" + _CSL + "\n")
    if pin:
        _pin(td, "council/astra-countersign-resume.md")
_cases = (("no countersign file", lambda td: None),
          ("Fable's resume-r2 file (contains the word 'countersign') copied to the fixed name", lambda td: (open(f"{td}/council/astra-countersign-resume.md", "w").write(
              "astra_countersign pending ... re-presented to Astra, who may countersign or overrule\nPLAN: the continuation waits for Astra's countersign.\n"),
              _pin(td, "council/astra-countersign-resume.md"))),
          ("the signed line present but not last", lambda td: (open(f"{td}/council/astra-countersign-resume.md", "w").write(_CSL + "\nlater note\n"), _pin(td, "council/astra-countersign-resume.md"))),
          ("the signed line with trailing spaces", lambda td: (open(f"{td}/council/astra-countersign-resume.md", "w").write(_CSL + "  \n"), _pin(td, "council/astra-countersign-resume.md"))),
          ("'COUNTERSIGNED (resume adjudication): no'", lambda td: (open(f"{td}/council/astra-countersign-resume.md", "w").write("COUNTERSIGNED (resume adjudication): no\n"),
                                                                    _pin(td, "council/astra-countersign-resume.md"))),
          ("the right file, NOT pinned in FREEZE-s1.md", lambda td: _good(td, pin=False)),
          ("the right file edited after it was pinned", lambda td: (_good(td), open(f"{td}/council/astra-countersign-resume.md", "a").write("\n" + _CSL + "\n"))),
          ("a symlink to a pinned file", lambda td: (open(f"{td}/council/real.md", "w").write(_CSL + "\n"), _pin(td, "council/real.md"),
                                                     os.symlink(f"{td}/council/real.md", f"{td}/council/astra-countersign-resume.md"))))
for nm_, setup in _cases:
    _r, _l = _cs_run(setup)
    check(f"Fable 19:30 (a5) repro: --jobs 2 with {nm_} -> refused (exit 2), nothing submitted", _r.returncode == 2 and not _l and "S1_SUBMIT refused" in _r.stdout, (_r.returncode, _r.stdout[-200:]))
_r, _l = _cs_run(_good)
_t2 = [l for l in _l if "slurm/wan_teacher.sh" in l]
check("Fable 19:30 (a5): with council/astra-countersign-resume.md ending in the exact signed line AND pinned -> --jobs 2 adds wan-s1b (prep afterany wan-s1, "
      "--no-requeue, its own audit); cleanup after the last train + audit", _r.returncode == 0 and "countersign verified" in _r.stdout and len(_t2) == 2 and "-J wan-s1b " in _t2[1]
      and all("--no-requeue" in l for l in _t2) and "-d afterany:DRY_wan-s1 " in _l[3] and "-d afterany:DRY_wan-s1b:DRY_wan-s1b-audit " in _l[-1] and len(_l) == 7, (_r.stdout, _l))
_subsrc = open("slurm/wan_s1_submit.sh").read()
check("resume-r2 (4): the submit notes state the 85 % rule is read on the WHOLE-JOB peak (cached stage pages counted), --mem stays 170G",
      "85 % rule is read LITERALLY on the WHOLE-JOB peak" in _subsrc and "cached file pages" in _subsrc and "--mem stays 170G" in _subsrc)
_r = _sp.run(["bash", "slurm/wan_s1_submit.sh", "--dry"], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k not in ("MICRO", "GRAD_CKPT")})
check("production chain: refuses without MICRO / GRAD_CKPT", _r.returncode == 2)
_sj = open("slurm/wan_scratch_job.sh").read()
check("production prep / clean job: prep sweeps, removes the folder only if it has no receipt, requires 150 GB (own folder counted); clean removes exactly $STAGE "
      "through the name-checked rm", "$PY -m mrv.wan_scratch sweep" in _sj and '[ ! -f "$STAGE/STAGED.json" ]' in _sj
      and '$PY -m mrv.wan_scratch free --min_gb 150 --reuse "$STAGE"' in _sj and '$PY -m mrv.wan_scratch rm "$STAGE"; exit $?' in _sj and "rm -rf" not in _sj)
_pb = open("slurm/scratch_probe.sh").read(); _sr = open("slurm/stage_rehearsal.sh").read()
check("C6: scratch probe every 5 s on /disk/scratch/$USER/mrv_probe_<job> with a /dev/shm twin; logs RemoveIPC, loginctl show-user, sessions, the "
      "account's /dev/shm files; removes its scratch folder via the name-checked rm", "P=/disk/scratch/$USER/mrv_probe_$J" in _pb and "sleep 5" in _pb
      and "RemoveIPC" in _pb and "loginctl show-user $USER" in _pb and "list-sessions" in _pb and "find /dev/shm -maxdepth 1 -user $USER" in _pb
      and '$PY -m mrv.wan_scratch rm "$P"' in _pb)
check("C7: stage rehearsal: CPU only, off-ledger (no heartbeat), memcheck + sweep + free before staging, two processes of the frozen staging code, "
      "job sampler, verdict on the signed pass lines, exact cleanup, siblings compared", "--gres" not in _sr.split("sbatch", 1)[1].split("\n")[0]
      and "mrv.wan_plan beat" not in _sr and _sr.index("memcheck") < _sr.index("wan_scratch sweep") < _sr.index("free --min_gb 150") < _sr.index("for n in 1 2")
      and "mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --out $O/p$n.json" in _sr and "rehearsal_verdict" in _sr and "mrv.wan_stage sample" in _sr
      and "cmp -s $O/siblings_before.txt $O/siblings_after.txt" in _sr and "rm -rf" not in _sr)
with _tf.TemporaryDirectory() as td:  # C7 functional: process 1 cold, process 2 re-hashes and reuses every file (same job id)
    td = os.path.realpath(td); root = f"{td}/scr"; os.makedirs(root)
    for k in ("cache", "tokens"):
        os.makedirs(f"{td}/{k}")
    os.makedirs(f"{td}/wan/transformer")
    files, wanf = {}, {}
    for sc in ("scene-a", "scene-b", "scene-d"):
        for k in ("cache", "tokens"):
            for ext in ("pt", "json"):
                f = f"{td}/{k}/{sc}.{ext}"; open(f, "wb").write((sc + k + ext).encode() * 50)
                files[WS.norm(f)] = {"sha256": WS.sha256_file(f), "size": os.path.getsize(f), "mtime": os.stat(f).st_mtime}
    open(f"{td}/wan/transformer/config.json", "w").write("{}")
    wanf["transformer/config.json"] = {"sha256": WS.sha256_file(f"{td}/wan/transformer/config.json"), "size": 2}
    json.dump({"version": WS.MANIFEST_VERSION, "files": files, "roots": {"cache": f"{td}/cache", "tokens": f"{td}/tokens"}, "use_tokens": True,
               "split": {"train": ["scene-a", "scene-b"], "dev": ["scene-d"]}, "wan": {"dir": f"{td}/wan", "files": wanf}}, open(f"{td}/man.json", "w"))
    _env = {**os.environ, "PYTHONPATH": os.getcwd(), "MRV_SCRATCH_ROOT": root, "SLURM_JOB_ID": "4242"}
    _env.pop("SLURM_MEM_PER_NODE", None)
    _st = lambda n, *x: _sp.run([sys.executable, "-m", "mrv.wan_scratch", "stage", "--manifest", f"{td}/man.json", "--stage", f"{root}/mrv_stage_4242",
                                 "--out", f"{td}/p{n}.json", *x], capture_output=True, text=True, env=_env)
    r1 = _st(1); r2 = _st(2)
    p1 = json.load(open(f"{td}/p1.json")) if os.path.exists(f"{td}/p1.json") else {}; p2 = json.load(open(f"{td}/p2.json")) if os.path.exists(f"{td}/p2.json") else {}
    check("C7 functional: process 1 stages the production set (3 drives x 4 files + Wan) cold with every hash equal; process 2 re-hashes and reuses all "
          "(0 copied, 0 re-copied, cold false); df / memory recorded", r1.returncode == 0 and r2.returncode == 0 and p1.get("cold") is True and p1.get("files") == 13
          and p1.get("total_files") == 13 and p1.get("hash_equals_manifest") and p2.get("cold") is False and p2.get("files") == 0 and p2.get("reused_files") == 13
          and p2.get("recopied_after_rehash") == 0 and "df_after_free_gb" in p2 and "mem" in p2, (r1.stderr[-300:], p1.get("cold"), p2.get("reused_files")))
    r3 = _st(3, "--wan_only")
    p3 = json.load(open(f"{td}/p3.json")) if os.path.exists(f"{td}/p3.json") else {}
    check("dry-run staging: --wan_only stages just the Wan folder", r3.returncode == 0 and p3.get("total_files") == 1 and p3.get("drives") == 0, (r3.stderr[-300:], p3.get("total_files")))
    _r = _sp.run([sys.executable, "-m", "mrv.wan_scratch", "stage", "--manifest", f"{td}/man.json", "--stage", f"{td}/elsewhere", "--out", f"{td}/px.json"],
                 capture_output=True, text=True, env=_env)
    check("C1/C2: staging refuses a folder outside <root>/mrv_stage_<job>", _r.returncode != 0 and not os.path.exists(f"{td}/elsewhere"), _r.stderr[-200:])
# resume r2 tests (adjudicator, audit, fork forecast, stage verdict, restore off Lustre) kept in their own file while the replay ran
_r2 = _sp.run([sys.executable, "scripts/wan_tests_r2.py"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
check("resume r2 suite (scripts/wan_tests_r2.py) -> WAN_TESTS_R2 FAILS=0", _r2.returncode == 0 and "WAN_TESTS_R2 FAILS=0" in _r2.stdout,
      [l for l in _r2.stdout.splitlines() if l.startswith("FAIL")][:5] or _r2.stderr[-300:])
print(f"WAN_TESTS FAILS={FAILS}")
sys.exit(1 if FAILS else 0)
