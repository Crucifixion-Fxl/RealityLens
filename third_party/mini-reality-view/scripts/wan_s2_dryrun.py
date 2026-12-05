"""Off-ledger dry run of the S2 full-cycle timing (Fable 18:30 signed dry-run rule, council/review-20261128-1830-fable.md; Neon / Fable
21:30 fixes). The record is made ONLY on rehearsal hardware (rule: CPU, 2080 Ti, A6000 or a 1g slice): --gpu_check / make() read the
CUDA-visible device name (torch: "NVIDIA H200 MIG 1g.18gb"; nvidia-smi -L as fallback) and refuse an h200 3g / full H200 or anything
unknown (Neon 21:30: 3757836 on a 3g slice broke the off-ledger rule).
--make  (slurm/wan_s2_timing.sh REHEARSAL=1, no ledger): every non-trainer command of the real job with its real arguments, and the
        timing code itself on the REAL model at tiny settings:
          hardware : GPU name + class recorded; not 2080 Ti / A6000 / h200 1g -> the record is FAIL (never an ok record from 3g / full);
          scratch  : sweep, free >= 150 GB, the free refusal and an rm refusal reached on purpose, the Wan folder staged to this job's
                     scratch folder with the frozen staging code (what --wan $STAGE/wan points at), the exact cleanup;
          tests    : the CPU-test-record gate the real job runs (scripts/wan_test_record.py check: 0 or its refusal 2), and its refusal
                     reached on purpose (an empty record folder -> 2);
          timing   : scripts/wan_s2_step_timing.py on the real Wan + WanCond from the staged folder, ONE process, --configs, shared
                     exit, stop at exit, lead-in 2, clean commit, guidance 1.0, fresh critic updates; TINY: 2 planes, batch 2,
                     1 critic update, 2 substeps, --reps 2 --warm 0 (rep 1 runs after a critic step, so the NONZERO student-gradient
                     check is exercised: Neon M1b). Layouts: both on an A6000; shared only on a 1g slice / 2080 Ti, where "separate"
                     is listed by name as NOT_REHEARSED (rule (ii)), not a failure. Must exit 0 with gradients isolated, nonzero
                     student gradients checked, no OOM in a rehearsed layout, built from the staged folder;
          memory   : Fable 22:30 (a)4 pre-ruled fallback: if the tiny case (2 planes + lead-in 2) runs out of memory or reserves more
                     than SHRINK_GB (15 GB) on this 16 GB slice, it is SHRUNK to 1 scored plane + lead-in 1 and "2 planes / lead-in 2
                     at tiny size" is listed NOT_REHEARSED (the first attempt is kept in the record); if the shrunk case also fails, the
                     record FAILS (the next step is ONE <= 15-min 3g rehearsal CHARGED to the S2 ledger: the lead's call, never unbilled);
          recovery : the same code with --fault_inject: an injected OOM in the first configuration's layout is recorded and the next
                     configurations run with the stock attention restored; an injected error exits 4 (stop labels reached on purpose);
                     in the same process the batched gradient-free rollouts (a ':nb' configuration) run clean, and the in-job clock
                     check (--budget) skips a layout priced past the deadline as SKIPPED_FOR_TIME (a result, not a failure);
          forecast : scripts/wan_s2_forecast.py --selftest (the arithmetic and reading rule on synthetic records with matching batch
                     sizes, exit 0) AND the forecast on the tiny record itself (batch 2 is forecast against its tick floor: must give
                     a layout status, never a batch-mismatch error), and the no-record label (exit 3);
          wall     : scripts/wan_s2_wall_forecast.py --selftest (exit 0) and the real job's wall-forecast command on this record
                     (must compute a number; GO / REFUSE is the real job's decision);
        Writes runs/dryrun/<sha256 of slurm/wan_s2_timing.sh>.json with the sha256 of the script and every helper (HELPERS), the GPU,
        the embedded tiny timing and stage records (the wall forecast reads them) and the NOT_REHEARSED list.
--check (the real job, before its heartbeat): the record for the CURRENT script sha exists, passed, was made on rehearsal hardware,
        and pins exactly the current helper hashes; else exit 2.
--gpu_check (REHEARSAL start): exit 0 on rehearsal hardware, 2 otherwise (printed).
"""
import argparse, hashlib, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = "slurm/wan_s2_timing.sh"
HELPERS = (SCRIPT, "scripts/wan_s2_step_timing.py", "scripts/wan_s2_forecast.py", "scripts/wan_s2_wall_forecast.py", "scripts/wan_s2_dryrun.py",
           "mrv/wan_causal.py", "mrv/wan_scratch.py", "scripts/wan_tests.py", "scripts/wan_tests_r2.py", "slurm/wan_cpu_tests.sh",
           "scripts/wan_test_record.py", "mrv/wan_hw.py", "mrv/wan_dmd.py", "mrv/wan_s2data.py")   # + the real S2 losses and data loader
from mrv.wan_hw import ALLOWED, gpu_class, detect_gpu   # noqa: E402  (shared with scripts/wan_resume_dryrun.py)
NOT_REHEARSED_ALWAYS = ("batch 8 / 16 full cycle", "lead-in 2 at full size", "5 planes / 5 critic updates / 4 substeps at full size")
# the real job's configuration list and settings (slurm/wan_s2_timing.sh defaults), used for the wall-forecast rehearsal
REAL_CONFIGS = "16:2:shared,16:2:shared:cf0,16:2:shared:nb,8:2:shared,16:0:shared,16:0:separate,8:2:separate"   # + guard 23:30 M5 ":cf0"
SHRINK_GB = 15.0   # Fable 22:30 (a)4: above this (or OOM) on the 16 GB slice the tiny case shrinks to 1 plane + lead-in 1
NOT_REHEARSED_ALWAYS = NOT_REHEARSED_ALWAYS + ("batched gradient-free rollouts at batch 16 (rehearsed at batch 2)",
                                               "the in-job clock check at real layout times (reached on purpose with a forced price)")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def helper_shas(root="."):
    return {f: sha(os.path.join(root, f)) for f in HELPERS}


def record_path(out_dir, root="."):
    return os.path.join(out_dir, f"{sha(os.path.join(root, SCRIPT))}.json")


def rehearsal_layouts(cls):
    """layouts the tiny timing runs on this hardware; the rest are NOT_REHEARSED by name (rule (ii))"""
    if cls == "a6000":
        return "both", []
    return "shared", ["separate layout (full deep copies of the model do not fit this GPU; rule (ii): listed, not failed)"]


def check(out_dir="runs/dryrun", root="."):
    p = record_path(out_dir, root)
    if not os.path.exists(p):
        return False, f"no dry-run record {p} (run REHEARSAL=1 off-ledger first)"
    r = json.load(open(p))
    cur = helper_shas(root)
    if r.get("helpers") != cur:
        diff = sorted(k for k in set(cur) | set(r.get("helpers") or {}) if (r.get("helpers") or {}).get(k) != cur.get(k))
        return False, f"dry-run record {p} was made for other helper hashes: {diff}"
    if not r.get("ok"):
        return False, f"dry-run record {p} did not pass: {[s['name'] for s in r.get('steps', []) if not s.get('ok')]}"
    if r.get("gpu_class") not in ALLOWED:
        return False, f"dry-run record {p} was made on {r.get('gpu')!r} ({r.get('gpu_class')}), not rehearsal hardware {ALLOWED}"
    return True, "ok"


def run(cmd):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    return r.returncode, (r.stdout + r.stderr)[-1500:], round(time.time() - t0, 1)


def tiny_cmd(py, ckpt, wan, configs, out, extra=(), planes=2):
    return [py, "scripts/wan_s2_step_timing.py", "--ckpt", ckpt, "--wan", wan, "--planes", str(planes), "--micro", "1", "--substeps", "1000,400", "--t_commit", "0",
            "--stop_at_exit", "1", "--shared_exit", "1", "--critic_steps", "1", "--critic_fresh", "1", "--real_passes", "1", "--configs", configs,
            "--reps", "2", "--warm", "0", "--warm_windows", "1", "--nograd_chunk", "2", "--ledger", "", "--out", out, *extra]


def needs_shrink(tj):
    """Fable 22:30 (a)4: the tiny case OOMed or reserved more than SHRINK_GB -> (True, why)"""
    for c in tj.get("configs") or []:
        for m, v in (c.get("modes") or {}).items():
            if "oom" in v:
                return True, f"{c.get('name')}/{m} out of memory"
            r = v.get("overall_reserved_gb")
            if isinstance(r, (int, float)) and r > SHRINK_GB:
                return True, f"{c.get('name')}/{m} reserved {r} GB > {SHRINK_GB}"
    return False, ""


def tiny_ok(tj, roles, wan):
    """the clean tiny timing: every rehearsed layout ran (no OOM / error), gradients isolated, nonzero student gradients checked"""
    modes = {}
    for c in tj.get("configs") or []:
        modes.update(c.get("modes") or {})
    want = {"shared", "separate"} if roles == "both" else {roles}
    ok = (set(modes) == want and all("oom" not in v and "error" not in v and v.get("gradient_isolation_ok") and v.get("student_grads_nonzero_checked")
                                     and v.get("processors_restored") for v in modes.values()) and tj.get("wan") == wan and tj.get("complete") is True)
    return ok, {m: {"oom": "oom" in v, "error": v.get("error"), "iso": v.get("gradient_isolation_ok"), "nonzero_checked": v.get("student_grads_nonzero_checked"),
                    "peak_gb": v.get("overall_peak_gb"), "reserved_gb": v.get("overall_reserved_gb")} for m, v in modes.items()}


def fault_ok(fj, oom="b2_lead1_shared", err="b2_lead0_shared", clean="b2_lead2_shared", nb=None, skip=None, cf0=None):
    """recovery rehearsal: configs <oom> (injected OOM), <err> (injected error), <clean> -> the first recorded as OOM, the second as an
    error, the third ran with gradients isolated and the stock attention restored after every layout. nb (optional): a ':nb' config
    that must run clean (batched gradient-free rollouts); skip (optional): a separate-layout config the clock check must record as
    SKIPPED_FOR_TIME (not a failure); cf0 (optional, guard 23:30 M5): a ':cf0' config that must run clean with critic_fresh False"""
    c = {x["name"]: x["modes"] for x in fj.get("configs") or []}
    a_, b_, d_ = (c.get(n_, {}).get("shared", {}) for n_ in (oom, err, clean))
    ok = ("oom" in a_ and "error" in b_ and "oom" not in d_ and "error" not in d_ and bool(d_.get("gradient_isolation_ok"))
          and all(v.get("processors_restored") for v in (a_, b_, d_)) and fj.get("failed_layouts") == [f"{err}/shared"])
    if nb:
        n_ = c.get(nb, {}).get("shared_nb", {})
        ok = ok and "oom" not in n_ and "error" not in n_ and bool(n_.get("gradient_isolation_ok")) and bool(n_.get("processors_restored"))
    if cf0:
        f_ = c.get(cf0, {}).get("shared_cf0", {})
        ok = ok and "oom" not in f_ and "error" not in f_ and bool(f_.get("gradient_isolation_ok")) and bool(f_.get("processors_restored")) \
            and f_.get("critic_fresh") is False
    if skip:
        ok = ok and c.get(skip, {}).get("separate", {}).get("status") == "SKIPPED_FOR_TIME" and fj.get("skipped_for_time") == [f"{skip}/separate"]
    return ok


def make(out_dir, stage, manifest, ckpt, py=sys.executable):
    from mrv import wan_scratch as SC
    D = os.path.join(out_dir, f"s2work_{os.environ.get('SLURM_JOB_ID') or os.getpid()}")
    os.makedirs(D, exist_ok=True)
    root = SC.default_root()
    stage = stage or SC.stage_path(os.environ.get("SLURM_JOB_ID") or os.getpid())
    wan = os.path.join(stage, "wan")
    steps = []

    def step(name, cmd, expect, **extra):
        rc, out, wall = run(cmd)
        steps.append({"name": name, "cmd": cmd, "expect_rc": list(expect), "rc": rc, "ok": rc in expect, "wall_s": wall, "tail": out, **extra})
        print(f"S2DRY {name}: rc {rc} expect {list(expect)} -> {'ok' if rc in expect else 'FAIL'}", flush=True)
        return rc
    gname, gmem, gsrc = detect_gpu(py)
    gcls = gpu_class(gname, gmem)
    steps.append({"name": "rehearsal hardware (2080 Ti, A6000 or an h200 1g slice; never a 3g / full H200)", "ok": gcls in ALLOWED,
                  "gpu": gname, "gpu_mem_gb": gmem, "gpu_class": gcls, "source": gsrc})
    print(f"S2DRY hardware: {gname!r} ({gcls}, {gmem} GB, from {gsrc}) -> {'ok' if gcls in ALLOWED else 'FAIL (not rehearsal hardware)'}", flush=True)
    roles, not_reh = rehearsal_layouts(gcls)
    step("scratch sweep", [py, "-m", "mrv.wan_scratch", "sweep"], (0,))
    step("scratch free >= 150 GB", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "150"], (0,))
    step("scratch free refusal reached (1e9 GB) -> 2", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "1e9"], (2,))
    step("scratch rm refuses the parent -> 2", [py, "-m", "mrv.wan_scratch", "rm", root], (2,))
    step("CPU test-record gate as the real job runs it (0 = record ok, 2 = its refusal)", [py, "scripts/wan_test_record.py", "check"], (0, 2))
    os.makedirs(f"{D}/no_tests", exist_ok=True)
    step("CPU test-record refusal reached (empty record folder) -> 2", [py, "scripts/wan_test_record.py", "check", "--dir", f"{D}/no_tests"], (2,))
    step("Wan folder staged to the scratch stage", [py, "-m", "mrv.wan_scratch", "stage", "--manifest", manifest, "--stage", stage, "--wan_only",
                                                   "--out", f"{D}/stage_wan.json"], (0,))
    stage_rec = json.load(open(f"{D}/stage_wan.json")) if os.path.exists(f"{D}/stage_wan.json") else None
    steps.append({"name": "staged Wan folder loadable", "ok": all(os.path.isfile(os.path.join(stage, "wan", s_, "config.json")) for s_ in ("transformer", "vae"))})
    steps.append({"name": "overfit checkpoint present", "ok": os.path.isfile(ckpt) and os.path.getsize(ckpt) > 0, "ckpt": ckpt})
    step(f"timing on the real model, tiny settings, one process (layouts: {roles}; shared exit, stop at exit, lead-in 2, clean commit, guidance 1.0, "
         "one warm-up window, reps 2 so the nonzero student-gradient check runs after a critic step)", tiny_cmd(py, ckpt, wan, f"2:2:{roles}", f"{D}/tiny.json"), (0,))
    tj = json.load(open(f"{D}/tiny.json")) if os.path.exists(f"{D}/tiny.json") else {}
    shrunk, why_shrink = needs_shrink(tj) if steps[-1]["rc"] == 0 else (False, "")
    planes, clean_li = 2, 2
    if shrunk:   # Fable 22:30 (a)4: shrink the tiny case first (never move to a 3g slice unbilled)
        steps[-1].update(ok=True, superseded=f"shrunk: {why_shrink}", first_attempt=tiny_ok(tj, roles, wan)[1])
        print(f"S2DRY tiny case shrunk to 1 scored plane + lead-in 1 ({why_shrink}; Fable 22:30 (a)4)", flush=True)
        os.replace(f"{D}/tiny.json", f"{D}/tiny_2planes.json")
        planes, clean_li = 1, 1
        not_reh = not_reh + [f"2 scored planes + lead-in 2 at tiny size ({why_shrink} on this slice; shrunk to 1 plane + lead-in 1, Fable 22:30 (a)4)"]
        step("timing on the real model, SHRUNK tiny case (1 scored plane, lead-in 1), one process", tiny_cmd(py, ckpt, wan, f"2:1:{roles}", f"{D}/tiny.json",
                                                                                                           planes=1), (0,))
        tj = json.load(open(f"{D}/tiny.json")) if os.path.exists(f"{D}/tiny.json") else {}
    ok_t, modes = tiny_ok(tj, roles, wan)
    steps.append({"name": "rehearsed layouts ran (no OOM / error), gradients isolated, nonzero student gradients checked, attention restored, built from "
                          "the staged folder", "ok": ok_t, "modes": modes, "layouts": roles})
    oom_li = 2 if shrunk else 1
    fcfg = f"2:{oom_li}:shared,2:0:shared,2:{clean_li}:shared,2:0:shared:nb,2:0:shared:cf0,2:0:separate"
    json.dump({"per_layout": [{"config": f"2:{oom_li}:shared", "layout": "shared", "layout_s": 1.0}, {"config": "2:0:shared", "layout": "shared", "layout_s": 1.0},
                              {"config": f"2:{clean_li}:shared", "layout": "shared", "layout_s": 1.0}, {"config": "2:0:shared:nb", "layout": "shared", "layout_s": 1.0},
                              {"config": "2:0:shared:cf0", "layout": "shared", "layout_s": 1.0}, {"config": "2:0:separate", "layout": "separate", "layout_s": 1e9}]}, open(f"{D}/budget.json", "w"))
    step("recovery: injected OOM recorded, injected error -> exit 4, the next configuration runs with the stock attention restored; batched no-grad "
         "rollouts (':nb') and the critic_fresh-0 row (':cf0') run clean; the clock check skips a layout priced past the deadline (SKIPPED_FOR_TIME)",
         tiny_cmd(py, ckpt, wan, fcfg, f"{D}/fault.json", ("--fault_inject", f"oom:b2_lead{oom_li}_shared/shared;error:b2_lead0_shared/shared",
                                                            "--budget", f"{D}/budget.json", "--deadline_min", "100000"), planes=planes), (4,))
    fj = json.load(open(f"{D}/fault.json")) if os.path.exists(f"{D}/fault.json") else {}
    steps.append({"name": "recovery record: OOM / error / clean as injected, processors restored after each; ':nb' and ':cf0' clean; separate SKIPPED_FOR_TIME",
                  "ok": fault_ok(fj, f"b2_lead{oom_li}_shared", "b2_lead0_shared", f"b2_lead{clean_li}_shared", "b2_lead0_shared_nb", "b2_lead0_separate",
                                 cf0="b2_lead0_shared_cf0")})
    step("forecast self-test (synthetic records, matching batch sizes, reading rule) -> 0", [py, "scripts/wan_s2_forecast.py", "--selftest"], (0,))
    # the forecast prices lead-in 0 / 2 only; a shrunk tiny case runs lead-in 1, so the forecast arithmetic is exercised on the first
    # (2-plane, lead-in 2) attempt, which completed before the shrink (rehearsal 3757978: exit 3 on the lead-in-1 record)
    f_rec = f"{D}/tiny_2planes.json" if shrunk and os.path.exists(f"{D}/tiny_2planes.json") else f"{D}/tiny.json"
    step("forecast on the tiny record (batch 2 vs its tick floor) -> 0 / 1 / 2", [py, "scripts/wan_s2_forecast.py", "--timing", f_rec,
                                                                                 "--out", f"{D}/forecast.json"], (0, 1, 2))
    fc = json.load(open(f"{D}/forecast.json")) if os.path.exists(f"{D}/forecast.json") else {}
    b2 = (fc.get("batches") or {}).get("2") or {}
    steps.append({"name": "the forecast arithmetic ran on the tiny record (a layout status, no batch-mismatch error)",
                  "ok": "error" not in b2 and bool(b2.get("layouts")) and all(v.get("status") in ("PASS", "MISS", "UNRESOLVED", "NOT_PRICED") for v in (b2.get("layouts") or {}).values()),
                  "batch2": {k: v.get("status") for k, v in (b2.get("layouts") or {}).items()} if "error" not in b2 else b2})
    step("forecast with no record -> 3", [py, "scripts/wan_s2_forecast.py", "--timing", f"{D}/missing.json"], (3,))
    step("wall-forecast self-test -> 0", [py, "scripts/wan_s2_wall_forecast.py", "--selftest"], (0,))
    step("wall forecast as the real job runs it, on this rehearsal's records -> 0 (GO) / 2 (REFUSE)",
         [py, "scripts/wan_s2_wall_forecast.py", "--tiny_timing", f"{D}/tiny.json", "--stage_record", f"{D}/stage_wan.json", "--configs", REAL_CONFIGS,
          "--reps", "2", "--warm", "0", "--warm_windows", "1", "--cap_min", "50", "--out", f"{D}/wall.json"], (0, 2))
    wj = json.load(open(f"{D}/wall.json")) if os.path.exists(f"{D}/wall.json") else {}
    steps.append({"name": "the wall forecast computed a number (no missing measurement)", "ok": not wj.get("missing") and isinstance(wj.get("billed_min"), (int, float)),
                  "billed_min": wj.get("billed_min"), "missing": wj.get("missing")})
    step("scratch rm of exactly this job's stage folder", [py, "-m", "mrv.wan_scratch", "rm", stage], (0,))
    steps[-1]["ok"] = steps[-1]["ok"] and not os.path.exists(stage)
    rec = {"script": SCRIPT, "script_sha256": sha(SCRIPT), "helpers": helper_shas(), "steps": steps, "ok": all(s.get("ok") for s in steps),
           "failed_steps": [s["name"] for s in steps if not s.get("ok")], "gpu": gname, "gpu_mem_gb": gmem, "gpu_class": gcls,
           "not_rehearsed": list(NOT_REHEARSED_ALWAYS) + not_reh, "layouts_rehearsed": roles, "tiny_timing": tj, "stage_record": stage_rec,
           "tiny_shrunk": why_shrink or None, "tiny_planes": planes,
           "wall_forecast_billed_min": wj.get("billed_min"), "job": os.environ.get("SLURM_JOB_ID"), "when": time.time(), "off_ledger": True,
           "rule": "council/review-20261128-1830-fable.md (1)"}
    os.makedirs(out_dir, exist_ok=True)
    p = record_path(out_dir)
    json.dump(rec, open(p, "w"), indent=1, default=str)
    print("S2DRY_RECORD", p, "ok" if rec["ok"] else f"FAIL {rec['failed_steps']}", f"(gpu {gname!r}, NOT_REHEARSED {rec['not_rehearsed']})", flush=True)
    return 0 if rec["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true"); g.add_argument("--check", action="store_true"); g.add_argument("--gpu_check", action="store_true")
    p.add_argument("--out_dir", default="runs/dryrun"); p.add_argument("--stage", default="")
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--ckpt", default="runs/wan_ctest_overfit_3757187/ckpt.pt")
    a = p.parse_args(argv)
    if a.check:
        ok, why = check(a.out_dir)
        print("S2DRY_CHECK", "ok" if ok else f"REFUSED: {why}", flush=True)
        return 0 if ok else 2
    if a.gpu_check:
        name, mem, src = detect_gpu()
        cls = gpu_class(name, mem)
        print(f"S2DRY_GPU {name!r} ({cls}, {mem} GB, from {src}) -> {'rehearsal hardware' if cls in ALLOWED else 'REFUSED: not 2080 Ti / A6000 / h200 1g'}", flush=True)
        return 0 if cls in ALLOWED else 2
    return make(a.out_dir, a.stage, a.manifest, a.ckpt)


if __name__ == "__main__":
    sys.exit(main())
