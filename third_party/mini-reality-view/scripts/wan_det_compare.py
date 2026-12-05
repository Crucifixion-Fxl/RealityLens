"""Deterministic replay, CPU comparison (council/review-20261128-1730-fable.md option (iii), amended by -swap-astra.md; Neon's
verification council/det-replay-verify-neon.md F1-F3). Writes NOTHING to the gate registry: evidence only, labelled
"deterministic replay"; the council decides any record. A bitwise result certifies the tested continuation under the pinned
launcher only; the production-mode FAIL stays as it is.

S = 16 straight updates under scripts/wan_det_launch.py; R = the exact restore check on S's ckpt_8.pt; D1, D2 = fresh-process
resumes from SHA-verified copies of that file. Required, in this order (any failure decides the reading):
  setup (F3)     : this comparator, the launcher and scripts/wan_restore_check2.py pinned in council/FREEZE-s1.md; every leg's sidecar
                   (smoke, S, D1, D2): exit 0, strict deterministic algorithms ON with warn_only False, CUBLAS_WORKSPACE_CONFIG
                   ":4096:8" set before CUDA was initialised, cudnn deterministic / no benchmark, the launcher sha == the pinned one,
                   the target sha == the FROZEN trainer's pin;                                               else INVALID
  tooling        : a restore record that says the check could NOT run (scripts/wan_restore_check2.py exit 3, "ran": false), was
                   produced by another script, or is for another file than S's ckpt_8.pt -> INVALID (never FAIL_RESTORE: job 3757463)
  restore (F1)   : restore.json PASS by the pinned restore check, for exactly S's ckpt_8.pt (sha recorded); the update-9 report
                   (mrv.wan_resume_ctl.update9_report) on D1 / D2: same batch hash and lr, = old leg B's update 9, = warm-up;
                                                                                                             else FAIL_RESTORE
  structure (F2) : at 9 AND 16, the frozen checker (never with --gates; --expect_step 9 / 16) on S vs D1 and S vs D2, archived, its
                   structural conditions passing; and per file: step == 9 / 16, max Adam step == 9 / 16, init_sha equal across the
                   legs, gate_key == 6a01139c7338c56b;                                                       else INVALID
  bytes (F2)     : RAW-BYTE equality (t.contiguous().view(torch.uint8): +0.0 and -0.0 differ) of every trainable tensor and Adam
                   moment (by name), equal Adam steps, groups, the four RNG states, step, pick chain, gate key; finite values;
                   uncapped per-family counts when not equal. Readings: EXACT (S == D1 == D2 at 9 and 16) / RESTART_CHANGES (D1 ==
                   D2 != S; says whether already at 9) / NOT_REPEATABLE (D1 != D2, a leg failed, or an op refused: unresolved).
Also archives the S/ckpt_8.pt sha256, the checkpoint hashes, every leg's effective settings, the smoke leg's actual attention
dispatch and the per-update cost under the launcher.
  python scripts/wan_det_compare.py --job <det job id> [--root runs] [--freeze council/FREEZE-s1.md] [--out .../compare.json]
"""
import argparse, hashlib, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_resume_ctl as RC

LEGS = ("S", "D1", "D2")
PAIRS = (("S", "D1"), ("S", "D2"), ("D1", "D2"))
GATE_KEY = "6a01139c7338c56b"
RESTORE = "scripts/wan_restore_check2.py"
PINNED = ("scripts/wan_det_compare.py", "scripts/wan_det_launch.py", RESTORE)
TRAINER = "scripts/train_wan_teacher.py"


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def pin_of(freeze, relpath):
    """the sha256 pinned for relpath in FREEZE-s1.md (None if absent)"""
    if not os.path.exists(freeze):
        return None
    for line in open(freeze):
        parts = line.strip().split()
        if len(parts) == 2 and parts[1] == relpath and len(parts[0]) == 64:
            return parts[0]
    return None


def raw_equal(a, b):
    """byte-for-byte equality (dtype, shape and the raw bytes: +0.0 != -0.0, NaN payloads compared as bytes)"""
    import torch
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8), b.detach().reshape(-1).contiguous().view(torch.uint8))


def bit_equal(ck_a, ck_b):
    """-> {"equal", "diffs", "rng_equal", "finite", "families" (uncapped counts when tensors differ)}"""
    import numpy as np
    import torch
    diffs = []
    for k in ("step", "pick_chain", "gate_key"):
        if ck_a.get(k) != ck_b.get(k):
            diffs.append(k)
    if list(ck_a["trainable"]) != list(ck_b["trainable"]):
        diffs.append("trainable name order")
    finite = all(torch.isfinite(t).all().item() for ck in (ck_a, ck_b) for t in ck["trainable"].values())
    nw = [n for n in ck_a["trainable"] if n not in ck_b["trainable"] or not raw_equal(ck_a["trainable"][n], ck_b["trainable"][n])]
    if nw:
        diffs.append(f"{len(nw)} trainable tensors")
    aa, ab = RC.adam_by_name(ck_a), RC.adam_by_name(ck_b)
    finite = finite and all(torch.isfinite(v[k]).all().item() for ad in (aa, ab) for v in ad.values() for k in ("exp_avg", "exp_avg_sq"))
    nm = [n for n in aa if n not in ab or aa[n]["step"] != ab[n]["step"] or any(not raw_equal(aa[n][k], ab[n][k]) for k in ("exp_avg", "exp_avg_sq"))]
    if nm:
        diffs.append(f"{len(nm)} Adam slots / steps")
    if list(ck_a["opt"]["param_groups"]) != list(ck_b["opt"]["param_groups"]):
        diffs.append("optimizer param groups")
    ra, rb = ck_a["rng"], ck_b["rng"]
    rng = {"torch": raw_equal(ra["torch"], rb["torch"]),
           "cuda": (ra.get("cuda") is None and rb.get("cuda") is None) or (ra.get("cuda") is not None and rb.get("cuda") is not None and raw_equal(ra["cuda"], rb["cuda"])),
           "python": ra["python"] == rb["python"],
           "numpy": ra["numpy"][0] == rb["numpy"][0] and np.array_equal(ra["numpy"][1], rb["numpy"][1]) and tuple(ra["numpy"][2:]) == tuple(rb["numpy"][2:])}
    if not all(rng.values()):
        diffs.append(f"RNG {[k for k, v in rng.items() if not v]}")
    if not finite:
        diffs.append("non-finite tensor")
    fam = None
    if nw or nm:
        fam = RC.family_counts(ck_a, ck_b)
        for f in fam.values():
            if "tensors" in f:
                f["not_bitwise"] = f["tensors"] - f["bitwise"]
        fam["raw_byte_differences"] = {"weights": len(nw), "adam_slots": len(nm)}  # includes +0.0 / -0.0 (family_counts compares values)
    return {"equal": not diffs, "diffs": diffs, "rng_equal": rng, "finite": finite, "families": fam}


def explicit_structure(cks, step, gate_key=GATE_KEY):
    """F2: per file step == step, max Adam step == step, gate_key == the signed key; init_sha equal across the legs"""
    why = []
    for k, ck in cks.items():
        if ck.get("step") != step:
            why.append(f"{k}: step {ck.get('step')} != {step}")
        st = [float(v["step"]) for v in ck["opt"]["state"].values()]
        if not st or max(st) != step:
            why.append(f"{k}: max Adam step {max(st) if st else None} != {step}")
        if ck.get("gate_key") != gate_key:
            why.append(f"{k}: gate_key {ck.get('gate_key')} != {gate_key}")
    if len({ck.get("init_sha") for ck in cks.values()}) != 1 or any(ck.get("init_sha") is None for ck in cks.values()):
        why.append(f"init_sha differs or missing: {[ck.get('init_sha') for ck in cks.values()]}")
    return not why, why


def sidecar_ok(sc, trainer_pin, launcher_sha):
    """F3: the switches the launcher recorded (read back from torch) are the strict ones, on the frozen trainer"""
    sw = sc.get("switches") or {}
    why = []
    if sc.get("exit_code") != 0 or sc.get("status") != "ok":
        why.append(f"exit {sc.get('exit_code')} / status {sc.get('status')}")
    for k, want in (("deterministic_algorithms", True), ("deterministic_warn_only", False), ("CUBLAS_WORKSPACE_CONFIG", ":4096:8"),
                    ("cuda_initialized_before_switches", False), ("cudnn_deterministic", True), ("cudnn_benchmark", False)):
        if sw.get(k) != want:
            why.append(f"{k} = {sw.get(k)!r} (need {want!r})")
    if not trainer_pin or sc.get("target_sha256") != trainer_pin or sc.get("target") != TRAINER:
        why.append(f"target {sc.get('target')} sha {str(sc.get('target_sha256'))[:12]} is not the frozen trainer {str(trainer_pin)[:12]}")
    if sc.get("launcher_sha256") != launcher_sha:
        why.append("launcher sha differs from the pinned launcher")
    return not why, why


def reading(eq, sidecars, structural_ok=True, setup_ok=True, restore_ok=True, restore_failed=False, restore_tooling=False, pins_ok=True, u9_tooling=False):
    """eq: {9: {"S_D1", "S_D2", "D1_D2"}, 16: {...}} raw-byte equality; sidecars: launcher records of every leg;
    restore_failed: a restore record EXISTS and is not a PASS for S's step-8 file (the job then stops before D1 / D2, so their
    sidecars are missing) -> FAIL_RESTORE takes precedence over the missing-leg reading (Neon F1b).
    Order (Neon pin-verify 21:38 item 1): pins first (unpinned tooling decides nothing), then the restore record's own tooling /
    mismatch, then an op refused (NOT_REPEATABLE: a post-restore D1 / D2 refusal leaves no update-9 record, which must NOT read as
    INVALID), then a missing update-9 record after a passing restore (u9_tooling: INVALID), then crashes / switches."""
    if not pins_ok:
        return "INVALID", "pins: the comparator / launcher / restore check or the frozen trainer is not pinned in FREEZE-s1.md (see pins)"
    if restore_tooling:
        return "INVALID", "tooling: the restore check could not run / is not the pinned v2 / is for another file (nothing was compared)"
    if restore_failed:
        return "FAIL_RESTORE", "the restore check ran and did not pass for S's step-8 file (D1 / D2 not run)"
    refused = [s.get("refused_op") for s in sidecars if s.get("status") == "DET_OP_REFUSED"]
    if refused:
        return "NOT_REPEATABLE", f"an op refused deterministic mode: {refused} (unresolved)"
    if u9_tooling:
        return "INVALID", "tooling: the restore passed but a restart's / the reference leg's update-9 record (or S's step-8 file) is missing"
    if any(s.get("exit_code") != 0 for s in sidecars):  # Fable 18:30 signed: a crash never gets a result label
        return "INVALID", "tooling: a launcher leg crashed or is missing (see sidecars); nothing concluded"
    if not setup_ok:
        return "INVALID", "pins / launcher switches not as required (see setup)"
    if not restore_ok:
        return "FAIL_RESTORE", "restore check or update-9 inputs failed (see restore / update9)"
    e16, e9 = eq.get(16) or {}, eq.get(9) or {}
    if not (e16 and e9):
        return "INVALID", "tooling: checkpoints at 9 / 16 missing; nothing concluded"
    if not structural_ok:
        return "INVALID", "a frozen / explicit structural check failed at 9 or 16 (see structure)"
    if all(e16.values()) and all(e9.values()):
        return "EXACT", "S == D1 == D2 at updates 9 and 16 (raw bytes)"
    if e16.get("D1_D2") and e9.get("D1_D2"):
        return "RESTART_CHANGES", ("D1 == D2 != S; " + ("already at update 9" if not (e9.get("S_D1") and e9.get("S_D2")) else "from after update 9"))
    return "NOT_REPEATABLE", "D1 != D2: the switches do not give repeatable arithmetic (first divergence recorded as unresolved)"


def last_timing(log_path):
    rec = None
    if os.path.exists(log_path):
        for line in open(log_path):
            line = line.strip()
            if line.startswith("{"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "step_s" in r:
                    rec = r
    return {k: rec.get(k) for k in ("update", "step_s", "e2e_s", "data_s", "wait_s", "mem_gb")} if rec else None


def frozen_check(a_ck, b_ck, expect_step):
    """the frozen checker, NEVER with --gates; archived as a deterministic-replay report"""
    r = subprocess.run([sys.executable, "scripts/wan_resume_check.py", a_ck, b_ck, "--expect_step", str(expect_step)], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.getcwd()})
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESUME_CHECK ")), None)
    js = json.loads(line.split(" ", 1)[1]) if line else {"error": (r.stdout + r.stderr)[-500:]}
    js.update(rc=r.returncode, label="deterministic replay (no --gates)")
    return js


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True); p.add_argument("--root", default="runs"); p.add_argument("--out", default="")
    p.add_argument("--freeze", default="council/FREEZE-s1.md"); p.add_argument("--old", default="3757188")
    p.add_argument("--gate_key", default=GATE_KEY)
    a = p.parse_args(argv)
    J, R = a.job, a.root
    D = f"{R}/wan_det_resume_{J}"
    dirs = {k: f"{R}/wan_ctest_det{k}_{J}" for k in LEGS}
    side = {}
    for k in ("smoke",) + LEGS:
        f = f"{D}/det_{k}.json"
        side[k] = json.load(open(f)) if os.path.exists(f) else {"status": "missing", "exit_code": -1}
    # ---- setup (F3): pins + every leg's effective switches
    pins = {f: RC.pinned(a.freeze, sha(f), f) for f in PINNED}
    trainer_pin = pin_of(a.freeze, TRAINER)
    side_chk = {k: sidecar_ok(v, trainer_pin, sha("scripts/wan_det_launch.py")) for k, v in side.items()}
    pins_ok = all(pins.values()) and bool(trainer_pin)
    setup_ok = pins_ok and all(ok for ok, _ in side_chk.values())
    import torch
    cache = {}
    load = lambda f: cache.setdefault(f, torch.load(f, map_location="cpu", weights_only=False))
    s8 = f"{dirs['S']}/ckpt_8.pt"
    s8_sha = sha(s8) if os.path.exists(s8) else None
    # ---- restore + update 9 (F1)
    rst = json.load(open(f"{D}/restore.json")) if os.path.exists(f"{D}/restore.json") else {"ok": False, "why": ["no restore record"]}
    rst_exists = os.path.exists(f"{D}/restore.json")
    s_done = all(side[k].get("exit_code") == 0 for k in ("smoke", "S"))
    restore_tooling = (s_done and not rst_exists) or (rst_exists and (rst.get("ran") is False or rst.get("status") == "COULD_NOT_RUN" or rst.get("restore_check_sha256") != sha(RESTORE)
                                      or s8_sha is None or rst.get("ckpt_sha256") != s8_sha))
    restore_pass = (not restore_tooling) and bool(rst.get("ok")) and rst_exists
    u9 = {"ok": False, "why": ["S/ckpt_8.pt missing"]}
    if s8_sha:
        A8 = load(s8)["args"]
        lr9 = float(A8["lr"]) * min(1.0, 9 / float(A8["warmup"]))
        u9 = RC.update9_report({k: f"{dirs[k]}/log.jsonl" for k in ("D1", "D2")}, f"{R}/wan_ctest_resB_{a.old}/log.jsonl", lr9)
    # guard F3: the frozen update9_report calls a MISSING fork / reference update-9 record a failure. After a PASSING restore the
    # restarts were due, so a missing record means a leg died or a log is gone: nothing compared -> tooling (INVALID), never FAIL_RESTORE
    u9_missing = any(str(w).startswith("missing update-") or (str(w).startswith("reference update-") and "missing" in str(w)) for w in u9.get("why") or [])
    u9_tooling = restore_pass and (u9_missing or not s8_sha)   # kept apart from the restore record's tooling: an op refusal decides first
    restore_ok = restore_pass and bool(u9.get("ok"))
    res = {"job": J, "label": "deterministic replay", "S_ckpt_8_sha256": s8_sha, "pins": pins, "trainer_pin": trainer_pin,
           "sidecars": side, "sidecar_checks": {k: {"ok": ok, "why": w} for k, (ok, w) in side_chk.items()},
           "attention_dispatch": side["smoke"].get("attention_dispatch"), "restore": rst, "restore_pass": restore_pass, "update9": u9,
           "timing": {k: last_timing(f"{d}/log.jsonl") for k, d in dirs.items()}, "at": {}, "structure": {}, "checkpoint_sha256": {},
           "frozen_checker_reports": {}}
    # ---- structure + bytes at 9 and 16 (F2)
    eq, st_ok = {}, True
    for step in (9, 16):
        files = {k: f"{d}/ckpt_{step}.pt" for k, d in dirs.items()}
        miss = [k for k, f in files.items() if not os.path.exists(f)]
        if miss:
            res["at"][step] = {"missing": miss}; st_ok = False; continue
        for k, f in files.items():
            res["checkpoint_sha256"][f] = sha(f)
        cks = {k: load(f) for k, f in files.items()}
        ok_x, why_x = explicit_structure(cks, step, a.gate_key)
        reps = {f"{x}_vs_{y}@{step}": frozen_check(files[x], files[y], step) for x, y in (("S", "D1"), ("S", "D2"))}
        res["frozen_checker_reports"].update(reps)
        ok_f = all("error" not in r and RC.structural_ok(r) for r in reps.values())
        res["structure"][step] = {"explicit_ok": ok_x, "explicit_why": why_x, "frozen_structural_ok": ok_f}
        st_ok = st_ok and ok_x and ok_f
        pr = {f"{x}_{y}": bit_equal(cks[x], cks[y]) for x, y in PAIRS}
        res["at"][step] = pr
        eq[step] = {k: v["equal"] for k, v in pr.items()}
    restore_failed = rst_exists and not restore_tooling and not restore_pass  # Neon F1b: the check RAN and found a mismatch
    v, why = reading(eq, [side[k] for k in ("smoke",) + LEGS], st_ok, setup_ok, restore_ok, restore_failed, restore_tooling, pins_ok, u9_tooling)
    res.update(reading=v, why=why, setup_ok=setup_ok, pins_ok=pins_ok, restore_ok=restore_ok, structural_ok=st_ok,
               restore_tooling=restore_tooling or u9_tooling, restore_record_tooling=restore_tooling, u9_tooling=u9_tooling, gate_registry_written=False,
               note="nothing is written to the gate registry; the production-mode FAIL stays; the council decides any record")
    out = a.out or f"{D}/compare.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print("WAN_DET_COMPARE", v, json.dumps({"why": why, "eq": eq, "setup_ok": setup_ok, "restore_ok": restore_ok, "structural_ok": st_ok,
                                            "attention": (res["attention_dispatch"] or {}).get("backends"), "timing": res["timing"]}, default=str))
    return 0 if v == "EXACT" else 1


if __name__ == "__main__":
    sys.exit(main())
