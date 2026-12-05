"""Off-ledger dry run of the S1 resume control (Fable 18:30 signed dry-run rule, council/review-20261128-1830-fable.md; Neon pin-verify
21:38 item 2: slurm/wan_resume_control.sh had no dry-run gate and no REHEARSAL path). NEW file, mirrors scripts/wan_det_dryrun.py.
--make  (slurm/wan_resume_control.sh REHEARSAL=1 on rehearsal hardware only: 2080 Ti, A6000 or an h200 1g slice; no ledger): runs
        every non-trainer command of the control with its real arguments and reaches every stop label once on purpose, then writes
        runs/dryrun/<sha256 of slurm/wan_resume_control.sh>.json with the sha256 of the script and every helper (HELPERS):
          hardware : the CUDA-visible GPU name + class (mrv.wan_hw); anything else -> the record FAILS;
          scratch  : sweep, free >= 150 GB and its refusal, rm refusing the parent / reds-v1 / a wildcard / a climb / another name
                     (siblings untouched), the Wan folder staged to this job's scratch folder (frozen staging code), the cold-stage
                     (4) and no-startup-record (3) labels, the exact cleanup;
          memcheck : mrv.wan_stage memcheck as the real job runs it (0, or its refusal 9 on a rehearsal --mem below the 170G);
          reuse    : scripts/wan_resume_reuse_check.py on the reuse job's A1 / A2 (--reuse_job, default 3757463) -> 0, and on a job
                     that does not exist -> 2 (the slurm "REUSE refused" path);
          restore  : scripts/wan_restore_check2.py with --wan <stage>/wan on the reuse job's sha-verified A1 step-8 file -> PASS 0
                     AND the slurm's own staged-source check on that record -> 0 (and on a record with another source -> 1);
                     a to_k / to_q order-swapped copy -> MISMATCH 5; a missing checkpoint -> COULD_NOT_RUN 3;
          copies   : scripts/wan_fork_copy.py true copy 0, a source differing from the recorded sha 6 (label printed), missing 3;
          update9  : scripts/wan_restore_check2.py update9 on forks that never ran -> 3 (the "could NOT run" line);
          verdict  : scripts/wan_resume_control_verdict2.py with an empty freeze file -> its refusal 2;
          trainer  : A1, A2, F1-F4 NOT rehearsed, by name (the frozen trainer needs ~28 GB at the signed MICRO=1 GRAD_CKPT=0 and refuses
                     any other setting in resume-test mode; rule (ii)).
--check (the real slice run, before its heartbeat): the record for the CURRENT script sha exists, is ok, was made on rehearsal
        hardware, and lists exactly the current helper hashes; else exit 2.
--gpu_check (REHEARSAL start): exit 0 on rehearsal hardware, 2 otherwise.
"""
import argparse, hashlib, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv.wan_hw import ALLOWED, gpu_class, detect_gpu   # noqa: E402

SCRIPT = "slurm/wan_resume_control.sh"
HELPERS = (SCRIPT, "scripts/wan_restore_check2.py", "scripts/wan_resume_summary.py", "scripts/wan_resume_control_verdict2.py", "mrv/wan_resume_ctl.py",
           "scripts/wan_resume_reuse_check.py", "scripts/wan_fork_copy.py", "mrv/wan_scratch.py", "scripts/wan_resume_dryrun.py", "mrv/wan_hw.py",
           "scripts/wan_tests.py")
TRAINER_LEGS = ("A1 (16 updates)", "A2 (16 updates)", "F1 (resume 8 -> 16)", "F2 (resume 8 -> 16)", "F3 (resume 8 -> 16)", "F4 (resume 8 -> 16)")
# the slurm script's staged-source check after a restore PASS (kept byte-identical in spirit: same field, same value)
STAGED_CHECK = "import json,sys;s=json.load(open(sys.argv[1])).get('wan_source');print('restore wan source:',s);sys.exit(0 if s=='staged folder' else 1)"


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


def make(out_dir, reuse_job, stage="", manifest="data/wan_manifest_v1.json", py=sys.executable):
    D = os.path.join(out_dir, f"resctl_work_{os.environ.get('SLURM_JOB_ID') or os.getpid()}")
    os.makedirs(D, exist_ok=True)
    steps = []
    from mrv import wan_scratch as SC
    root = SC.default_root()
    stage = stage or SC.stage_path(os.environ.get("SLURM_JOB_ID") or os.getpid())
    wan = os.path.join(stage, "wan")
    ref_ckpt = f"runs/wan_ctest_ctlA1_{reuse_job}/ckpt_8.pt"
    ref_sha_file = f"runs/wan_resume_control_{reuse_job}/step8.sha256"

    def step(name, cmd, expect, label_for=None, **extra):
        rc, out, wall = run(cmd)
        steps.append({"name": name, "cmd": cmd, "expect_rc": list(expect), "rc": rc, "ok": rc in expect, "label": (label_for or {}).get(rc), "wall_s": wall,
                      "tail": out, **extra})
        print(f"RESCTL_DRY {name}: rc {rc} expect {list(expect)} -> {'ok' if rc in expect else 'FAIL'}", flush=True)
        return rc
    gname, gmem, gsrc = detect_gpu(py)
    gcls = gpu_class(gname, gmem)
    steps.append({"name": "rehearsal hardware (2080 Ti, A6000 or an h200 1g slice)", "ok": gcls in ALLOWED, "gpu": gname, "gpu_class": gcls, "source": gsrc})
    # ---- scratch (C2 / C3): sweep, free space, refusals reached on purpose, nothing else touched
    sib = sorted(os.listdir(root)) if os.path.isdir(root) else []
    step("scratch sweep of leftovers (jobs not in squeue)", [py, "-m", "mrv.wan_scratch", "sweep"], (0,))
    step("scratch free space >= 150 GB", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "150"], (0,))
    step("scratch free-space refusal reached (min 1e9 GB) -> exit 2", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "1e9"], (2,))
    for nm, bad in (("the parent", root), ("the sibling dataset", os.path.join(root, "reds-v1")), ("a wildcard", os.path.join(root, "mrv_stage_*")),
                    ("a relative climb", os.path.join(root, "mrv_stage_1", "..", "reds-v1")), ("another name", os.path.join(root, "mrv_other_1"))):
        step(f"scratch rm refuses {nm} -> exit 2", [py, "-m", "mrv.wan_scratch", "rm", bad], (2,))
    sib_after = sorted(os.listdir(root)) if os.path.isdir(root) else []
    steps.append({"name": "scratch siblings untouched by the refusals and the sweep (reds-v1 kept)",
                  "ok": [x for x in sib if not SC.SWEEP_NAME.fullmatch(x)] == [x for x in sib_after if not SC.SWEEP_NAME.fullmatch(x)]})
    step("memcheck as the real job runs it (0, or its refusal 9 below the 170G request)", [py, "-m", "mrv.wan_stage", "memcheck", "--manifest", manifest, "--no_dev"],
         (0, 9), {0: "memory request covers the stage-in", 9: "memory request too small (rehearsal --mem): the real job exits 9 unbilled"})
    # ---- reuse mode inputs
    step(f"reuse check on job {reuse_job}'s A1 / A2 -> 0", [py, "scripts/wan_resume_reuse_check.py", "--job", str(reuse_job), "--out", f"{D}/reuse.json"], (0,))
    step("reuse check on a job that does not exist -> 2 (REUSE refused)", [py, "scripts/wan_resume_reuse_check.py", "--job", "0000000", "--out", f"{D}/reuse_none.json"], (2,))
    # ---- Wan staged to this job's scratch folder (reuse mode stages it before the restore)
    step("Wan folder staged to the scratch stage (frozen staging code)", [py, "-m", "mrv.wan_scratch", "stage", "--manifest", manifest, "--stage", stage, "--wan_only",
                                                                         "--out", f"{D}/stage_wan.json"], (0,))
    steps.append({"name": "staged Wan folder loadable", "ok": all(os.path.isfile(os.path.join(stage, "wan", s_, "config.json")) for s_ in ("transformer", "vae"))})
    os.makedirs(f"{D}/cold_leg", exist_ok=True)
    open(f"{D}/cold_leg/log.jsonl", "w").write(json.dumps({"startup": {"stage_cold": True}}) + "\n")
    step("cold stage after the first process -> exit 4 (slurm: INVALID, stage vanished)", [py, "-m", "mrv.wan_scratch", "cold", f"{D}/cold_leg"], (4,))
    step("no startup record -> exit 3 (slurm: INVALID)", [py, "-m", "mrv.wan_scratch", "cold", f"{D}/nolog"], (3,))
    # ---- reference step-8 file, sha-verified against the reuse job's list
    want = None
    if os.path.exists(ref_sha_file):
        for line in open(ref_sha_file):
            parts = line.split()
            if len(parts) == 2 and os.path.normpath(parts[1]) == os.path.normpath(ref_ckpt):
                want = parts[0]
    ref_ok = want is not None and os.path.exists(ref_ckpt) and sha(ref_ckpt) == want
    steps.append({"name": "reference step-8 file verified", "ok": ref_ok, "ckpt": ref_ckpt, "sha256": want})
    labels = {0: "PASS", 5: "FAIL_RESTORE", 3: "INVALID (tooling)"}
    if ref_ok:
        step("restore PASS on A1's step-8 file (--wan <stage>/wan as the real run)",
             [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", ref_ckpt, "--wan", wan, "--out", f"{D}/restore_pass.json"], (0,), labels)
        step("the slurm staged-source check on that record -> 0", [py, "-c", STAGED_CHECK, f"{D}/restore_pass.json"], (0,))
        json.dump({"wan_source": "recipe repo id (offline HF cache)"}, open(f"{D}/restore_lustre.json", "w"))
        step("the slurm staged-source check on a Lustre-built record -> 1 (slurm INVALID)", [py, "-c", STAGED_CHECK, f"{D}/restore_lustre.json"], (1,))
        import torch
        ck = torch.load(ref_ckpt, map_location="cpu", weights_only=False)
        ks = list(ck["trainable"])
        ik = next((i for i, k in enumerate(ks) if ".attn1.to_k." in k and "lora_B" in k), None)
        iq = next((i for i, k in enumerate(ks) if ".attn1.to_q." in k and "lora_B" in k and ck["trainable"][k].shape == ck["trainable"][ks[ik]].shape), None) if ik is not None else None
        if ik is not None and iq is not None:
            ks[ik], ks[iq] = ks[iq], ks[ik]
            ck["trainable"] = {k: ck["trainable"][k] for k in ks}
            torch.save(ck, f"{D}/swapped_ckpt_8.pt")
            step("restore MISMATCH on a to_k / to_q order-swapped copy -> 5", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{D}/swapped_ckpt_8.pt",
                                                                              "--wan", wan, "--out", f"{D}/restore_mismatch.json"], (5,), labels)
            os.remove(f"{D}/swapped_ckpt_8.pt")
        else:
            steps.append({"name": "restore MISMATCH on a to_k / to_q order-swapped copy -> 5", "ok": False, "why": "no same-shape to_k / to_q LoRA-B pair"})
        del ck
    step("restore COULD_NOT_RUN on a missing checkpoint -> 3", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{D}/missing.pt", "--wan", wan,
                                                                 "--out", f"{D}/restore_cnr.json"], (3,), labels)
    # ---- fork copies (scripts/wan_fork_copy.py, as before F1..F4)
    fc = {0: "copy verified", 6: "copy differs (slurm exit 6)", 3: "could not run (slurm INVALID, exit 3)"}
    if ref_ok:
        step("copy check: a true copy of the step-8 file -> 0", [py, "scripts/wan_fork_copy.py", "--src", ref_ckpt, "--want", want, "--dst", f"{D}/F1/ckpt.pt",
                                                              "--name", "F1"], (0,), fc)
        with open(f"{D}/F1/ckpt.pt", "ab") as fh:
            fh.write(b"x")
        step("copy check: a source differing from the recorded sha -> exit 6, label printed",
             [py, "scripts/wan_fork_copy.py", "--src", f"{D}/F1/ckpt.pt", "--want", want, "--dst", f"{D}/F2/ckpt.pt", "--name", "F2"], (6,), fc)
        steps[-1]["label_printed"] = "copy differs from" in steps[-1]["tail"]
        steps[-1]["ok"] = steps[-1]["ok"] and steps[-1]["label_printed"]
        for f_ in (f"{D}/F1/ckpt.pt", f"{D}/F2/ckpt.pt"):
            if os.path.exists(f_):
                os.remove(f_)
    step("copy check: source missing at the moment of use -> exit 3", [py, "scripts/wan_fork_copy.py", "--src", f"{D}/missing.pt", "--want", "0" * 64,
                                                                     "--dst", f"{D}/F3/ckpt.pt", "--name", "F3"], (3,), fc)
    # ---- update 9 on forks that never ran (the slurm prints "could NOT run"), verdict refusal
    step("update9 on forks that never ran -> 3 (could NOT run)", [py, "scripts/wan_restore_check2.py", "update9", "--ckpt", ref_ckpt if ref_ok else f"{D}/missing.pt",
                                                                 "--forks", *[f"F{i}={D}/never_F{i}" for i in range(1, 5)], "--ref_log", f"{D}/never_ref.jsonl",
                                                                 "--out", f"{D}/update9.json"], (3,))
    open(f"{D}/empty_freeze.md", "w").write("```\n```\n")
    step("verdict v2 with nothing pinned -> its refusal 2", [py, "scripts/wan_resume_control_verdict2.py", "--job", "dry", "--root", f"{D}/fake",
                                                             "--freeze", f"{D}/empty_freeze.md"], (2,))
    # ---- cleanup of exactly this job's stage folder
    step("scratch rm of exactly this job's stage folder -> 0, gone", [py, "-m", "mrv.wan_scratch", "rm", stage], (0,))
    steps[-1]["ok"] = steps[-1]["ok"] and not os.path.exists(stage)
    rec = {"script": SCRIPT, "script_sha256": sha(SCRIPT), "helpers": helper_shas(), "steps": steps, "ok": all(s.get("ok") for s in steps),
           "failed_steps": [s["name"] for s in steps if not s.get("ok")], "gpu": gname, "gpu_mem_gb": gmem, "gpu_class": gcls, "stage": stage,
           "reuse_job": str(reuse_job),
           "trainer_legs_not_rehearsed": {k: "frozen trainer needs ~28 GB at the signed MICRO=1 GRAD_CKPT=0 and refuses any other setting in "
                                             "resume-test mode (re-time gate); rule (ii)" for k in TRAINER_LEGS},
           "job": os.environ.get("SLURM_JOB_ID"), "when": time.time(), "off_ledger": True, "rule": "council/review-20261128-1830-fable.md (1)"}
    os.makedirs(out_dir, exist_ok=True)
    p = record_path(out_dir)
    json.dump(rec, open(p, "w"), indent=1, default=str)
    print("RESCTL_DRY_RECORD", p, "ok" if rec["ok"] else f"FAIL {rec['failed_steps']}", f"(gpu {gname!r})", flush=True)
    return 0 if rec["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true"); g.add_argument("--check", action="store_true"); g.add_argument("--gpu_check", action="store_true")
    p.add_argument("--out_dir", default="runs/dryrun"); p.add_argument("--reuse_job", default="3757463")
    p.add_argument("--stage", default=""); p.add_argument("--manifest", default="data/wan_manifest_v1.json")
    a = p.parse_args(argv)
    if a.check:
        ok, why = check(a.out_dir)
        print("RESCTL_DRY_CHECK", "ok" if ok else f"REFUSED: {why}", flush=True)
        return 0 if ok else 2
    if a.gpu_check:
        name, mem, src = detect_gpu()
        cls = gpu_class(name, mem)
        print(f"RESCTL_DRY_GPU {name!r} ({cls}, {mem} GB, from {src}) -> {'rehearsal hardware' if cls in ALLOWED else 'REFUSED'}", flush=True)
        return 0 if cls in ALLOWED else 2
    return make(a.out_dir, a.reuse_job, a.stage, a.manifest)


if __name__ == "__main__":
    sys.exit(main())
