"""Off-ledger dry run of the deterministic replay (Fable 18:30 signed dry-run rule, council/review-20261128-1830-fable.md; Neon
council/resume-fix-verify-neon.md). NEW file.

--make  (slurm/wan_det_resume.sh REHEARSAL=1, on a NON-slice GPU such as h200_1g.18gb, no ledger): runs every non-trainer command
        of the replay with its real arguments and reaches every stop label once on purpose, then writes
        runs/dryrun/<sha256 of slurm/wan_det_resume.sh>.json with the sha256 of the script and of every helper it calls (HELPERS,
        incl. scripts/wan_tests.py):
          scratch (shm-r1 C2 / C3 / C5): sweep, free >= 150 GB, the free refusal, rm refusing the parent / reds-v1 / a wildcard /
                  a climb / another name (siblings untouched), the Wan folder staged to this job's scratch folder with the frozen
                  staging code, the cold-stage (4) and no-startup-record (3) labels, the exact cleanup;
          strict smoke : scripts/wan_det_launch.py --smoke 1 on scripts/wan_det_smoke_model.py (real Wan + WanCond, 2 updates,
                  checkpointing on to fit 18 GB): ONLY exit 0 passes; 11 (an op refused) -> the record FAILS with the op named
                  (guard F4a), so the real run refuses. Neon 21:30 S2: the smoke loads Wan from the staged folder
                  (--wan=<stage>/wan; its record must name that folder), never from Lustre (3757655 nearly timed out on it);
          restore : scripts/wan_restore_check2.py with --wan <stage>/wan (as the real run) on control 3757463's sha-verified A1
                  step-8 file -> PASS 0 (built from the staged folder); a to_k / to_q order-swapped copy -> MISMATCH 5
                  (FAIL_RESTORE); a missing checkpoint -> COULD_NOT_RUN 3 (INVALID);
          copy check: the REAL pre-restart helper scripts/wan_fork_copy.py (guard F4b): true copy 0, a source differing from the
                  recorded sha 6 with its label, source missing 3;
          comparator: scripts/wan_det_compare.py on an empty job -> INVALID;
          trainer legs: NOT rehearsed, by name (the frozen trainer needs ~28 GB at the signed MICRO=1 GRAD_CKPT=0 and refuses any
                  other setting in resume-test mode; rule (ii) allows listing them).
--check (the real slice run, before its heartbeat): the record for the CURRENT script sha must exist, be ok, and list exactly the
        current helper hashes; else exit 2.
  python scripts/wan_det_dryrun.py --make      |      python scripts/wan_det_dryrun.py --check
"""
import argparse, hashlib, json, os, subprocess, sys, time

SCRIPT = "slurm/wan_det_resume.sh"
HELPERS = (SCRIPT, "scripts/wan_det_launch.py", "scripts/wan_det_compare.py", "scripts/wan_restore_check2.py", "scripts/wan_det_smoke_model.py",
           "scripts/wan_det_dryrun.py", "scripts/wan_fork_copy.py", "mrv/wan_scratch.py", "scripts/wan_tests.py")
TRAINER_LEGS = ("smoke (2 updates)", "S (16 updates)", "D1 (resume 8 -> 16)", "D2 (resume 8 -> 16)")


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
    """-> (ok, why): the dry-run record for the current script exists, passed, and pins exactly the current helper hashes"""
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
    return True, "ok"


def run(cmd, env_extra=None):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd(), **(env_extra or {})})
    return r.returncode, (r.stdout + r.stderr)[-1500:], round(time.time() - t0, 1)


def make(out_dir, ref_ckpt, ref_sha_file, stage="", manifest="data/wan_manifest_v1.json", py=sys.executable):
    D = os.path.join(out_dir, f"work_{os.environ.get('SLURM_JOB_ID') or os.getpid()}")
    os.makedirs(D, exist_ok=True)
    steps = []
    from mrv import wan_scratch as SC
    root = SC.default_root()
    stage = stage or SC.stage_path(os.environ.get("SLURM_JOB_ID") or os.getpid())
    wan = os.path.join(stage, "wan")   # the real run passes --wan $STAGE/wan

    def step(name, cmd, expect, label_for=None, **extra):
        rc, out, wall = run(cmd)
        ok = rc in expect
        steps.append({"name": name, "cmd": cmd, "expect_rc": list(expect), "rc": rc, "ok": ok, "label": (label_for or {}).get(rc), "wall_s": wall,
                      "tail": out, **extra})
        print(f"DRYRUN {name}: rc {rc} expect {list(expect)} -> {'ok' if ok else 'FAIL'}", flush=True)
        return rc

    # ---- scratch (council/shm-r1-fable.md C2 / C3): sweep, free space, refusals reached on purpose, nothing else touched
    sib = sorted(os.listdir(root)) if os.path.isdir(root) else []
    step("scratch sweep of leftovers (jobs not in squeue)", [py, "-m", "mrv.wan_scratch", "sweep"], (0,))
    step("scratch free space >= 150 GB", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "150"], (0,))
    step("scratch free-space refusal reached (min 1e9 GB) -> exit 2", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "1e9"], (2,))
    for nm, bad in (("the parent", root), ("the sibling dataset", os.path.join(root, "reds-v1")), ("a wildcard", os.path.join(root, "mrv_stage_*")),
                    ("a relative climb", os.path.join(root, "mrv_stage_1", "..", "reds-v1")), ("another name", os.path.join(root, "mrv_other_1"))):
        step(f"scratch rm refuses {nm} -> exit 2", [py, "-m", "mrv.wan_scratch", "rm", bad], (2,))
    sib_after = sorted(os.listdir(root)) if os.path.isdir(root) else []
    steps.append({"name": "scratch siblings untouched by the refusals and the sweep (reds-v1 kept)",
                  "ok": [x for x in sib if not SC.SWEEP_NAME.fullmatch(x)] == [x for x in sib_after if not SC.SWEEP_NAME.fullmatch(x)],
                  "siblings": [x for x in sib_after if not SC.SWEEP_NAME.fullmatch(x)]})
    # ---- the Wan folder staged to this job's scratch folder with the frozen staging code (what --wan $STAGE/wan points at)
    step("Wan folder staged to the scratch stage (frozen stage_plan + stage_reuse)",
         [py, "-m", "mrv.wan_scratch", "stage", "--manifest", manifest, "--stage", stage, "--wan_only", "--out", f"{D}/stage_wan.json"], (0,))
    # ---- the C5 stop labels reached on purpose: a cold stage after smoke (4) and a leg without a startup record (3)
    os.makedirs(f"{D}/cold_leg", exist_ok=True)
    open(f"{D}/cold_leg/log.jsonl", "w").write(json.dumps({"startup": {"stage_cold": True}}) + "\n")
    step("cold stage after smoke -> exit 4 (slurm: INVALID, stage vanished)", [py, "-m", "mrv.wan_scratch", "cold", f"{D}/cold_leg"], (4,))
    step("no startup record -> exit 3 (slurm: INVALID)", [py, "-m", "mrv.wan_scratch", "cold", f"{D}/nolog"], (3,))
    # reference step-8 file, sha-verified against the control job's list
    want = None
    if os.path.exists(ref_sha_file):
        for line in open(ref_sha_file):
            parts = line.split()
            if len(parts) == 2 and os.path.normpath(parts[1]) == os.path.normpath(ref_ckpt):
                want = parts[0]
    ref_ok = want is not None and os.path.exists(ref_ckpt) and sha(ref_ckpt) == want
    steps.append({"name": "reference step-8 file verified", "ok": ref_ok, "ckpt": ref_ckpt, "sha256": want})
    # ---- strict smoke on the real model (not the trainer): ONLY exit 0 passes (guard F4a: an op refused = the replay is void)
    step("strict smoke (real Wan + WanCond, 2 updates, launcher --smoke 1) must exit 0",
         [py, "scripts/wan_det_launch.py", "--smoke", "1", "--target", "scripts/wan_det_smoke_model.py", "--sidecar", f"{D}/smoke_sidecar.json", "--",
          "--out", f"{D}/smoke_model.json", f"--wan={wan}"], (0,), {0: "runs under strict mode", 11: "DET_OP_REFUSED: replay void (op named in refused_op)"})
    side = json.load(open(f"{D}/smoke_sidecar.json")) if os.path.exists(f"{D}/smoke_sidecar.json") else {}
    steps[-1].update(attention_dispatch=side.get("attention_dispatch"), refused_op=side.get("refused_op"), switches=side.get("switches"))
    if steps[-1]["rc"] == 11:
        print(f"DRYRUN FAIL: an op was refused under strict deterministic mode: {side.get('refused_op')}", flush=True)
    smj = json.load(open(f"{D}/smoke_model.json")) if os.path.exists(f"{D}/smoke_model.json") else {}
    steps.append({"name": "strict smoke built Wan from the staged scratch folder (not Lustre / the HF cache)",
                  "ok": steps[-1]["rc"] == 0 and smj.get("wan") == wan, "wan": smj.get("wan"), "want": wan})
    labels = {0: "PASS", 5: "FAIL_RESTORE", 3: "INVALID (tooling)"}
    if ref_ok:
        step("restore PASS on the reference step-8 file (--wan <stage>/wan as the real run)",
             [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", ref_ckpt, "--wan", wan, "--out", f"{D}/restore_pass.json"], (0,), labels)
        rj = json.load(open(f"{D}/restore_pass.json")) if os.path.exists(f"{D}/restore_pass.json") else {}
        steps.append({"name": "restore built from the staged scratch folder", "ok": rj.get("wan_source") == "staged folder", "wan_source": rj.get("wan_source")})
        import torch
        ck = torch.load(ref_ckpt, map_location="cpu", weights_only=False)
        ks = list(ck["trainable"])
        ik = next((i for i, k in enumerate(ks) if ".attn1.to_k." in k and "lora_B" in k), None)
        iq = next((i for i, k in enumerate(ks) if ".attn1.to_q." in k and "lora_B" in k and ck["trainable"][k].shape == ck["trainable"][ks[ik]].shape), None) if ik is not None else None
        if ik is not None and iq is not None:
            ks[ik], ks[iq] = ks[iq], ks[ik]
            ck["trainable"] = {k: ck["trainable"][k] for k in ks}
            torch.save(ck, f"{D}/swapped_ckpt_8.pt")
            step("restore MISMATCH on a to_k / to_q order-swapped copy", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{D}/swapped_ckpt_8.pt",
                                                                         "--wan", wan, "--out", f"{D}/restore_mismatch.json"], (5,), labels)
            os.remove(f"{D}/swapped_ckpt_8.pt")
        else:
            steps.append({"name": "restore MISMATCH on a to_k / to_q order-swapped copy", "ok": False, "why": "no same-shape to_k / to_q LoRA-B pair found"})
        del ck
    step("restore COULD_NOT_RUN on a missing checkpoint", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{D}/missing.pt", "--wan", wan,
                                                            "--out", f"{D}/restore_cnr.json"], (3,), labels)
    # ---- the REAL pre-restart copy check (scripts/wan_fork_copy.py, called by slurm/wan_det_resume.sh before D1 / D2; guard F4b)
    fc = {0: "copy verified", 6: "copy differs (slurm exit 6)", 3: "could not run (slurm INVALID, exit 3)"}
    if ref_ok:
        step("copy check: a true copy of the step-8 file -> 0", [py, "scripts/wan_fork_copy.py", "--src", ref_ckpt, "--want", want, "--dst", f"{D}/D1/ckpt.pt",
                                                              "--name", "D1"], (0,), fc)
        with open(f"{D}/D1/ckpt.pt", "ab") as fh:   # a source whose bytes differ from the recorded sha
            fh.write(b"x")
        step("copy check: a source differing from the recorded sha -> exit 6, label printed",
             [py, "scripts/wan_fork_copy.py", "--src", f"{D}/D1/ckpt.pt", "--want", want, "--dst", f"{D}/D2/ckpt.pt", "--name", "D2"], (6,), fc)
        steps[-1]["label_printed"] = "copy differs from" in steps[-1]["tail"]
        steps[-1]["ok"] = steps[-1]["ok"] and steps[-1]["label_printed"]
        for f_ in (f"{D}/D1/ckpt.pt", f"{D}/D2/ckpt.pt"):
            if os.path.exists(f_):
                os.remove(f_)
    step("copy check: source missing at the moment of use -> exit 3", [py, "scripts/wan_fork_copy.py", "--src", f"{D}/missing.pt", "--want", "0" * 64,
                                                                     "--dst", f"{D}/D3/ckpt.pt", "--name", "D3"], (3,), fc)
    os.makedirs(f"{D}/fake/wan_det_resume_dry", exist_ok=True)
    rc, out, wall = run([py, "scripts/wan_det_compare.py", "--job", "dry", "--root", f"{D}/fake"])
    cj = json.load(open(f"{D}/fake/wan_det_resume_dry/compare.json")) if os.path.exists(f"{D}/fake/wan_det_resume_dry/compare.json") else {}
    steps.append({"name": "comparator on an empty job reads INVALID", "ok": cj.get("reading") == "INVALID", "rc": rc, "reading": cj.get("reading"), "wall_s": wall})
    # ---- cleanup of exactly this job's stage folder
    step("scratch rm of exactly this job's stage folder -> 0, gone", [py, "-m", "mrv.wan_scratch", "rm", stage], (0,))
    steps[-1]["ok"] = steps[-1]["ok"] and not os.path.exists(stage)
    rec = {"script": SCRIPT, "script_sha256": sha(SCRIPT), "helpers": helper_shas(), "steps": steps, "ok": all(s.get("ok") for s in steps),
           "failed_steps": [s["name"] for s in steps if not s.get("ok")], "refused_op": side.get("refused_op"), "stage": stage,
           "trainer_legs_not_rehearsed": {k: "frozen trainer needs ~28 GB at the signed MICRO=1 GRAD_CKPT=0 and refuses any other setting in "
                                             "resume-test mode (re-time gate); exercised instead by the strict smoke on the same model" for k in TRAINER_LEGS},
           "job": os.environ.get("SLURM_JOB_ID"), "when": time.time(), "off_ledger": True, "rule": "council/review-20261128-1830-fable.md (1)"}
    try:
        import torch
        rec["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        rec["gpu"] = None
    os.makedirs(out_dir, exist_ok=True)
    p = record_path(out_dir)
    json.dump(rec, open(p, "w"), indent=1, default=str)
    print("DRYRUN_RECORD", p, "ok" if rec["ok"] else f"FAIL {rec['failed_steps']}" + (f" refused op {rec['refused_op']}" if rec["refused_op"] else ""), flush=True)
    return 0 if rec["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true"); g.add_argument("--check", action="store_true")
    p.add_argument("--out_dir", default="runs/dryrun")
    p.add_argument("--ref_ckpt", default="runs/wan_ctest_ctlA1_3757463/ckpt_8.pt")
    p.add_argument("--ref_sha_file", default="runs/wan_resume_control_3757463/step8.sha256")
    p.add_argument("--stage", default="", help="this job's scratch stage folder (default /disk/scratch/$USER/mrv_stage_<job>)")
    p.add_argument("--manifest", default="data/wan_manifest_v1.json")
    a = p.parse_args(argv)
    if a.check:
        ok, why = check(a.out_dir)
        print("DRYRUN_CHECK", "ok" if ok else f"REFUSED: {why}", flush=True)
        return 0 if ok else 2
    return make(a.out_dir, a.ref_ckpt, a.ref_sha_file, a.stage, a.manifest)


if __name__ == "__main__":
    sys.exit(main())
