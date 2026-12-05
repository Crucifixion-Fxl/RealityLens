"""Reuse mode of slurm/wan_resume_control.sh (job 3757463 fix): before an allocation reuses A1 / A2 of an earlier control job, verify
they are exactly what that job wrote and complete. NEW file, CPU only; refuses (exit 2) on any doubt, before any slice work:
  1 runs/wan_resume_control_<job>/step8.sha256 exists, lists exactly <A1>/ckpt_8.pt and <A2>/ckpt_8.pt, and both files hash to it
    (checked FIRST, without torch);
  2 ckpt_8.pt is at update 8; ckpt_16.pt and ckpt.pt are at update 16 with the same gate key and init sha; log.jsonl has an
    update-16 training record;
Writes --out (reuse.json: the verified hashes of every reused file) and exits 0.
  python scripts/wan_resume_reuse_check.py --job 3757463 --out runs/wan_resume_control_<new job>/reuse.json
"""
import argparse, hashlib, json, os, sys


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def refuse(msg):
    print("REUSE refused:", msg, flush=True)
    sys.exit(2)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True); p.add_argument("--root", default="runs"); p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    R, J = a.root, a.job
    dirs = {"A1": os.path.join(R, f"wan_ctest_ctlA1_{J}"), "A2": os.path.join(R, f"wan_ctest_ctlA2_{J}")}
    lst = os.path.join(R, f"wan_resume_control_{J}", "step8.sha256")
    if not os.path.exists(lst):
        refuse(f"{lst} missing")
    want = {}
    for line in open(lst):
        parts = line.split()
        if len(parts) == 2:
            want[os.path.normpath(parts[1])] = parts[0]
    rec = {"job": J, "step8_sha256_file": lst, "files": {}}
    for k, d in dirs.items():
        f8 = os.path.normpath(os.path.join(d, "ckpt_8.pt"))
        if f8 not in want:
            refuse(f"{lst} does not list {f8}")
        if not os.path.exists(f8) or sha(f8) != want[f8]:
            refuse(f"{f8} differs from {lst} (or is missing)")
        rec["files"][f8] = want[f8]
    if len(want) != 2:
        refuse(f"{lst} lists {len(want)} files (need exactly A1 and A2 step-8)")
    import torch
    for k, d in dirs.items():
        k8 = torch.load(os.path.join(d, "ckpt_8.pt"), map_location="cpu", weights_only=False, mmap=True)
        if k8.get("step") != 8:
            refuse(f"{d}/ckpt_8.pt is at update {k8.get('step')}")
        for f in ("ckpt_16.pt", "ckpt.pt"):
            path = os.path.join(d, f)
            if not os.path.exists(path):
                refuse(f"{path} missing")
            ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if ck.get("step") != 16 or ck.get("gate_key") != k8.get("gate_key") or ck.get("init_sha") != k8.get("init_sha"):
                refuse(f"{path}: step {ck.get('step')} / gate key / init sha do not continue {d}/ckpt_8.pt")
            rec["files"][os.path.normpath(path)] = sha(path)
        lg = os.path.join(d, "log.jsonl")
        recs = [json.loads(l) for l in open(lg) if l.strip().startswith("{")] if os.path.exists(lg) else []
        if not any(r.get("update") == 16 and "batch_sha" in r for r in recs):
            refuse(f"{lg} has no update-16 training record")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1)
    print("REUSE verified", json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
