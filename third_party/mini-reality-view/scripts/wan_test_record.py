"""CPU test record for slice jobs (Neon 21:30 S1, Fable 21:30 (a)4: the CPU suite runs in its OWN CPU job, never inside a slice
allocation's --time). NEW file.
  make  (slurm/wan_cpu_tests.sh, CPU only, CUDA_VISIBLE_DEVICES empty): runs scripts/wan_tests.py, scripts/wan_tests_r2.py and (Neon
        22:30 M3 / guard 23:30: the S2 timing gate trusts this record, and mrv/wan_causal.py's own checks were in no record)
        scripts/wan_causal_tests.py, and
        writes runs/tests/<key>.json, key = sha256 over the sha256 of every BOUND file (the two suites, this file, the CPU job
        script, the S2 timing job and its helpers, every mrv/*.py). ok only if both suites exit 0 AND torch was importable (so
        the torch-dependent checks ran instead of skipping: a laptop record never opens the gate). ok needs ALL THREE suites.
  check (the slice job, before its heartbeat): a record for the CURRENT key exists, is ok, ran with torch, and is at most
        --max_age_h old; else exit 2 (refuse unbilled).
  python scripts/wan_test_record.py make      |      python scripts/wan_test_record.py check
"""
import argparse, glob, hashlib, json, os, socket, subprocess, sys, time

SUITES = ("scripts/wan_tests.py", "scripts/wan_tests_r2.py", "scripts/wan_causal_tests.py")
SUMMARY = {"scripts/wan_tests.py": "WAN_TESTS", "scripts/wan_tests_r2.py": "WAN_TESTS", "scripts/wan_causal_tests.py": "WAN_CAUSAL_TESTS"}
BOUND_FIXED = SUITES + ("scripts/wan_test_record.py", "slurm/wan_cpu_tests.sh", "slurm/wan_s2_timing.sh", "scripts/wan_s2_step_timing.py",
                        "scripts/wan_s2_forecast.py", "scripts/wan_s2_wall_forecast.py", "scripts/wan_s2_dryrun.py")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def bound(root="."):
    return sorted(set(BOUND_FIXED) | {os.path.relpath(p, root) for p in glob.glob(os.path.join(root, "mrv", "*.py"))})


def file_shas(root="."):
    return {f: sha(os.path.join(root, f)) for f in bound(root)}


def key_of(shas):
    return hashlib.sha256("".join(f"{v}  {k}\n" for k, v in sorted(shas.items())).encode()).hexdigest()


def record_path(out_dir, root="."):
    return os.path.join(out_dir, f"{key_of(file_shas(root))}.json")


def fails_line(text, prefix):
    return next((l for l in reversed(text.splitlines()) if l.startswith(prefix)), None)


def make(out_dir="runs/tests", py=sys.executable):
    env = {**os.environ, "PYTHONPATH": os.getcwd(), "CUDA_VISIBLE_DEVICES": ""}
    suites = {}
    for s in SUITES:
        t0 = time.time()
        r = subprocess.run([py, s], capture_output=True, text=True, env=env)
        out = r.stdout + r.stderr
        suites[s] = {"rc": r.returncode, "fails_line": fails_line(out, SUMMARY.get(s, "WAN_TESTS")), "skips": sum(1 for l in out.splitlines() if l.startswith("SKIP")),
                     "failed_checks": [l for l in out.splitlines() if l.startswith("FAIL ")][:50], "wall_s": round(time.time() - t0, 1)}
        print(f"WAN_TEST_RECORD {s}: rc {r.returncode} {suites[s]['fails_line']} ({suites[s]['skips']} skipped, {suites[s]['wall_s']} s)", flush=True)
    tv = subprocess.run([py, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, env=env)
    torch_v = tv.stdout.strip() if tv.returncode == 0 else None
    shas = file_shas()
    rec = {"key": key_of(shas), "files": shas, "suites": suites, "torch": torch_v, "ok": all(v["rc"] == 0 for v in suites.values()) and bool(torch_v),
           "when": time.time(), "when_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "host": socket.gethostname(),
           "job": os.environ.get("SLURM_JOB_ID"), "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"]}
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{rec['key']}.json")
    json.dump(rec, open(p, "w"), indent=1)
    print("WAN_TEST_RECORD", p, "ok" if rec["ok"] else ("FAIL (no torch: torch-dependent checks skipped)" if not torch_v else "FAIL"), flush=True)
    return 0 if rec["ok"] else 1


def check(out_dir="runs/tests", max_age_h=24.0, root=".", now=None):
    p = record_path(out_dir, root)
    if not os.path.exists(p):
        return False, f"no CPU test record {p} for the current files (run slurm/wan_cpu_tests.sh first)"
    r = json.load(open(p))
    if r.get("files") != file_shas(root):
        return False, f"CPU test record {p} lists other file hashes"
    missing = [s for s in SUITES if s not in (r.get("suites") or {})]
    if missing:
        return False, f"CPU test record {p} did not run {missing}"
    if not r.get("ok"):
        return False, f"CPU test record {p} did not pass: {[(k, v.get('fails_line')) for k, v in (r.get('suites') or {}).items()]}"
    if not r.get("torch"):
        return False, f"CPU test record {p} ran without torch (torch-dependent checks skipped)"
    age = ((time.time() if now is None else now) - float(r.get("when", 0))) / 3600
    if age > max_age_h:
        return False, f"CPU test record {p} is {age:.1f} h old (> {max_age_h} h)"
    return True, f"ok ({p}, {age:.1f} h old)"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["make", "check", "key"])
    p.add_argument("--dir", default="runs/tests"); p.add_argument("--max_age_h", type=float, default=24.0)
    a = p.parse_args(argv)
    if a.cmd == "key":
        print(key_of(file_shas())); return 0
    if a.cmd == "make":
        return make(a.dir)
    ok, why = check(a.dir, a.max_age_h)
    print("WAN_TEST_RECORD_CHECK", why if ok else f"REFUSED: {why}", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
