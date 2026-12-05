"""Keep the Python environment warm in saxa's page cache from OUTSIDE the billed job (Fable 00:30 (c)1). CPU only, no GPU, no ledger.
NEW file, OUTSIDE every pin set (no gate script reads it; the forecasts read only its record). Run by slurm/venv_warm.sh.
Why (Fable 00:30 (a)3, untested reading): saxa's client for the shared disk drops cached files untouched for ~10 min, so a trainer
process that starts > 10 min after the last one re-reads the venv from Lustre (379 s cold vs 12 s warm in the start-up probe).
The cache belongs to the node, not to one job, so a separate job that touches the files every 4 min keeps them warm for the billed
job without changing any gate file.
Trimmed 29 Nov 01:30 (Fable ruling + guard M1 / W2: the full re-read ran non-stop at Lustre speed, kept nothing cached and competed
with stage-in). One PASS:
  1. (always) a FRESH python process (so nothing is cached in sys.modules) runs `import torch, diffusers, peft` and then the
     trainer's own module-level imports (numpy, mrv.wan_cond, mrv.wan_plan, mrv.wan_stage, mrv.guide, diffusers.AutoencoderKLWan),
     each timed; PYTHONDONTWRITEBYTECODE=1 and CUDA hidden: it writes no __pycache__ and touches no GPU;
  2. (OPT-IN, --reread so | all; default none = imports only) re-reads the library files under the venv (and the base interpreter's
     stdlib when it lives elsewhere) plus mrv/ and scripts/: `so` = *.so / *.so.* only, `all` = also *.py / *.pyc; read to nowhere
     in 8 MB blocks, timed, counted.
Spacing: the next pass starts at max(previous START + --every_s, previous END + --rest_s), so passes never run back to back: with a
pass shorter than every_s - rest_s they start every --every_s (240 s); a longer pass is followed by --rest_s (120 s) of rest. Any
start-to-start gap over --max_gap_s (480 s, Fable's limit) is recorded in long_gaps and flagged in the log (VENV_WARM LONG_GAP).
It writes ONLY runs/venv_warm/<warm job>.json (replaced atomically after each pass: header + every pass's timings); its log is the
Slurm log. It never writes any other runs/ file. Stops when --until_job has left squeue (or is no longer PENDING / RUNNING /
CONFIGURING / COMPLETING / SUSPENDED), after --max_h hours (default 3), or on SIGTERM (the record says which). --until_job is
required (the default stop); only --no_until runs without one, then --max_h alone stops it.
Forecast rule (Fable 00:30 (c)1, scripts/wan_s1_guards.py warm_rule): a start-up from a run this warmer warmed (until_job = that
job, or the warmer's window covers it) feeds a price only if this warmer's job id is in that run's own record (budget.json
venv_warm_jobs, written by the job's budget stop from squeue at billing start).
  python scripts/venv_warm.py --until_job <billed job> [--max_h 3] [--every_s 240] [--rest_s 120] [--reread none|so|all]
                              [--max_gap_s 480] [--out runs/venv_warm/<job>.json]
  python scripts/venv_warm.py selftest
"""
import argparse, glob, json, os, signal, socket, subprocess, sys, sysconfig, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBS = "import torch, diffusers, peft"
TRAINER = ("numpy", "torch", "mrv.wan_cond", "mrv.wan_plan", "mrv.wan_stage", "mrv.guide", "diffusers:AutoencoderKLWan")
LIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING"}
EXTS = (".so", ".py", ".pyc")
REREAD = ("none", "so", "all")
_STOP = []

PROBE = r"""
import json, sys, time
out = {}
t = time.time(); import torch, diffusers, peft; out["libs"] = round(time.time() - t, 3)
for m in sys.argv[1:]:
    t = time.time()
    try:
        if ":" in m:
            mod, name = m.split(":"); getattr(__import__(mod, fromlist=[name]), name)
        else:
            __import__(m)
        out[m] = round(time.time() - t, 3)
    except Exception as e:
        out[m] = f"error {type(e).__name__}: {e}"[:200]
print("VENV_WARM_IMPORTS " + json.dumps(out))
"""


def lib_dirs(venv):
    """the directories whose library files a trainer start reads: the venv, the base stdlib if outside it, mrv/, scripts/"""
    dirs = [venv, os.path.join(ROOT, "mrv"), os.path.join(ROOT, "scripts")]
    std = sysconfig.get_paths().get("stdlib")
    if std and not os.path.realpath(std).startswith(os.path.realpath(venv)):
        dirs.append(std)
    return [d for d in dirs if os.path.isdir(d)]


def is_lib(name):
    return name.endswith(EXTS) or ".so." in name


def is_so(name):
    return name.endswith(".so") or ".so." in name


def reread(dirs, block=8 << 20, kind="all"):
    """read every library file under dirs (kind all: .so / .py / .pyc; kind so: shared objects only; no file read twice)
    -> {files, bytes, seconds, errors, kind}"""
    want = is_so if kind == "so" else is_lib
    t, n, b, err, seen = time.time(), 0, 0, 0, set()
    buf = bytearray(block)
    for d in dirs:
        for root, subdirs, files in os.walk(d, followlinks=False):
            for f in files:
                if not want(f):
                    continue
                p = os.path.join(root, f)
                try:
                    rp = os.path.realpath(p)
                    if rp in seen:
                        continue
                    seen.add(rp)
                    with open(rp, "rb", buffering=0) as fh:
                        while True:
                            k = fh.readinto(buf)
                            if not k:
                                break
                            b += k
                    n += 1
                except OSError:
                    err += 1
    return {"files": n, "bytes": b, "seconds": round(time.time() - t, 2), "errors": err, "kind": kind}


def imports(python):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": ROOT, "HF_HUB_OFFLINE": "1"}
    t = time.time()
    try:
        r = subprocess.run([python, "-c", PROBE, *TRAINER], capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
        line = next((l for l in r.stdout.splitlines() if l.startswith("VENV_WARM_IMPORTS ")), None)
        res = json.loads(line.split(" ", 1)[1]) if line else {"error": (r.stdout + r.stderr)[-300:]}
        res["rc"] = r.returncode
    except Exception as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}"}
    res["process_s"] = round(time.time() - t, 2)
    return res


def job_state(job):
    """squeue state of the job, '' if it has left squeue, None if squeue could not be asked"""
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return "" if "Invalid job id" in (r.stderr or "") else None
    return (r.stdout.strip().splitlines() or [""])[0].strip()


def write_atomic(path, rec):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    json.dump(rec, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def run(a, state_fn=job_state, sleep_fn=time.sleep, now_fn=time.time, pass_fn=None):
    job = a.job or os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
    out = a.out or os.path.join(ROOT, "runs", "venv_warm", f"{job}.json")
    venv = os.path.abspath(a.venv)
    py = a.python or os.path.join(venv, "bin", "python")
    dirs = lib_dirs(venv)
    kind = getattr(a, "reread", "none") or "none"
    rest_s = float(getattr(a, "rest_s", 120.0))
    max_gap_s = float(getattr(a, "max_gap_s", 480.0))
    t0 = now_fn()
    rec = {"warm_job": job, "until_job": a.until_job or None, "node": socket.gethostname().split(".")[0], "t_start": round(t0, 1),
           "t_start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t0)), "t_last": None, "t_end": None, "stop": None,
           "every_s": a.every_s, "rest_s": rest_s, "max_gap_s": max_gap_s, "reread": kind, "max_h": a.max_h, "python": py,
           "dirs": dirs if kind != "none" else [], "libs": LIBS, "trainer_imports": list(TRAINER), "passes": [], "long_gaps": []}
    do_pass = pass_fn or (lambda: {"imports": imports(py), **({"reread": reread(dirs, kind=kind)} if kind != "none" else {})})
    k, prev = 0, None
    while True:
        if _STOP:
            rec["stop"] = f"signal {_STOP[0]}"; break
        if a.until_job:
            st = state_fn(a.until_job)
            if st is not None and st not in LIVE:
                rec["stop"] = f"job {a.until_job} ended ({st or 'left squeue'})"; break
        if now_fn() - t0 >= a.max_h * 3600:
            rec["stop"] = f"max duration {a.max_h} h"; break
        k += 1
        ts = now_fn()
        p_ = {"pass": k, "t": round(ts, 1), "utc": time.strftime("%H:%M:%S", time.gmtime(ts)), **do_pass()}
        te = now_fn()
        p_["pass_s"] = round(te - ts, 2)
        p_["gap_s"] = round(ts - prev, 2) if prev is not None else None   # start-to-start since the previous pass
        if p_["gap_s"] is not None and p_["gap_s"] > max_gap_s:
            rec["long_gaps"].append({"pass": k, "gap_s": p_["gap_s"], "utc": p_["utc"]})
            print(f"VENV_WARM LONG_GAP {p_['gap_s']} s > {max_gap_s} s before pass {k} (the venv may have gone cold)", flush=True)
        prev = ts
        rec["passes"].append(p_); rec["t_last"] = round(now_fn(), 1)
        write_atomic(out, rec)
        print("VENV_WARM pass", json.dumps(p_), flush=True)
        nxt = max(ts + a.every_s, te + rest_s)   # never back to back: at least rest_s after this pass ENDED
        wait = nxt - now_fn()
        while wait > 0 and not _STOP:
            sleep_fn(min(wait, 10.0)); wait = nxt - now_fn()
    rec["t_end"] = round(now_fn(), 1)
    write_atomic(out, rec)
    print("VENV_WARM stop", rec["stop"], "passes", k, "record", out, flush=True)
    return rec


def selftest():
    """the 01:30 trim: imports only by default, opt-in re-read (so / all), never back to back, long gaps flagged, --until_job required"""
    import contextlib, io, tempfile, types
    fails = []

    def check(name, cond, info=None):
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {info}"), flush=True)
        if not cond:
            fails.append(name)

    with tempfile.TemporaryDirectory() as td:
        os.makedirs(f"{td}/v/lib")
        for n in ("a.so", "b.so.1", "c.py", "d.pyc", "e.txt"):
            open(f"{td}/v/lib/{n}", "wb").write(b"x" * 1000)
        check("reread so = shared objects only (2 files); all = .so/.py/.pyc (4)",
              reread([f"{td}/v"], kind="so")["files"] == 2 and reread([f"{td}/v"])["files"] == 4)
        base = dict(job="w", venv=f"{td}/v", python=sys.executable, until_job="", max_h=0.5, every_s=240.0)

        def go(durs, **kw):
            clock, it = [0.0], iter(durs)
            a = types.SimpleNamespace(**{**base, "out": f"{td}/runs/w{len(durs)}{kw.get('reread', '')}.json", **kw})
            with contextlib.redirect_stdout(io.StringIO()) as so:
                rec = run(a, sleep_fn=lambda x: clock.__setitem__(0, clock[0] + x), now_fn=lambda: clock[0],
                          pass_fn=lambda: (clock.__setitem__(0, clock[0] + next(it, 30.0)), {"imports": {"libs": 1.0}})[1])
            return rec, so.getvalue()
        r1, _ = go([30.0] * 10)
        starts = [x["t"] for x in r1["passes"]]
        check("short passes (30 s): start every 240 s", all(b - a_ == 240.0 for a_, b in zip(starts, starts[1:])) and len(starts) == 8, starts)
        r2, log2 = go([400.0, 30.0, 500.0, 30.0, 30.0], rest_s=120.0)
        st2 = [x["t"] for x in r2["passes"]]
        ends = [x["t"] + x["pass_s"] for x in r2["passes"]]
        check("long pass (400 s): the next starts 120 s after it ENDED (never back to back)", st2[1] == 520.0 and all(s_ - e_ >= 120.0 for s_, e_ in zip(st2[1:], ends)), st2)
        check("start-to-start gaps over 480 s recorded + logged", [g["pass"] for g in r2["long_gaps"]] == [2, 4] and "LONG_GAP" in log2, r2["long_gaps"])
        check("imports only by default: no reread in the record", r1["reread"] == "none" and r1["dirs"] == [] and "reread" not in r1["passes"][0])
        a = types.SimpleNamespace(**{**base, "out": f"{td}/runs/real.json", "reread": "so", "max_h": 1e-9})
        with contextlib.redirect_stdout(io.StringIO()):
            r3 = run(a, pass_fn=None)
        check("--reread so is recorded (opt-in)", r3["reread"] == "so" and r3["stop"].startswith("max duration"))
    for argv, want in ((["--max_h", "1"], 2), (["--no_until", "--max_h", "0"], 2), (["--until_job", "1", "--reread", "py"], 2)):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                main(argv)
            rc = 0
        except SystemExit as e:
            rc = e.code
        check(f"main refuses {argv}", rc == want, rc)
    print(f"VENV_WARM_SELFTEST FAILS={len(fails)}", flush=True)
    return 1 if fails else 0


def main(argv=None):
    if (argv if argv is not None else sys.argv[1:]) == ["selftest"]:
        return selftest()
    p = argparse.ArgumentParser()
    p.add_argument("--until_job", default=""); p.add_argument("--max_h", type=float, default=3.0); p.add_argument("--every_s", type=float, default=240.0)
    p.add_argument("--no_until", action="store_true", help="run without --until_job (then only --max_h / SIGTERM stop it)")
    p.add_argument("--rest_s", type=float, default=120.0, help="minimum rest after a pass ENDS before the next starts")
    p.add_argument("--reread", choices=REREAD, default="none", help="opt-in file re-read per pass: so = shared objects, all = .so/.py/.pyc")
    p.add_argument("--max_gap_s", type=float, default=480.0, help="flag start-to-start gaps over this (Fable: 480 s)")
    p.add_argument("--venv", default=os.path.join(ROOT, ".venv")); p.add_argument("--python", default="")
    p.add_argument("--job", default=""); p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if not a.until_job and not a.no_until:
        p.error("give --until_job <billed job> (the default stop); --no_until runs on --max_h alone")
    if a.max_h <= 0 or a.every_s <= 0 or a.rest_s < 0:
        p.error("--max_h and --every_s must be positive, --rest_s >= 0")
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(s, lambda n, f: _STOP.append(n))
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
