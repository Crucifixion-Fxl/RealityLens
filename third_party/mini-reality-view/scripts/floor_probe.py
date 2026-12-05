"""Floor probe (Fable 01:30 (d), council/review-20261129-0130-fable.md): one free CPU job on saxa, three facts for Astra's page.
NEW file, OUTSIDE every pin set; no gate script reads it. CPU only (CUDA hidden), no ledger, no heartbeat. Run by slurm/floor_probe.sh;
the later check of fact C is slurm/persist_check.sh. Reading guide: council/probe-floor-README.md.
  A  is the ~100 s import floor CPU work or waiting?  `import torch, diffusers, peft` in a fresh process, 3x back to back, from the
     venv on the shared disk (cwd + PYTHONPATH = the project, as the trainer runs). Per run: wall (parent clock), the child's own
     CPU (os.wait4 rusage: user + sys, all threads), major / minor page faults, block in, voluntary / involuntary context switches;
     from inside the child right after the import: /proc/self/schedstat (time on CPU, time waiting for a CPU), /proc/self/io
     (rchar, read_bytes, syscr), delayacct_blkio_ticks (/proc/self/stat field 42), torch.__file__, sys.base_prefix; the
     `-X importtime` top entries; node load around each run (/proc/loadavg, /proc/pressure/{cpu,io,memory} deltas).
  B  does a copy of the venv on /disk/scratch import in <= 30 s?  The venv AND its base interpreter when that lives on the shared
     disk (uv: pyvenv.cfg `home`) are copied with `cp -a` to <scratch root>/mrv_venvprobe_<job>/{venv,base}; the copy's
     pyvenv.cfg `home` and every venv symlink into the old base are re-pointed at the copy. Copy timed; then the same import 3x
     from the copy, same cwd / PYTHONPATH; torch.__file__ must be inside the copy, else the run is "COPY NOT USED". The folder is
     removed at the end (also on SIGTERM), by the rules below.
  C  does a file on /disk/scratch outlive the job that wrote it?  <scratch root>/mrv_persist_<job>/blob (--persist_mb MB, default
     1024 = Fable's 1 GB) + marker (blob sha256, this job, boot id) are written FIRST and left behind. slurm/persist_check.sh
     (`persist_check`) later checks them >= 30 min after this job ended, then removes exactly that folder.
Folder rules (mrv/wan_scratch.py C2, applied to this probe's own names; wan_scratch's rm list is pinned and is not widened): a
folder is created / removed only if its parent is exactly the scratch root (wan_scratch.default_root(), MRV_SCRATCH_ROOT for tests),
its name is mrv_venvprobe_<digits> or mrv_persist_<digits>, it is written literally (no wildcard / shell characters), and it is not
a symlink and does not resolve elsewhere. Nothing else under the root is ever touched (reds-v1, ring-*, other jobs' folders).
Record: runs/floor_probe/<job>.json (Fable's predictions written into it verbatim BEFORE any measurement), one FLOOR_PROBE line.
  python scripts/floor_probe.py run [--job J] [--persist_mb 1024] [--deadline_s 2220]
  python scripts/floor_probe.py persist_check --probe_job J [--min_wait_min 30]
  python scripts/floor_probe.py rm <path>          (the same folder rules, for a leftover; prints what it did)
  python scripts/floor_probe.py selftest
"""
import argparse, hashlib, json, os, re, shutil, signal, socket, statistics, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mrv import wan_scratch as WSC  # noqa: E402  (stdlib only; default_root, GLOB_CHARS)

FABLE_FILE = "council/review-20261129-0130-fable.md"
# copied verbatim from council/review-20261129-0130-fable.md lines 18-21 (the selftest checks each line is in that file)
PREDICTIONS = [
    "**(d) Most valuable next step: one free CPU job on saxa (new script, outside every pin set, ~25 min), three facts for Astra's page.** Predictions written first:",
    "- A. Same import twice under `/usr/bin/time -v` with `-X importtime`: CPU time vs wall, top entries. Mine, low confidence: CPU is over 60 % of wall (work, not waiting), since the floor ignored cache and sweep speed. If wall is over 3x CPU it is waiting on the shared disk.",
    "- B. Copy .venv + the uv Python to /disk/scratch, same import from the copy, print `torch.__file__` and `sys.base_prefix`: <= 30 s first, <= 15 s second. Over 60 s -> the copy is dropped for S1 AND S2.",
    "- C. Leave a 1 GB hashed file there; a second CPU job checks it 30+ min after the first has ended. Lost -> option E is dead; say so.",
]
LIBS = "import torch, diffusers, peft"
OWN_NAME = re.compile(r"mrv_(venvprobe|persist)_[0-9]+")
_STOP = []

# runs inside the measured interpreter; stdlib only before the import; tolerant of a missing /proc (local selftest on macOS)
CHILD = r"""
import json, os, sys, time
t0 = time.time(); c0 = time.process_time()
exec(sys.argv[1])
t1 = time.time(); c1 = time.process_time()
def rd(p):
    try:
        return open(p).read()
    except OSError:
        return None
out = {"import_wall_s": round(t1 - t0, 3), "import_cpu_s": round(c1 - c0, 3), "prefix": sys.prefix, "base_prefix": sys.base_prefix,
       "executable": sys.executable}
out["torch_file"] = getattr(sys.modules.get("torch"), "__file__", None)
s = rd("/proc/self/schedstat")
if s:
    f = s.split(); out["sched_on_cpu_s"] = int(f[0]) / 1e9; out["sched_runq_wait_s"] = int(f[1]) / 1e9
io = rd("/proc/self/io")
if io:
    out["io"] = {k: int(v) for k, v in (l.split(": ") for l in io.strip().splitlines())}
st = rd("/proc/self/stat")
if st:
    out["blkio_delay_s"] = int(st.rsplit(")", 1)[1].split()[39]) / os.sysconf("SC_CLK_TCK")
stat = rd("/proc/self/status")
if stat:
    for l in stat.splitlines():
        if l.startswith(("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches", "Threads")):
            k, v = l.split(":"); out[k.strip()] = int(v)
pre = [os.path.realpath(p) for p in sys.argv[2:] if p]
if pre:
    outside = sorted({os.path.dirname(m.__file__) for m in list(sys.modules.values())
                      if getattr(m, "__file__", None) and not any(os.path.realpath(m.__file__).startswith(p + os.sep) for p in pre)})
    out["modules_outside"] = len(outside); out["modules_outside_dirs"] = outside[:8]
print("FLOOR_CHILD " + json.dumps(out))
"""


# ------------------------------------------------------------------------------------------------ folder rules
def safe_dir(p, root):
    """-> (ok, why): p is exactly <root>/mrv_venvprobe_<digits> or <root>/mrv_persist_<digits>, literal, not a symlink"""
    if not isinstance(p, str) or not p:
        return False, "empty path"
    if set(p) & WSC.GLOB_CHARS:
        return False, f"{p!r}: wildcard / shell characters"
    if not os.path.isabs(root) or os.path.normpath(root) != root or root == "/":
        return False, f"scratch root {root!r} is not an absolute normal path"
    if not os.path.isabs(p) or os.path.normpath(p) != p:
        return False, f"{p!r}: not an absolute normal path"
    if os.path.dirname(p) != root:
        return False, f"{p!r}: not directly inside {root}"
    if not OWN_NAME.fullmatch(os.path.basename(p)):
        return False, f"{p!r}: name is not mrv_venvprobe_<job> / mrv_persist_<job>"
    if os.path.islink(p):
        return False, f"{p!r} is a symlink"
    if os.path.exists(p) and os.path.realpath(p) != os.path.join(os.path.realpath(root), os.path.basename(p)):
        return False, f"{p!r} resolves elsewhere ({os.path.realpath(p)})"
    return True, "ok"


def own_path(kind, job, root):
    if not re.fullmatch(r"[0-9]+", str(job)):
        raise SystemExit(f"FLOOR_PROBE refused: job id {job!r} is not digits (folders are named by the Slurm job id)")
    return os.path.join(root, f"mrv_{kind}_{job}")


def rm_dir(p, root):
    """-> (rc, msg): 0 removed / absent, 2 refused (nothing touched)"""
    ok, why = safe_dir(p, root)
    if not ok:
        return 2, f"FLOOR_RM REFUSED: {why}"
    if not os.path.lexists(p):
        return 0, f"FLOOR_RM {p}: absent"
    shutil.rmtree(p)
    return 0, f"FLOOR_RM {p}: removed"


# ------------------------------------------------------------------------------------------------ helpers
def now_utc(t=None):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() if t is None else t))


def write_atomic(path, rec):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    os.replace(tmp, path)


def boot_id():
    try:
        return open("/proc/sys/kernel/random/boot_id").read().strip()
    except OSError:
        return None


def fs_type(p):
    try:
        r = subprocess.run(["stat", "-f", "-c", "%T", p], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def node_load():
    """node-wide load: loadavg + PSI totals (us); None where absent"""
    rec = {}
    try:
        rec["loadavg"] = open("/proc/loadavg").read().split()[:3]
    except OSError:
        rec["loadavg"] = None
    for k in ("cpu", "io", "memory"):
        try:
            tot = {}
            for l in open(f"/proc/pressure/{k}"):
                kind, *kv = l.split()
                tot[kind] = int(dict(x.split("=") for x in kv)["total"])
            rec[f"psi_{k}_us"] = tot
        except (OSError, KeyError, ValueError):
            rec[f"psi_{k}_us"] = None
    return rec


def load_delta(a, b):
    out = {"loadavg_before": a.get("loadavg"), "loadavg_after": b.get("loadavg")}
    for k in ("cpu", "io", "memory"):
        x, y = a.get(f"psi_{k}_us"), b.get(f"psi_{k}_us")
        out[f"psi_{k}_stall_s"] = {kind: round((y[kind] - x[kind]) / 1e6, 2) for kind in y if kind in x} if x and y else None
    return out


def parse_importtime(stderr, top=15):
    """-X importtime lines -> the slowest modules by self time and the slowest top-level packages by cumulative time (seconds)"""
    rows = []
    for l in stderr.splitlines():
        m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \|( *)(\S+)", l)
        if m:
            rows.append((int(m.group(1)) / 1e6, int(m.group(2)) / 1e6, len(m.group(3)) // 2, m.group(4)))
    tops = sorted((r for r in rows if r[2] == 0), key=lambda r: -r[1])[:top]
    selfs = sorted(rows, key=lambda r: -r[0])[:top]
    return {"modules": len(rows), "sum_self_s": round(sum(r[0] for r in rows), 2),
            "top_level_cumulative": [[r[3], round(r[1], 3)] for r in tops], "top_self": [[r[3], round(r[0], 3)] for r in selfs]}


_CHILD_PROC = []   # the measured process running now (killed if this job is stopped mid-measurement)


def _exitcode(sts):
    try:
        return os.waitstatus_to_exitcode(sts)
    except AttributeError:   # python < 3.9
        return -os.WTERMSIG(sts) if os.WIFSIGNALED(sts) else os.WEXITSTATUS(sts)


def measure_import(python, cwd, env, prefixes=(), code=None, timeout=900, importtime=True):
    """one fresh process: wall (parent), CPU + faults + context switches (os.wait4 rusage of exactly this child, all its threads),
    the child's own /proc counters, -X importtime top entries, node load around it"""
    code = code or LIBS
    l0 = node_load()
    args = [python] + (["-X", "importtime"] if importtime else []) + ["-c", CHILD, code, *prefixes]
    with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
        t0 = time.time()
        p = subprocess.Popen(args, cwd=cwd, env=env, stdout=fo, stderr=fe)
        _CHILD_PROC.append(p)
        killer = threading.Timer(timeout, p.kill); killer.start()
        try:
            _, sts, ru = os.wait4(p.pid, 0)
        finally:
            killer.cancel(); _CHILD_PROC.remove(p)
        wall = time.time() - t0
        p.returncode = _exitcode(sts)   # reaped here: tell Popen so it never waits again
        fo.seek(0); fe.seek(0); out, err = fo.read(), fe.read()
    rec = {"wall_s": round(wall, 3), "rc": p.returncode, "timed_out": wall >= timeout,
           "cpu_user_s": round(ru.ru_utime, 3), "cpu_sys_s": round(ru.ru_stime, 3), "cpu_s": round(ru.ru_utime + ru.ru_stime, 3),
           "majflt": ru.ru_majflt, "minflt": ru.ru_minflt, "inblock": ru.ru_inblock, "nvcsw": ru.ru_nvcsw, "nivcsw": ru.ru_nivcsw,
           "maxrss_kb": ru.ru_maxrss}
    rec["cpu_frac"] = round(rec["cpu_s"] / wall, 3) if wall > 0 else None
    line = next((l for l in out.splitlines() if l.startswith("FLOOR_CHILD ")), None)
    rec["child"] = json.loads(line.split(" ", 1)[1]) if line else None
    if rec["child"] is None:
        rec["error"] = (out + err)[-600:]
    rec["importtime"] = parse_importtime(err) if importtime else None
    c = rec["child"] or {}
    if "sched_on_cpu_s" in c:   # main thread only: time on CPU, waiting for a CPU, and the rest (blocked: disk / network / locks)
        rec["main_thread"] = {"on_cpu_s": round(c["sched_on_cpu_s"], 3), "runq_wait_s": round(c["sched_runq_wait_s"], 3),
                              "blocked_s": round(c["import_wall_s"] - c["sched_on_cpu_s"] - c["sched_runq_wait_s"], 3)}
    rec["load"] = load_delta(l0, node_load())
    return rec


def classify(cpu_frac):
    if cpu_frac is None:
        return None
    if cpu_frac > 0.6:
        return "work (CPU > 60 % of wall)"
    if cpu_frac < 1 / 3:
        return "waiting (wall > 3x CPU)"
    return "mixed"


def run_env(pythonpath):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP")}
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONPATH=pythonpath)
    return env


def tree_size(p):
    n, b = 0, 0
    for d, _, fs in os.walk(p):
        for f in fs:
            try:
                st = os.lstat(os.path.join(d, f)); n += 1; b += st.st_size
            except OSError:
                pass
    return n, b


# ------------------------------------------------------------------------------------------------ B: copy the venv
def venv_info(venv, python):
    """the venv's base interpreter (pyvenv.cfg home + sys.base_prefix) and whether it sits on the same file system as the venv"""
    cfg = {}
    try:
        for l in open(os.path.join(venv, "pyvenv.cfg")):
            if "=" in l:
                k, v = l.split("=", 1); cfg[k.strip()] = v.strip()
    except OSError:
        pass
    r = subprocess.run([python, "-I", "-c", "import sys, json; print(json.dumps([sys.base_prefix, sys.prefix, sys.version]))"],
                       capture_output=True, text=True, timeout=600)
    base, prefix, ver = json.loads(r.stdout) if r.returncode == 0 else (None, None, None)
    rb = os.path.realpath(base) if base else None
    inside = bool(rb) and (rb + os.sep).startswith(os.path.realpath(venv) + os.sep)
    same_dev = bool(rb) and os.stat(rb).st_dev == os.stat(venv).st_dev
    return {"venv": venv, "pyvenv_cfg": cfg, "base_prefix": base, "base_real": rb, "prefix": prefix, "version": ver,
            "base_inside_venv": inside, "base_same_fs_as_venv": same_dev, "base_fs": fs_type(rb) if rb else None, "venv_fs": fs_type(venv),
            "copy_base": bool(rb) and not inside and (same_dev or (fs_type(rb) or "") in ("lustre", "nfs", "nfs4", "gpfs", "beegfs"))}


def fix_copy(dst_venv, old_base, new_base, old_venv):
    """re-point the copy at itself: pyvenv.cfg home (and executable / command if present) old base -> new base; every symlink
    in the venv copy whose absolute target lies under the old base or the old venv -> the same place in the copy. -> changes"""
    changes = []
    cfgp = os.path.join(dst_venv, "pyvenv.cfg")
    if os.path.exists(cfgp):
        txt = open(cfgp).read()
        new = txt
        if old_base and new_base:
            for ob in {old_base, os.path.realpath(old_base)}:
                new = new.replace(ob, new_base)
        if new != txt:
            open(cfgp, "w").write(new); changes.append(["pyvenv.cfg", "home -> copy"])
    for d, dirs, fs in os.walk(dst_venv):
        for n in dirs + fs:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                continue
            t = os.readlink(p)
            if not os.path.isabs(t):
                continue
            for ob, nb in ((old_base, new_base), (old_venv, dst_venv)):
                if not ob or not nb:
                    continue
                for o in {ob, os.path.realpath(ob)}:
                    if t == o or t.startswith(o + os.sep):
                        nt = nb + t[len(o):]
                        os.unlink(p); os.symlink(nt, p); changes.append([os.path.relpath(p, dst_venv), nt])
                        break
                else:
                    continue
                break
    return changes


def copy_tree(src, dst, timeout=None):
    t = time.time()
    try:
        r = subprocess.run(["cp", "-a", src, dst], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        r = subprocess.CompletedProcess([], 124, "", f"cp timed out after {timeout} s (partial copy)")
    s = time.time() - t
    n, b = tree_size(dst) if os.path.isdir(dst) else (0, 0)
    return {"src": src, "dst": dst, "rc": r.returncode, "s": round(s, 1), "files": n, "bytes": b,
            "mb_s": round(b / 1e6 / s, 1) if s > 0 else None, "err": r.stderr[-300:] or None}


# ------------------------------------------------------------------------------------------------ verdicts
def verdicts(rec):
    """predictions -> MET / NOT MET where this job can measure them (C is checked later by persist_check)"""
    v = {}
    a = [r for r in rec.get("A", {}).get("runs", []) if r.get("rc") == 0 and r.get("cpu_frac") is not None]
    if len(a) >= 2:
        med = statistics.median(r["cpu_frac"] for r in a)
        v["A_cpu_over_60pct_of_wall"] = {"value": round(med, 3), "verdict": "MET" if med > 0.6 else "NOT MET",
                                         "reading": classify(med), "basis": f"median cpu/wall of {len(a)} runs (run 1 may carry a cold penalty)"}
    else:
        v["A_cpu_over_60pct_of_wall"] = {"verdict": "NOT MEASURED", "why": "fewer than 2 successful runs"}
    b = rec.get("B", {})
    runs = [r for r in b.get("runs", []) if r.get("rc") == 0]
    used = b.get("copy_used")
    if not runs:
        v["B_first_le_30s"] = v["B_second_le_15s"] = {"verdict": "NOT MEASURED", "why": b.get("skipped") or "no successful import from the copy"}
    elif used is False:
        v["B_first_le_30s"] = v["B_second_le_15s"] = {"verdict": "NOT MEASURED", "why": "COPY NOT USED (torch imported from outside the copy)"}
    else:
        w = [r["wall_s"] for r in runs]
        v["B_first_le_30s"] = {"value": w[0], "verdict": "MET" if w[0] <= 30 else "NOT MET"}
        v["B_second_le_15s"] = {"value": w[1], "verdict": "MET" if w[1] <= 15 else "NOT MET"} if len(w) > 1 else {"verdict": "NOT MEASURED"}
        v["B_drop_rule_over_60s"] = {"value": max(w), "verdict": "COPY DROPPED for S1 and S2" if w[0] > 60 else "not triggered",
                                     "basis": "first import from the copy > 60 s"}
    v["C_scratch_file_outlives_job"] = {"verdict": "PENDING", "how": f"sbatch slurm/persist_check.sh {rec.get('job')} (>= 30 min after this job ends)"}
    return v


def summary_line(rec):
    v = rec.get("verdicts", {})
    parts = [f"job={rec.get('job')}"]
    for k in ("A_cpu_over_60pct_of_wall", "B_first_le_30s", "B_second_le_15s", "B_drop_rule_over_60s", "C_scratch_file_outlives_job"):
        if k in v:
            x = v[k]; parts.append(f"{k}={x.get('verdict')}" + (f"({x['value']})" if "value" in x else ""))
    a = rec.get("A", {}).get("runs", [])
    b = rec.get("B", {})
    parts.append("A_wall=" + "/".join(str(r.get("wall_s")) for r in a))
    parts.append("A_cpu=" + "/".join(str(r.get("cpu_s")) for r in a))
    if b.get("copy"):
        parts.append(f"copy_s={sum(c['s'] for c in b['copy'])}")
    parts.append("B_wall=" + "/".join(str(r.get("wall_s")) for r in b.get("runs", [])))
    return "FLOOR_PROBE " + " ".join(parts)


# ------------------------------------------------------------------------------------------------ run
def run(a):
    t_start = time.time()
    job = a.job or os.environ.get("SLURM_JOB_ID") or ""
    root = a.root or WSC.default_root()
    out = a.out or os.path.join(ROOT, "runs", "floor_probe", f"{job}.json")
    venv = os.path.abspath(a.venv)
    py = os.path.join(venv, "bin", "python")
    deadline = t_start + a.deadline_s
    left = lambda: deadline - time.time()  # noqa: E731
    rec = {"job": job, "host": socket.gethostname().split(".")[0], "boot_id": boot_id(), "t_start": round(t_start, 1),
           "t_start_utc": now_utc(t_start), "t_end": None, "t_end_utc": None, "deadline_s": a.deadline_s,
           "predictions_source": FABLE_FILE + " lines 18-21 (verbatim)", "predictions": PREDICTIONS,
           "scratch_root": root, "venv": venv, "python": py, "libs": LIBS, "orchestrator_python": sys.executable,
           "note": "CPU only, no ledger. The node page cache is NOT dropped (no root): run 1 = first in this job, not guaranteed cold.",
           "A": {"runs": []}, "B": {"runs": []}, "C": {}}
    write_atomic(out, rec)   # predictions are on disk before any measurement
    print("FLOOR_PROBE start", now_utc(), "job", job, "record", out, flush=True)
    print("FLOOR_PROBE predictions (Fable, verbatim):\n  " + "\n  ".join(PREDICTIONS), flush=True)
    vp_dir = own_path("venvprobe", job, root)
    ps_dir = own_path("persist", job, root)
    for p in (vp_dir, ps_dir):
        ok, why = safe_dir(p, root)
        if not ok:
            raise SystemExit(f"FLOOR_PROBE refused: {why}")
        if os.path.lexists(p):
            raise SystemExit(f"FLOOR_PROBE refused: {p} already exists (not ours to reuse)")
    try:
        # ---- C first: cheap, and it must exist even if the job is cut short later
        os.makedirs(ps_dir)
        h, t = hashlib.sha256(), time.time()
        with open(os.path.join(ps_dir, "blob"), "wb") as f:
            for _ in range(a.persist_mb):
                chunk = os.urandom(1 << 20); h.update(chunk); f.write(chunk)
            f.flush(); os.fsync(f.fileno())
        marker = {"probe_job": job, "blob_sha256": h.hexdigest(), "blob_bytes": a.persist_mb << 20, "written_utc": now_utc(),
                  "boot_id": rec["boot_id"], "host": rec["host"]}
        mtxt = json.dumps(marker, sort_keys=True)
        open(os.path.join(ps_dir, "marker"), "w").write(mtxt)
        rec["C"] = {"dir": ps_dir, **marker, "marker_sha256": hashlib.sha256(mtxt.encode()).hexdigest(), "write_s": round(time.time() - t, 1),
                    "left_behind": True}
        write_atomic(out, rec)
        print("FLOOR_PROBE C written", json.dumps(rec["C"]), flush=True)

        # ---- A: the shared-disk venv, 3x back to back
        env = run_env(ROOT)
        for i in range(a.repeats):
            if left() < 240:
                rec["A"]["skipped_after"] = i; break
            r = measure_import(py, ROOT, env, timeout=min(900, max(60, left() - 120)))
            r["run"] = i + 1; rec["A"]["runs"].append(r); write_atomic(out, rec)
            print("FLOOR_PROBE A run", i + 1, json.dumps({k: r.get(k) for k in ("wall_s", "cpu_s", "cpu_frac", "majflt", "nvcsw", "main_thread", "rc")}), flush=True)
        if rec["A"]["runs"]:
            rec["A"]["fs"] = {"venv": fs_type(venv), "project": fs_type(ROOT)}

        # ---- B: copy the venv (+ base interpreter if on the shared disk) to scratch, then the same import 3x from it
        info = venv_info(venv, py)
        rec["B"]["venv_info"] = info
        need = free = 0
        if left() >= a.min_copy_left_s:
            need = tree_size(venv)[1] + (tree_size(info["base_real"])[1] if info["copy_base"] else 0)
            free = shutil.disk_usage(root if os.path.isdir(root) else os.path.dirname(root)).free
            rec["B"]["need_bytes"], rec["B"]["free_bytes"] = need, free
        if left() < a.min_copy_left_s:
            rec["B"]["skipped"] = f"time: {int(left())} s left < {a.min_copy_left_s} s"
        elif free < need + 50e9:
            rec["B"]["skipped"] = f"space: {free/1e9:.1f} GB free < copy {need/1e9:.1f} GB + 50 GB kept for other jobs"
        elif not info["base_prefix"]:
            rec["B"]["skipped"] = "could not ask the venv for sys.base_prefix"
        else:
            os.makedirs(vp_dir)
            dst_venv, dst_base = os.path.join(vp_dir, "venv"), os.path.join(vp_dir, "base")
            rec["B"]["dir"] = vp_dir
            rec["B"]["copy"] = [copy_tree(venv, dst_venv, timeout=max(60, left() - 300))]
            if info["copy_base"] and rec["B"]["copy"][0]["rc"] == 0:
                rec["B"]["copy"].append(copy_tree(info["base_real"], dst_base, timeout=max(60, left() - 240)))
                rec["B"]["base_copied"] = True
            else:
                rec["B"]["base_copied"] = False
                rec["B"]["base_not_copied_why"] = ("inside the venv" if info["base_inside_venv"] else
                                                   f"on another, local file system ({info['base_fs']}): not the shared disk")
            rec["B"]["fixups"] = fix_copy(dst_venv, info["base_prefix"] if info["copy_base"] else None,
                                          dst_base if info["copy_base"] else None, venv)
            write_atomic(out, rec)
            print("FLOOR_PROBE B copy", json.dumps(rec["B"]["copy"]), "fixups", len(rec["B"]["fixups"]), flush=True)
            if all(c["rc"] == 0 for c in rec["B"]["copy"]):
                cpy = os.path.join(dst_venv, "bin", "python")
                prefixes = [dst_venv] + ([dst_base] if info["copy_base"] else [])
                for i in range(a.repeats):
                    if left() < 120:
                        rec["B"]["skipped_after"] = i; break
                    r = measure_import(cpy, ROOT, env, prefixes=prefixes + [ROOT], timeout=min(900, max(60, left() - 90)))
                    r["run"] = i + 1; rec["B"]["runs"].append(r); write_atomic(out, rec)
                    print("FLOOR_PROBE B run", i + 1, json.dumps({k: r.get(k) for k in ("wall_s", "cpu_s", "cpu_frac", "majflt", "rc")}),
                          "torch", (r.get("child") or {}).get("torch_file"), "base", (r.get("child") or {}).get("base_prefix"), flush=True)
                ok_runs = [r for r in rec["B"]["runs"] if r.get("child")]
                if ok_runs:
                    c = ok_runs[0]["child"]
                    rec["B"]["torch_file"], rec["B"]["base_prefix"] = c.get("torch_file"), c.get("base_prefix")
                    rec["B"]["copy_used"] = bool(c.get("torch_file")) and os.path.realpath(c["torch_file"]).startswith(os.path.realpath(vp_dir) + os.sep)
                    rec["B"]["base_used"] = bool(c.get("base_prefix")) and os.path.realpath(c["base_prefix"]).startswith(os.path.realpath(vp_dir) + os.sep)
            else:
                rec["B"]["skipped"] = "copy failed (see copy[].err)"
    finally:
        for p_ in list(_CHILD_PROC):
            p_.kill()
        if os.path.lexists(vp_dir):
            rc, msg = rm_dir(vp_dir, root)
            rec["B"]["removed"] = msg
            print(msg, flush=True)
        rec["t_end"] = round(time.time(), 1); rec["t_end_utc"] = now_utc(rec["t_end"])
        rec["stop"] = f"signal {_STOP[0]}" if _STOP else "done"
        rec["verdicts"] = verdicts(rec)
        rec["summary"] = summary_line(rec)
        write_atomic(out, rec)
        print(rec["summary"], flush=True)
        print("FLOOR_PROBE C left behind:", ps_dir, "-> check later: sbatch slurm/persist_check.sh", job, flush=True)
    return rec


# ------------------------------------------------------------------------------------------------ C: the later check
def sacct_end(job):
    try:
        r = subprocess.run(["sacct", "-n", "-X", "-P", "-j", str(job), "-o", "End"], capture_output=True, text=True, timeout=60)
        e = (r.stdout.strip().splitlines() or [""])[0].strip()
        return time.mktime(time.strptime(e, "%Y-%m-%dT%H:%M:%S")) if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", e) else None
    except Exception:  # noqa: BLE001
        return None


def persist_check(probe_job, root=None, rec_path=None, min_wait_min=30.0, now_fn=time.time, sleep_fn=time.sleep, end_fn=sacct_end, max_sleep_s=1800):
    root = root or WSC.default_root()
    rec_path = rec_path or os.path.join(ROOT, "runs", "floor_probe", f"{probe_job}.json")
    d = own_path("persist", probe_job, root)
    res = {"probe_job": str(probe_job), "check_job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname().split(".")[0],
           "boot_id": boot_id(), "dir": d}
    ok, why = safe_dir(d, root)
    if not ok:
        res.update(verdict="REFUSED", why=why); return res
    probe = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
    exp = probe.get("C") or {}
    t_end = probe.get("t_end") or end_fn(probe_job) or (os.path.getmtime(rec_path) if os.path.exists(rec_path) else None)
    res["probe_end"] = t_end; res["probe_end_from"] = "record t_end" if probe.get("t_end") else "sacct End / record mtime"
    if t_end is None:
        res.update(verdict="NOT CHECKED", why="probe end time unknown (no record, no sacct)"); return res
    wait = t_end + min_wait_min * 60 + 30 - now_fn()
    if wait > max_sleep_s:
        res.update(verdict="TOO EARLY", why=f"{wait:.0f} s still to wait > {max_sleep_s} s; folder left as is"); return res
    if wait > 0:
        print(f"FLOOR_PERSIST waiting {wait:.0f} s (>= {min_wait_min} min after the probe ended)", flush=True)
        sleep_fn(wait)
    res["checked_utc"] = now_utc(now_fn()); res["min_after_probe_end"] = round((now_fn() - t_end) / 60, 1)
    res["same_boot"] = (res["boot_id"] == exp.get("boot_id")) if exp.get("boot_id") and res["boot_id"] else None
    res["same_host"] = (res["host"] == exp.get("host")) if exp.get("host") else None
    mk, bl = os.path.join(d, "marker"), os.path.join(d, "blob")
    if not os.path.isdir(d):
        res.update(verdict="LOST", why="folder gone")
    elif not os.path.exists(mk) or not os.path.exists(bl):
        res.update(verdict="LOST", why=f"missing: {[n for n in ('marker', 'blob') if not os.path.exists(os.path.join(d, n))]}")
    else:
        mtxt = open(mk).read()
        m = json.loads(mtxt)
        h = hashlib.sha256()
        with open(bl, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        res["marker_sha_ok"] = (hashlib.sha256(mtxt.encode()).hexdigest() == exp.get("marker_sha256")) if exp else None
        res["blob_sha_ok"] = h.hexdigest() == m.get("blob_sha256") and (h.hexdigest() == exp.get("blob_sha256") if exp else True)
        res.update(verdict="KEPT" if res["blob_sha_ok"] and res["marker_sha_ok"] is not False else "LOST",
                   why=None if res["blob_sha_ok"] else "blob sha differs")
    rc, msg = rm_dir(d, root)
    res["removed"] = msg
    leftover = own_path("venvprobe", probe_job, root)
    res["venvprobe_leftover"] = os.path.lexists(leftover)
    if res["venvprobe_leftover"]:
        res["venvprobe_leftover_rm"] = f"python scripts/floor_probe.py rm {leftover}"
    return res


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    fails = []

    def check(name, cond, info=None):
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {info}"), flush=True)
        if not cond:
            fails.append(name)

    fp = os.path.join(ROOT, FABLE_FILE)
    if os.path.exists(fp):
        txt = open(fp).read().splitlines()
        check("predictions are Fable's lines 18-21 verbatim", txt[17:21] == PREDICTIONS, [l[:60] for l in txt[17:21]])
    else:
        print("skip predictions check: council file absent", flush=True)
    with tempfile.TemporaryDirectory() as td:
        root = os.path.realpath(td)
        os.makedirs(f"{root}/reds-v1"); os.makedirs(f"{root}/ring-x"); os.makedirs(f"{root}/3653412"); os.makedirs(f"{root}/mrv_stage_5")
        os.symlink(f"{root}/reds-v1", f"{root}/mrv_persist_7")
        check("folder rules: own names accepted", safe_dir(f"{root}/mrv_venvprobe_12", root)[0] and safe_dir(f"{root}/mrv_persist_12", root)[0])
        bad = [f"{root}/reds-v1", f"{root}/ring-x", f"{root}/3653412", f"{root}/mrv_stage_5", root, f"{root}/mrv_persist_*", f"{root}/mrv_persist_7",
               f"{root}/x/mrv_persist_1", f"{root}/mrv_persist_1/..", "mrv_persist_1", f"{root}/mrv_persist_s1", f"{root}/mrv_venvprobe_1 "]
        check("folder rules: everything else refused (other work, parent, wildcard, symlink, nested, relative, bad names)",
              not any(safe_dir(p, root)[0] for p in bad), [p for p in bad if safe_dir(p, root)[0]])
        check("rm refuses other folders and leaves them", rm_dir(f"{root}/reds-v1", root)[0] == 2 and os.path.isdir(f"{root}/reds-v1")
              and rm_dir(f"{root}/mrv_persist_7", root)[0] == 2 and os.path.isdir(f"{root}/reds-v1"))
        try:
            own_path("persist", "12;rm", root); check("own_path refuses a non-digit job", False)
        except SystemExit:
            check("own_path refuses a non-digit job", True)
        # B fix-ups on a fake uv layout: venv/bin/python -> <base>/bin/python3.11 (absolute), pyvenv.cfg home = <base>/bin
        ob, ov = f"{root}/uvpy", f"{root}/proj/.venv"
        os.makedirs(f"{ob}/bin"); open(f"{ob}/bin/python3.11", "w").write("x")
        os.makedirs(f"{ov}/bin"); os.makedirs(f"{ov}/lib/python3.11/site-packages")
        os.symlink(f"{ob}/bin/python3.11", f"{ov}/bin/python"); os.symlink("python", f"{ov}/bin/python3")
        os.symlink(f"{ov}/lib", f"{ov}/lib64")
        open(f"{ov}/pyvenv.cfg", "w").write(f"home = {ob}/bin\nimplementation = CPython\nversion_info = 3.11.9\n")
        dst = f"{root}/mrv_venvprobe_9"; os.makedirs(dst)
        c1, c2 = copy_tree(ov, f"{dst}/venv"), copy_tree(ob, f"{dst}/base")
        ch = fix_copy(f"{dst}/venv", ob, f"{dst}/base", ov)
        check("B copy: cp -a keeps symlinks; pyvenv.cfg home and absolute links re-pointed into the copy; relative links untouched",
              c1["rc"] == 0 and c2["rc"] == 0 and open(f"{dst}/venv/pyvenv.cfg").read().startswith(f"home = {dst}/base/bin\n")
              and os.readlink(f"{dst}/venv/bin/python") == f"{dst}/base/bin/python3.11" and os.readlink(f"{dst}/venv/bin/python3") == "python"
              and os.readlink(f"{dst}/venv/lib64") == f"{dst}/venv/lib" and len(ch) == 3
              and os.readlink(f"{ov}/bin/python") == f"{ob}/bin/python3.11" and f"home = {ob}/bin" in open(f"{ov}/pyvenv.cfg").read(), ch)
        check("B copy removed by the rules", rm_dir(dst, root) == (0, f"FLOOR_RM {dst}: removed") and not os.path.exists(dst))
        # A measurement with the real local interpreter (stdlib import; /proc counters are absent off Linux)
        r = measure_import(sys.executable, root, run_env(ROOT), prefixes=[root], code="import json, decimal", timeout=120)
        check("A measure: fresh process, wall + CPU (wait4 rusage of the exact child) + child record + importtime parsed",
              r["rc"] == 0 and r["wall_s"] > 0 and r.get("cpu_s") is not None and 0 < r["cpu_frac"] < 5 and r["child"]["import_wall_s"] >= 0
              and r["importtime"]["modules"] > 0 and "modules_outside" in r["child"], {k: r.get(k) for k in ("rc", "wall_s", "cpu_s", "error")})
        check("classify: >60 % work, <1/3 waiting, else mixed", classify(0.7) == "work (CPU > 60 % of wall)" and classify(0.2) == "waiting (wall > 3x CPU)"
              and classify(0.5) == "mixed" and classify(None) is None)
        # verdicts
        rk = {"job": "5", "A": {"runs": [{"rc": 0, "cpu_frac": 0.3, "wall_s": 600, "cpu_s": 180}, {"rc": 0, "cpu_frac": 0.8, "wall_s": 100, "cpu_s": 80},
                                         {"rc": 0, "cpu_frac": 0.75, "wall_s": 95, "cpu_s": 71}]},
              "B": {"copy_used": True, "copy": [{"s": 200.0}], "runs": [{"rc": 0, "wall_s": 25.0}, {"rc": 0, "wall_s": 16.0}, {"rc": 0, "wall_s": 14.0}]}}
        v = verdicts(rk)
        check("verdicts: A on the median (0.75 -> MET), B first 25 s MET, second 16 s NOT MET, drop rule not triggered, C pending",
              v["A_cpu_over_60pct_of_wall"]["verdict"] == "MET" and v["A_cpu_over_60pct_of_wall"]["value"] == 0.75 and v["B_first_le_30s"]["verdict"] == "MET"
              and v["B_second_le_15s"]["verdict"] == "NOT MET" and v["B_drop_rule_over_60s"]["verdict"] == "not triggered"
              and v["C_scratch_file_outlives_job"]["verdict"] == "PENDING", v)
        rk["B"].update(copy_used=False)
        v2 = verdicts(rk); rk["B"].update(copy_used=True, runs=[{"rc": 0, "wall_s": 75.0}])
        v3 = verdicts(rk)
        check("verdicts: copy not used -> B NOT MEASURED; first import 75 s -> NOT MET and the drop rule fires",
              v2["B_first_le_30s"]["verdict"] == "NOT MEASURED" and v3["B_first_le_30s"]["verdict"] == "NOT MET"
              and v3["B_drop_rule_over_60s"]["verdict"].startswith("COPY DROPPED") and v3["B_second_le_15s"]["verdict"] == "NOT MEASURED")
        rk["verdicts"] = v
        check("summary line", summary_line(rk).startswith("FLOOR_PROBE job=5 A_cpu_over_60pct_of_wall=MET(0.75) B_first_le_30s=MET(25.0)"), summary_line(rk))
        # full run with a fake venv whose python is this interpreter (no torch: import of LIBS is swapped for stdlib)
        fv = f"{root}/fakevenv"; os.makedirs(f"{fv}/bin"); os.symlink(sys.executable, f"{fv}/bin/python")
        global LIBS
        old_libs, LIBS = LIBS, "import json"
        try:
            ns = argparse.Namespace(job="4242", root=root, out=f"{root}/rec/4242.json", venv=fv, repeats=2, persist_mb=2, deadline_s=600, min_copy_left_s=10**6)
            with open(os.devnull, "w") as dn:
                so = sys.stdout; sys.stdout = dn
                try:
                    rec = run(ns)
                finally:
                    sys.stdout = so
        finally:
            LIBS = old_libs
        kept = sorted(os.listdir(root))
        check("run: record has the predictions, A ran 2x, C left behind, the venv probe folder removed, other folders untouched",
              rec["predictions"] == PREDICTIONS and len(rec["A"]["runs"]) == 2 and os.path.isdir(f"{root}/mrv_persist_4242")
              and not os.path.exists(f"{root}/mrv_venvprobe_4242") and {"reds-v1", "ring-x", "3653412", "mrv_stage_5"} <= set(kept)
              and json.load(open(ns.out))["summary"].startswith("FLOOR_PROBE job=4242") and rec["B"]["skipped"].startswith("time:")
              and rec["verdicts"]["A_cpu_over_60pct_of_wall"]["verdict"] in ("MET", "NOT MET"), (kept, rec.get("B", {}).get("skipped")))
        # C later check: too early -> waits (fake clock); kept -> KEPT + removed; tampered -> LOST + removed; missing -> LOST
        clock = [rec["t_end"] + 60]
        res = persist_check("4242", root, ns.out, now_fn=lambda: clock[0], sleep_fn=lambda s: clock.__setitem__(0, clock[0] + s))
        check("persist_check: waits until >= 30 min after the probe ended, finds the same sha (KEPT), removes exactly that folder",
              res["verdict"] == "KEPT" and res["min_after_probe_end"] >= 30 and not os.path.exists(f"{root}/mrv_persist_4242")
              and os.path.isdir(f"{root}/reds-v1") and res["removed"].endswith("removed"), res)
        os.makedirs(f"{root}/mrv_persist_4242"); open(f"{root}/mrv_persist_4242/marker", "w").write(json.dumps({"blob_sha256": "0" * 64}))
        open(f"{root}/mrv_persist_4242/blob", "wb").write(b"y")
        res2 = persist_check("4242", root, ns.out, now_fn=lambda: rec["t_end"] + 3600, sleep_fn=lambda s: None)
        res3 = persist_check("4242", root, ns.out, now_fn=lambda: rec["t_end"] + 3600, sleep_fn=lambda s: None)
        res4 = persist_check("4242", root, ns.out, now_fn=lambda: rec["t_end"] - 7200, sleep_fn=lambda s: None)
        check("persist_check: changed blob -> LOST (and removed); folder gone -> LOST; far too early -> TOO EARLY, nothing touched",
              res2["verdict"] == "LOST" and res3["verdict"] == "LOST" and res3["why"] == "folder gone" and res4["verdict"] == "TOO EARLY", (res2, res3, res4))
        check("persist_check refuses a non-digit job", _raises(lambda: persist_check("../reds-v1", root, ns.out)))
    print(f"FLOOR_PROBE_SELFTEST FAILS={len(fails)}", flush=True)
    return 1 if fails else 0


def _raises(fn):
    try:
        fn()
    except SystemExit:
        return True
    return False


def main(argv=None):
    p = argparse.ArgumentParser(prog="scripts/floor_probe.py")
    p.add_argument("cmd", choices=["run", "persist_check", "rm", "selftest"])
    p.add_argument("arg", nargs="?", default="")
    p.add_argument("--job", default=""); p.add_argument("--root", default=""); p.add_argument("--out", default="")
    p.add_argument("--venv", default=os.path.join(ROOT, ".venv"))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--persist_mb", type=int, default=1024)
    p.add_argument("--deadline_s", type=float, default=2220.0, help="stop starting new measurements this long after start (Slurm limit 40 min - 3)")
    p.add_argument("--min_copy_left_s", type=float, default=900.0, help="start the venv copy only with this much time left")
    p.add_argument("--probe_job", default=""); p.add_argument("--min_wait_min", type=float, default=30.0)
    a = p.parse_args(argv)
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "rm":
        rc, msg = rm_dir(a.arg, a.root or WSC.default_root()); print(msg, flush=True); return rc
    if a.cmd == "persist_check":
        if not a.probe_job:
            p.error("--probe_job J")
        res = persist_check(a.probe_job, a.root or None, min_wait_min=a.min_wait_min)
        out = os.path.join(ROOT, "runs", "floor_probe", f"{a.probe_job}_persist.json")
        write_atomic(out, res)
        print("FLOOR_PERSIST", res.get("verdict"), json.dumps(res, default=str), "record", out, flush=True)
        return {"KEPT": 0, "LOST": 0}.get(res.get("verdict"), 3)
    if not (a.job or os.environ.get("SLURM_JOB_ID")):
        p.error("run needs --job or SLURM_JOB_ID")

    def _sig(n, f):
        _STOP.append(n)
        raise SystemExit(f"FLOOR_PROBE stopped by signal {n}")
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(s, _sig)
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
