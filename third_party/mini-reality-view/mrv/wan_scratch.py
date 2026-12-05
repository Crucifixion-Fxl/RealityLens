"""Node-local /disk/scratch staging for the S1 jobs (council/shm-r1-fable.md, signed by Fable as reviewer of record): this account's
/dev/shm on saxa is wiped every few minutes, so every stage folder moves to /disk/scratch/<user>. NEW file; the frozen trainer and
mrv/wan_stage.py are unchanged (their staging code is called, not copied).
  C1 one folder per job:  /disk/scratch/<user>/mrv_stage_<job id>   (production: the fixed /disk/scratch/<user>/mrv_stage_s1)
  C2 rm removes ONLY a path whose parent is exactly the scratch root and whose name is mrv_stage_<digits> / mrv_stage_s1 /
     mrv_probe_<digits>: never a wildcard, never the parent, never a symlink, never another name (the sibling project's live dataset
     /disk/scratch/<user>/reds-v1 sits in the same folder). sweep removes leftovers mrv_stage_<digits> only, and only when that job
     id is NOT in squeue (and squeue answered); it never touches mrv_stage_s1.
  C3 free: >= 150 GB free on /disk/scratch (bytes already in the job's own reusable folder count as free), else exit 2.
  C5 report: `ls -d <stage>/wan` + the STAGED.json receipt; cold: a leg's own log.jsonl startup record says the stage was cold.
  C7 stage: one process stages the production file set (or only the Wan folder) with the frozen stage_plan + stage_reuse and
     records MB/s, re-hash seconds, memory (cgroup peak, file / anon / shmem / dirty split, OOM kills), disk space.
  python -m mrv.wan_scratch path <job> | rm <path> | sweep [--keep <job>] | free [--min_gb 150] [--reuse <path>]
                            | report <path> | cold <run dir> | stage --manifest M --stage P --out J [--wan_only] | rehearsal_verdict ...
"""
import argparse, getpass, json, os, re, shutil, subprocess, sys, time

MIN_FREE_GB = 150.0
RM_NAME = re.compile(r"mrv_stage_([0-9]+|s1)|mrv_probe_[0-9]+")
SWEEP_NAME = re.compile(r"mrv_stage_([0-9]+)")
GLOB_CHARS = set("*?[]{}~$`\\\n")


def user():
    return os.environ.get("USER") or getpass.getuser()


def default_root():
    return os.environ.get("MRV_SCRATCH_ROOT") or f"/disk/scratch/{user()}"


def stage_path(job, root=None):
    return os.path.join(root or default_root(), f"mrv_stage_{job}")


def safe_path(p, root):
    """C2 -> (ok, why): p is exactly <root>/<allowed name>, written literally (no wildcard / relative parts), not a symlink"""
    if not isinstance(p, str) or not p:
        return False, "empty path"
    if set(p) & GLOB_CHARS:
        return False, f"{p!r}: wildcard / shell characters"
    if not os.path.isabs(root) or os.path.normpath(root) != root or root == "/":
        return False, f"scratch root {root!r} is not an absolute normal path"
    if not os.path.isabs(p) or os.path.normpath(p) != p:
        return False, f"{p!r}: not an absolute normal path"
    if os.path.dirname(p) != root:
        return False, f"{p!r}: not directly inside {root} (the parent and other folders are never removed)"
    if not RM_NAME.fullmatch(os.path.basename(p)):
        return False, f"{p!r}: name is not mrv_stage_<job> / mrv_stage_s1 / mrv_probe_<job>"
    if os.path.islink(p):
        return False, f"{p!r} is a symlink"
    if os.path.exists(p) and os.path.realpath(p) != os.path.join(os.path.realpath(root), os.path.basename(p)):
        return False, f"{p!r} resolves elsewhere ({os.path.realpath(p)})"
    return True, "ok"


def rm(p, root=None):
    """-> (rc, msg): 0 removed / absent, 2 refused (nothing touched)"""
    root = root or default_root()
    ok, why = safe_path(p, root)
    if not ok:
        return 2, f"SCRATCH_RM REFUSED: {why}"
    if not os.path.lexists(p):
        return 0, f"SCRATCH_RM {p}: absent"
    shutil.rmtree(p)
    return 0, f"SCRATCH_RM {p}: removed"


def squeue_ids(run=subprocess.run):
    """job ids of this account still in squeue (array ids both ways), or None when squeue did not answer (then nothing is swept)"""
    try:
        r = run(["squeue", "-h", "-u", user(), "-o", "%A %i"], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return None
    ids = set()
    for tok in r.stdout.split():
        ids.add(tok.split("_")[0])
        ids.add(tok)
    return ids


def sweep(root=None, ids=None, keep=()):
    """leftovers of killed jobs: mrv_stage_<digits> whose job id is absent from squeue -> removed (each by rm); -> [(path, msg)]"""
    root = root or default_root()
    if ids is None:
        return [(None, "SCRATCH_SWEEP skipped: squeue did not answer")]
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        m = SWEEP_NAME.fullmatch(name)
        if not m or m.group(1) in ids or m.group(1) in {str(k) for k in keep}:
            continue
        p = os.path.join(root, name)
        out.append((p, rm(p, root)[1]))
    return out


def tree_bytes(p):
    n = 0
    for d, _, fs in os.walk(p):
        for f in fs:
            try:
                n += os.lstat(os.path.join(d, f)).st_blocks * 512
            except OSError:
                pass
    return n


def free_check(root=None, min_gb=MIN_FREE_GB, reuse="", usage=shutil.disk_usage):
    """C3 -> (ok, record): free bytes on the scratch file system (+ bytes in the job's own reusable folder) >= min_gb"""
    root = root or default_root()
    probe = root if os.path.isdir(root) else os.path.dirname(root)
    try:
        u = usage(probe)
    except OSError as e:
        return False, {"root": root, "error": str(e)}
    re_b = tree_bytes(reuse) if reuse and safe_path(reuse, root)[0] and os.path.isdir(reuse) else 0
    avail = u.free + re_b
    rec = {"root": root, "free_gb": round(u.free / 1e9, 1), "reusable_gb": round(re_b / 1e9, 1), "total_gb": round(u.total / 1e9, 1),
           "min_gb": min_gb, "ok": avail >= min_gb * 1e9}
    return rec["ok"], rec


def receipt(p):
    f = os.path.join(p, "STAGED.json")
    if not os.path.exists(f):
        return None
    try:
        r = json.load(open(f))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    return {"job": r.get("job"), "manifest_sha": r.get("manifest_sha"), "files": len(r.get("files") or {})}


def report(p):
    """C5: the stage folder, its wan sub-folder and the receipt, printed after every process"""
    return {"stage": p, "exists": os.path.isdir(p), "wan": os.path.isdir(os.path.join(p, "wan")), "receipt": receipt(p)}


def leg_cold(run_dir):
    """the stage state THIS leg's trainer process saw: the last startup record of <run_dir>/log.jsonl -> True / False / None (none)"""
    f = os.path.join(run_dir, "log.jsonl")
    last = None
    if os.path.exists(f):
        for line in open(f):
            line = line.strip()
            if line.startswith("{"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r.get("startup"), dict) and "stage_cold" in r["startup"]:
                    last = bool(r["startup"]["stage_cold"])
    return last


# ------------------------------------------------------------------------------------------------------- C7 staging
def mem_split():
    """job cgroup: peak, current, memory.stat file / anon / shmem / file_dirty / file_writeback, OOM kills (v2)"""
    from mrv import wan_stage as WS
    ver, d = WS.job_cgroup_dir()
    rec = {"version": ver, "dir": d}
    if not d:
        return rec
    if ver == "v2":
        rec["peak"] = WS._read_int(os.path.join(d, "memory.peak")); rec["current"] = WS._read_int(os.path.join(d, "memory.current"))
        try:
            st = dict(l.split() for l in open(os.path.join(d, "memory.stat")) if len(l.split()) == 2)
            rec.update({k: int(st[k]) for k in ("file", "anon", "shmem", "file_dirty", "file_writeback") if k in st})
        except OSError:
            pass
        try:
            ev = dict(l.split() for l in open(os.path.join(d, "memory.events")) if len(l.split()) == 2)
            rec["oom_kill"] = int(ev.get("oom_kill", 0)); rec["oom"] = int(ev.get("oom", 0))
        except OSError:
            pass
    else:
        rec["peak"] = WS._read_int(os.path.join(d, "memory.max_usage_in_bytes")); rec["current"] = WS._read_int(os.path.join(d, "memory.usage_in_bytes"))
        try:
            st = dict(l.split() for l in open(os.path.join(d, "memory.stat")) if len(l.split()) == 2)
            rec.update(file=int(st.get("total_cache", 0)), anon=int(st.get("total_rss", 0)), shmem=int(st.get("total_shmem", 0)),
                       file_dirty=int(st.get("total_dirty", 0)))
        except OSError:
            pass
        rec["oom_kill"] = WS._read_int(os.path.join(d, "memory.failcnt"))
    return rec


def stage(manifest, stage_dir, wan_only=False, streams=8, root=None):
    """stage the production file set (train + dev drives, tokens, Wan) or only the Wan folder into stage_dir with the FROZEN
    mrv.wan_stage.stage_plan + stage_reuse (receipt bound to SLURM_JOB_ID, every reused file re-hashed) -> record"""
    from mrv import wan_stage as WS
    root = root or default_root()
    ok, why = safe_path(stage_dir, root)
    if not ok:
        raise SystemExit(f"STAGE refused: {why}")
    man, msha = WS.load_manifest(manifest)
    drives = [] if wan_only else sorted((man.get("split") or {}).get("train") or []) + sorted((man.get("split") or {}).get("dev") or [])
    os.makedirs(stage_dir, exist_ok=True)
    jobs, layout = WS.stage_plan(man, drives, man["roots"], stage_dir, bool(man.get("use_tokens", True)), include_wan=True)
    du0 = shutil.disk_usage(stage_dir)
    t0 = time.time()
    rec = WS.stage_reuse(jobs, os.path.join(stage_dir, "STAGED.json"), os.environ.get("SLURM_JOB_ID"), msha, streams, log=lambda m: print(m, flush=True))
    du1 = shutil.disk_usage(stage_dir)
    rec.update(stage=stage_dir, wan_only=wan_only, drives=len(drives), total_files=len(jobs), total_bytes=sum(j[3] for j in jobs),
               wall_s=round(time.time() - t0, 1), manifest_sha=msha, job=os.environ.get("SLURM_JOB_ID"), pid=os.getpid(),
               df_before_free_gb=round(du0.free / 1e9, 1), df_after_free_gb=round(du1.free / 1e9, 1), mem=mem_split(),
               mem_request=WS.slurm_requested_bytes(), wan_dir=layout["wan"])
    return rec


def rehearsal_verdict(p1, p2, request=None, min_mb_s=55.0, max_rehash_s=300.0, sample=None):
    """C7 pass lines (Fable, signed): process 1 cold at >= 55 MB/s with every hash equal; process 2 reused every file (0 re-copied,
    cold false) and re-hashed in <= 5 min; no OOM kill; cgroup peak <= the request"""
    req = request or p2.get("mem_request") or p1.get("mem_request")
    peak = max([x for x in ((p1.get("mem") or {}).get("peak"), (p2.get("mem") or {}).get("peak"),
                            (sample or {}).get("peak"), (sample or {}).get("max_current")) if x is not None], default=None)
    oom = max([x for x in ((p1.get("mem") or {}).get("oom_kill"), (p2.get("mem") or {}).get("oom_kill")) if x is not None], default=None)
    lines = {
        "p1_cold_all_hashes_equal": bool(p1.get("cold")) and bool(p1.get("hash_equals_manifest")) and p1.get("files") == p1.get("total_files"),
        "p1_mb_s_ge_55": (p1.get("mb_s") or 0) >= min_mb_s,
        "p2_all_reused_none_recopied": p2.get("reused_files") == p2.get("total_files") and p2.get("recopied_after_rehash") == 0
                                       and p2.get("files") == 0 and p2.get("cold") is False,
        "p2_rehash_le_5min": p2.get("rehash_s") is not None and p2["rehash_s"] <= max_rehash_s,
        "no_oom": oom == 0,
        "peak_le_request": peak is not None and req is not None and peak <= req,
    }
    return all(lines.values()), {"lines": lines, "peak": peak, "request": req, "oom_kill": oom, "mb_s": p1.get("mb_s"), "rehash_s": p2.get("rehash_s")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mrv.wan_scratch")
    ap.add_argument("cmd", choices=["path", "rm", "sweep", "free", "report", "cold", "stage", "rehearsal_verdict"])
    ap.add_argument("arg", nargs="?", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--min_gb", type=float, default=MIN_FREE_GB)
    ap.add_argument("--reuse", default="")
    ap.add_argument("--keep", action="append", default=[])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--wan_only", action="store_true")
    ap.add_argument("--p1", default=""); ap.add_argument("--p2", default=""); ap.add_argument("--sample", default="")
    a = ap.parse_args(argv)
    root = a.root or default_root()
    if a.cmd == "path":
        print(stage_path(a.arg, root)); return 0
    if a.cmd == "rm":
        rc, msg = rm(a.arg, root); print(msg, flush=True); return rc
    if a.cmd == "sweep":
        for p, msg in sweep(root, squeue_ids(), keep=a.keep + ([os.environ["SLURM_JOB_ID"]] if os.environ.get("SLURM_JOB_ID") else [])):
            print(msg, flush=True)
        return 0
    if a.cmd == "free":
        ok, rec = free_check(root, a.min_gb, a.reuse)
        print("SCRATCH_FREE", "PASS" if ok else "FAIL", json.dumps(rec), flush=True)
        return 0 if ok else 2
    if a.cmd == "report":
        print("STAGE_REPORT", json.dumps(report(a.arg)), flush=True); return 0
    if a.cmd == "cold":
        c = leg_cold(a.arg)
        print("STAGE_COLD", json.dumps({"run": a.arg, "cold": c}), flush=True)
        return 0 if c is False else (4 if c else 3)   # 0 warm (reused), 4 cold, 3 no startup record
    if a.cmd == "stage":
        rec = stage(a.manifest, a.stage, a.wan_only, root=root)
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(rec, open(a.out, "w"), indent=1, default=str)
        print("STAGE_DONE", json.dumps(rec, default=str)[:3000], flush=True)
        return 0 if rec.get("hash_equals_manifest") else 5
    if a.cmd == "rehearsal_verdict":
        smp = json.load(open(a.sample)) if a.sample and os.path.exists(a.sample) else None
        ok, rec = rehearsal_verdict(json.load(open(a.p1)), json.load(open(a.p2)), sample=smp)
        if a.out:
            json.dump({"pass": ok, **rec}, open(a.out, "w"), indent=1, default=str)
        print("STAGE_REHEARSAL", "PASS" if ok else "FAIL", json.dumps(rec, default=str), flush=True)
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
