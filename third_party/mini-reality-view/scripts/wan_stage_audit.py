"""Off-ledger CPU hash audit of the production stage on /disk/scratch (council/resume-r2-fable.md (3)(iii); shm-r1 residual risk:
the copy hash covers the bytes READ from Lustre, what sits on disk is first hashed by the next process, and production is one long
process). NEW file. Started by slurm/wan_stage_audit.sh as soon as the train job starts (sbatch -d after:<train job>):
  1 wait until <run_dir>/log.jsonl shows the train job's first 32-update block done: the frozen trainer logs a startup record
    (with the job id) after its first update, then updates 1, 100, 200, ... (`(step + 1) % 100 == 0 or step == start`), so the
    trigger is the first record of THIS job at >= start + 32 updates, i.e. its update-100 record (~4.5 min after update 1 at
    2.74 s / update). If the train job leaves squeue first -> exit 3 (nothing audited; recorded).
  2 the stage receipt <stage>/STAGED.json must be this train job's (job id, manifest sha) and list only files of the production
    plan (mrv.wan_stage.stage_plan, 144 train + 6 dev drives + Wan) with the manifest's sha256;
  3 every listed file is re-hashed on disk (mrv.wan_stage.rehash_files, 8 streams) against the manifest.
Any mismatch / missing file / foreign receipt -> scancel the train job (unless --no_scancel) and exit 5. Record -> --out.
  python scripts/wan_stage_audit.py --train_job <id> --stage /disk/scratch/$USER/mrv_stage_s1 --out runs/wan_s1_audit_<id>.json
"""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def block_done(log_path, job, block=32):
    """-> (done, info): THIS job's records after its startup record reach >= start + block updates"""
    recs = []
    if os.path.exists(log_path):
        for line in open(log_path):
            line = line.strip()
            if line.startswith("{"):
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    idx = max((i for i, r in enumerate(recs) if isinstance(r.get("startup"), dict) and str(r["startup"].get("job")) == str(job)), default=None)
    if idx is None:
        return False, {"startup_seen": False}
    ups = [r["update"] for r in recs[idx + 1:] if isinstance(r.get("update"), int)]
    if not ups:
        return False, {"startup_seen": True, "updates": []}
    start = ups[0] - 1
    return max(ups) >= start + block, {"startup_seen": True, "first_update": ups[0], "last_logged": max(ups), "start": start}


def in_squeue(job, run=subprocess.run):
    try:
        r = run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return False if "Invalid job id" in (r.stderr or "") else None
    return bool(r.stdout.strip())


def audit(stage, manifest, job, streams=8):
    """-> record {ok, files, bytes, seconds, mismatches, ...}"""
    from mrv import wan_stage as WS
    man, msha = WS.load_manifest(manifest)
    drives = sorted((man.get("split") or {}).get("train") or []) + sorted((man.get("split") or {}).get("dev") or [])
    plan, _ = WS.stage_plan(man, drives, man["roots"], stage, bool(man.get("use_tokens", True)), include_wan=True)
    want = {j[1]: (j[2], j[3]) for j in plan}
    rec = {"stage": stage, "job": str(job), "manifest_sha": msha, "plan_files": len(plan)}
    rp = os.path.join(stage, "STAGED.json")
    if not os.path.exists(rp):
        return {**rec, "ok": False, "why": ["no stage receipt"]}
    rc = json.load(open(rp))
    why = []
    if str(rc.get("job")) != str(job) or rc.get("manifest_sha") != msha:
        why.append(f"receipt is for job {rc.get('job')} / manifest {str(rc.get('manifest_sha'))[:12]}, not {job} / {msha[:12]}")
    files = rc.get("files") or {}
    foreign = [f for f, s in files.items() if f not in want or want[f][0] != s]
    if foreign:
        why.append(f"{len(foreign)} receipt entries not in the production plan with the manifest sha, e.g. {foreign[:3]}")
    jobs = [(None, f, want[f][0], want[f][1]) for f in files if f in want]
    t0 = time.time()
    rh = WS.rehash_files(jobs, streams)
    bad = [j[1] for j, s in rh if s != j[2] or not os.path.exists(j[1]) or os.path.getsize(j[1]) != j[3]]
    if bad:
        why.append(f"{len(bad)} staged files differ from the manifest or are missing, e.g. {bad[:3]}")
    if not files:
        why.append("receipt lists no files")
    return {**rec, "ok": not why, "why": why, "files": len(jobs), "bytes": sum(j[3] for j in jobs), "seconds": round(time.time() - t0, 1),
            "mismatches": bad[:50]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train_job", required=True); p.add_argument("--stage", required=True)
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--run_dir", default="runs/wan_s1")
    p.add_argument("--block", type=int, default=32); p.add_argument("--poll", type=float, default=30.0)
    p.add_argument("--max_wait_s", type=float, default=6600.0); p.add_argument("--out", default="")
    p.add_argument("--no_scancel", action="store_true")
    a = p.parse_args(argv)
    out = a.out or f"runs/wan_s1_audit_{a.train_job}.json"
    t0 = time.time()
    while True:
        done, info = block_done(os.path.join(a.run_dir, "log.jsonl"), a.train_job, a.block)
        if done:
            break
        if in_squeue(a.train_job) is False or time.time() - t0 > a.max_wait_s:
            rec = {"ok": None, "why": ["train job left squeue (or the wait timed out) before its first 32-update block: nothing audited"], "wait": info}
            json.dump(rec, open(out, "w"), indent=1); print("STAGE_AUDIT NOT_RUN", json.dumps(rec)); return 3
        time.sleep(a.poll)
    rec = audit(a.stage, a.manifest, a.train_job)
    rec.update(trigger=info, waited_s=round(time.time() - t0, 1))
    if not rec["ok"] and not a.no_scancel:
        try:
            r = subprocess.run(["scancel", str(a.train_job)], capture_output=True, text=True, timeout=60)
            rec["scancel"] = {"rc": r.returncode, "err": r.stderr[-200:]}
        except Exception as e:  # noqa: BLE001
            rec["scancel"] = {"rc": None, "err": f"{type(e).__name__}: {e}"}
            print(f"STAGE_AUDIT could not scancel {a.train_job}: cancel it by hand", flush=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1, default=str)
    print("STAGE_AUDIT", "PASS" if rec["ok"] else "FAIL (train job cancelled)" if not a.no_scancel else "FAIL", json.dumps(rec, default=str)[:2000])
    return 0 if rec["ok"] else 5


if __name__ == "__main__":
    sys.exit(main())
