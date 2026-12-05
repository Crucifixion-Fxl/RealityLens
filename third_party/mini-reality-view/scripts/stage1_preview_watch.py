"""Preview watcher for the Stage-1 production run (PREVIEW ONLY: no verdict, no gate, no ledger; never blocks anything).

Every --interval_s (600) it lists the run folder's numbered checkpoints ckpt_<k>.pt (written once and atomically by the frozen
trainer: torch.save to .tmp, then os.replace) and picks, for each --every (3000) target, the FIRST numbered checkpoint at or past
it (save_at 1000,2000,4000,6000,8000,10000,12000,14000,16000,20000,24000,... -> 4000, 6000, 10000, 12000, 16000, 20000, 24000,
28000, ...; after a pick at k the next target is the next multiple of --every above k). For each pick:
  1. copy it to runs/previews/<run name>/ckpt_<k>.pt (hashed while copying; the copy is re-read and its size + sha must equal the
     source's; the source's size / mtime must not change during the copy) -> state "copied";
  2. render it: MODE sbatch (default) submits slurm/stage1_preview.sh on the copy (2080 Ti, off-ledger); MODE inproc runs
     scripts/stage1_preview.py inside this job (the watcher must then be submitted WITH a GPU); MODE auto = sbatch, and only if
     sbatch fails and this job has a GPU, in-process. Compute nodes can sbatch on this cluster (PROGRESS.md: "In-job sbatch works
     on compute nodes (sbtest)"), so the shipped default is sbatch and the watcher job is CPU-only.
  3. done when <out>/preview_u<k>.json names the copy's sha16; the copy is then deleted (--prune 1; the run folder keeps the
     original). A render job that leaves the queue without that JSON is marked failed and SKIPPED: the next pick gets the next
     preview. Copy / submit errors are retried on later passes (3 / 5 attempts), then skipped.
Admission: at most --max_inflight (1) render jobs at a time, and none while the account has >= 16 Mini Reality View jobs or >= 20
jobs in all (owner cap 16; held jobs not counted). State: runs/previews/<run name>/state.json (atomic), so a restarted watcher
redoes nothing; one watcher per run (flock).
Stop: when --until_job is no longer in squeue -> ONE final pass (incl. the rolling ckpt.pt if its step is past the last pick: the
trainer no longer writes it), then it waits up to --drain_min for outstanding renders to settle and exits.
It only READS the run folder (open 'rb', stat, listdir) and never cancels or signals any job (no scancel / scontrol / kill).
  python scripts/stage1_preview_watch.py --run runs/wan_s1 --until_job 3758xxx
  python scripts/stage1_preview_watch.py --selftest     # local, no GPU / Slurm / torch: fake checkpoints, fake cluster, fake render
"""
import argparse, fcntl, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

PAT = re.compile(r"^ckpt_(\d+)\.pt$")
MRV_CAP, ACCOUNT_CAP = 16, 20


def log(*x):
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), *x, flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="", help="production run folder (read only), e.g. runs/wan_s1")
    p.add_argument("--until_job", default="", help="production Slurm job id; the watcher stops after it leaves squeue")
    p.add_argument("--every", type=int, default=3000)
    p.add_argument("--first", type=int, default=0, help="first target (default = --every)")
    p.add_argument("--interval_s", type=float, default=600)
    p.add_argument("--min_age_s", type=float, default=60, help="ignore checkpoints modified less than this long ago")
    p.add_argument("--root", default="runs/previews")
    p.add_argument("--mode", default="sbatch", choices=["sbatch", "inproc", "auto"])
    p.add_argument("--max_inflight", type=int, default=1)
    p.add_argument("--prune", type=int, default=1, help="delete the copied checkpoint once its preview is done")
    p.add_argument("--final_rolling", type=int, default=1, help="final pass: also preview the rolling ckpt.pt if it is newer")
    p.add_argument("--drain_min", type=float, default=60)
    p.add_argument("--preview_args", default="", help="extra args for scripts/stage1_preview.py, e.g. '--seconds 3'")
    p.add_argument("--selftest", action="store_true")
    return p.parse_args(argv)


def choose(ks, first, every):
    """first numbered checkpoint at or past each target; after a pick at k the next target is the next multiple above k"""
    t, out = first, []
    for k in sorted(ks):
        if k >= t:
            out.append(k); t = (k // every + 1) * every
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def copy_verify(src, dst):
    """copy src -> dst (hashing the bytes read); re-read the copy: size + sha must equal; src size / mtime unchanged -> sha"""
    s0 = os.stat(src)
    h, n, part = hashlib.sha256(), 0, dst + ".part"
    with open(src, "rb") as fi, open(part, "wb") as fo:
        for b in iter(lambda: fi.read(1 << 22), b""):
            h.update(b); fo.write(b); n += len(b)
        fo.flush(); os.fsync(fo.fileno())
    s1 = os.stat(src)
    sha = h.hexdigest()
    why = None
    if (s0.st_size, s0.st_mtime_ns) != (s1.st_size, s1.st_mtime_ns):
        why = "source changed during the copy"
    elif n != s1.st_size or os.path.getsize(part) != n:
        why = f"size mismatch (read {n}, source {s1.st_size}, copy {os.path.getsize(part)})"
    elif sha256_file(part) != sha:
        why = "sha of the re-read copy differs"
    if why:
        os.remove(part); raise IOError(why)
    os.replace(part, dst)
    return sha


class Cluster:
    """the only Slurm calls: squeue (read) and sbatch (submit). Nothing here cancels or signals a job."""
    def __init__(s, preview_args=""):
        s.preview_args = preview_args.split() if preview_args else []

    def _run(s, cmd, timeout=120, clean_env=False):
        env = None
        if clean_env:  # sbatch from inside the watcher job: do not hand this job's SLURM_* / SBATCH_* / GPU settings to the render job
            env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_")) and k != "CUDA_VISIBLE_DEVICES"}
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            return r.returncode, r.stdout, r.stderr
        except Exception as e:  # noqa: BLE001
            return 99, "", str(e)

    def job_state(s, jid):
        rc, out, err = s._run(["squeue", "-h", "-j", str(jid), "-o", "%T"])
        if rc == 0:
            return "alive" if out.strip() else "gone"
        return "gone" if "Invalid job id" in err else "unknown"

    def slots_ok(s):
        rc, out, _ = s._run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%R|%Z"])
        if rc != 0:
            return False
        lines = [x for x in out.splitlines() if x.strip()]
        mrv = sum(1 for x in lines if "mini-reality-view" in x and "JobHeldUser" not in x)
        return mrv < MRV_CAP and len(lines) < ACCOUNT_CAP

    def submit(s, ck, out_dir, name):
        rc, out, err = s._run(["sbatch", "--parsable", "-J", name, "slurm/stage1_preview.sh", ck, out_dir] + s.preview_args, clean_env=True)
        jid = out.strip().split(";")[0]
        if rc != 0 or not jid.isdigit():
            raise RuntimeError(f"sbatch rc {rc}: {(err or out).strip()[:300]}")
        return jid

    def gpu_present(s):
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        return bool(cvd and cvd not in ("-1", "NoDevFiles"))

    def render_inproc(s, ck, out_dir):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=os.getcwd(), HF_HOME=f"{os.getcwd()}/hf", HF_HUB_OFFLINE="1",
                   TMPDIR=f"{os.getcwd()}/tmp")
        os.makedirs(env["TMPDIR"], exist_ok=True)
        try:
            return subprocess.run([sys.executable, "scripts/stage1_preview.py", "--ckpt", ck, "--out_dir", out_dir] + s.preview_args,
                                  env=env, timeout=45 * 60).returncode
        except subprocess.TimeoutExpired:
            return 124

    def read_step(s, ck):
        import torch  # only for the final rolling ckpt.pt
        return int(torch.load(ck, map_location="cpu", weights_only=False, mmap=True)["step"])


class Watcher:
    def __init__(s, a, cluster):
        s.a, s.cl = a, cluster
        s.run = a.run.rstrip("/")
        s.name = os.path.basename(s.run)
        s.dir = f"{a.root}/{s.name}"
        os.makedirs(s.dir, exist_ok=True)
        s.first = a.first or a.every
        s.state_f = f"{s.dir}/state.json"
        s.st = json.load(open(s.state_f)) if os.path.exists(s.state_f) else {"run": s.run, "every": a.every, "first": s.first, "picks": {}}
        if (s.st.get("every"), s.st.get("first")) != (a.every, s.first):
            log(f"NOTE state.json was made with every {s.st.get('every')} / first {s.st.get('first')}; keeping its finished picks")
        s.st.update(every=a.every, first=s.first, run=s.run)

    def save(s):
        tmp = s.state_f + ".part"
        json.dump(s.st, open(tmp, "w"), indent=1); os.replace(tmp, s.state_f)

    def scan(s):
        now, ks = time.time(), []
        try:
            names = os.listdir(s.run)
        except OSError as e:
            log("cannot list", s.run, e); return []
        for f in names:
            m = PAT.match(f)
            if m:
                try:
                    if now - os.stat(f"{s.run}/{f}").st_mtime >= s.a.min_age_s:
                        ks.append(int(m.group(1)))
                except OSError:
                    pass
        return sorted(ks)

    def done_json(s, k, sha16):
        f = f"{s.dir}/preview_u{k}.json"
        try:
            j = json.load(open(f))
            return j.get("ckpt_sha16") == sha16 and int(j.get("step", -1)) == int(k)
        except Exception:  # noqa: BLE001
            return False

    def mark_done(s, k, r):
        r["status"] = "done"; r["t_done"] = time.time()
        log(f"preview u{k} done -> {s.dir}/preview_u{k}.mp4")
        if s.a.prune and r.get("copy") and os.path.exists(r["copy"]):
            os.remove(r["copy"]); r["copy_pruned"] = True

    def resolve(s):
        for k, r in s.st["picks"].items():
            if r["status"] != "submitted":
                continue
            if s.done_json(k, r["sha16"]):
                s.mark_done(k, r); continue
            js = s.cl.job_state(r["job"])
            if js == "gone":
                if s.done_json(k, r["sha16"]):
                    s.mark_done(k, r)
                else:
                    r["status"] = "failed"; r["why"] = f"render job {r['job']} left the queue without preview_u{k}.json"
                    log(f"preview u{k}: {r['why']} -> skipped (the next checkpoint gets the next preview)")

    def render(s, k, r):
        """submit (or render in-process) one copied pick; returns True if it is now submitted / done"""
        mode, name = s.a.mode, f"s1prev-u{k}"
        if mode in ("sbatch", "auto"):
            if not s.cl.slots_ok():
                log(f"u{k}: job cap reached or squeue failed; retry next pass"); return False
            try:
                r["job"] = s.cl.submit(r["copy"], s.dir, name); r["status"] = "submitted"; r["t_sub"] = time.time()
                log(f"u{k}: submitted render job {r['job']}"); return True
            except Exception as e:  # noqa: BLE001
                r["attempts_submit"] = r.get("attempts_submit", 0) + 1
                log(f"u{k}: sbatch failed ({e})")
                if not (mode == "auto" and s.cl.gpu_present()):
                    if r["attempts_submit"] >= 5:
                        r["status"] = "failed"; r["why"] = f"sbatch failed 5 times: {e}"; log(f"u{k}: skipped")
                    return False
                log(f"u{k}: sbatch unavailable, rendering in-process on this job's GPU")
        r["status"] = "rendering"; s.save()
        rc = s.cl.render_inproc(r["copy"], s.dir)
        if rc == 0 and s.done_json(k, r["sha16"]):
            s.mark_done(k, r)
        else:
            r["status"] = "failed"; r["why"] = f"in-process render rc {rc}"; log(f"u{k}: {r['why']} -> skipped")
        return True

    def handle(s, k, src, rolling=False):
        key = str(k)
        r = s.st["picks"].setdefault(key, {"status": "new", "src": src, "rolling": rolling})
        if r["status"] == "rendering":  # a previous in-process render was interrupted
            r["status"] = "copied"
        if r["status"] == "new":
            dst = f"{s.dir}/ckpt_{k}.pt"
            try:
                r["sha16"] = copy_verify(src, dst)[:16]; r["copy"] = dst; r["status"] = "copied"
                log(f"u{k}: copied {src} -> {dst} (sha16 {r['sha16']}, verified)")
            except Exception as e:  # noqa: BLE001
                r["attempts_copy"] = r.get("attempts_copy", 0) + 1
                log(f"u{k}: copy failed ({e}); attempt {r['attempts_copy']}")
                if r["attempts_copy"] >= 3:
                    r["status"] = "failed"; r["why"] = f"copy failed 3 times: {e}"
                return False
        if r["status"] == "copied":
            return s.render(k, r)
        return False

    def inflight(s):
        return sum(1 for r in s.st["picks"].values() if r["status"] == "submitted")

    def rolling_pick(s, picked):
        """final pass only: the rolling ckpt.pt (no longer written once the trainer job has left the queue)"""
        src = f"{s.run}/ckpt.pt"
        if s.st.get("rolling_checked") or not os.path.exists(src):
            return None
        tmp = f"{s.dir}/ckpt_rolling.pt"
        try:
            sha = copy_verify(src, tmp); step = s.cl.read_step(tmp)
        except Exception as e:  # noqa: BLE001
            log("final rolling ckpt.pt skipped:", e); s.st["rolling_checked"] = True
            if os.path.exists(tmp):
                os.remove(tmp)
            return None
        s.st["rolling_checked"] = True
        if str(step) in s.st["picks"] or (picked and step <= max(picked)):
            os.remove(tmp); log(f"final rolling ckpt.pt is at {step}: already covered"); return None
        dst = f"{s.dir}/ckpt_{step}.pt"; os.replace(tmp, dst)
        s.st["picks"][str(step)] = {"status": "copied", "src": src, "rolling": True, "copy": dst, "sha16": sha[:16]}
        log(f"final rolling ckpt.pt at update {step} copied (sha16 {sha[:16]})")
        return step

    def one_pass(s, final=False):
        s.resolve()
        picked = choose(s.scan(), s.first, s.a.every)
        if final and s.a.final_rolling:
            st = s.rolling_pick(picked)
            if st is not None:
                picked.append(st)
        for k in sorted(set(picked)):
            r = s.st["picks"].get(str(k))
            if r and r["status"] in ("done", "failed", "submitted"):
                continue
            if s.inflight() >= s.a.max_inflight:
                break
            ok = s.handle(k, (r or {}).get("src") or f"{s.run}/ckpt_{k}.pt")
            s.save()
            if not ok and s.st["picks"][str(k)]["status"] != "failed":
                break  # copy / admission / sbatch problem: keep the order, retry this pick next pass
        s.st["last_pass"] = time.time(); s.st["picked"] = sorted(set(picked)); s.save()

    def outstanding(s):
        return [k for k, r in s.st["picks"].items() if r["status"] in ("new", "copied", "submitted", "rendering")]

    def loop(s, sleep=time.sleep):
        log(f"watching {s.run} (until job {s.a.until_job}), every {s.a.every} from {s.first}, mode {s.a.mode}, out {s.dir}")
        while True:
            s.one_pass()
            if s.cl.job_state(s.a.until_job) == "gone":
                log(f"production job {s.a.until_job} left the queue: final pass")
                s.one_pass(final=True)
                t_end = time.time() + 60 * s.a.drain_min
                while s.outstanding() and time.time() < t_end:
                    sleep(min(s.a.interval_s, 120)); s.one_pass(final=True)
                log(f"exit; picks {sorted(int(k) for k in s.st['picks'])}; outstanding {s.outstanding()}")
                return
            sleep(s.a.interval_s)


def main(a):
    if not (a.run and a.until_job):
        raise SystemExit("give --run <production run dir> and --until_job <production job id> (or --selftest)")
    w = Watcher(a, Cluster(a.preview_args))
    lock = open(f"{w.dir}/.watch.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another watcher holds {w.dir}/.watch.lock: exiting")
    w.loop()


# ---------------------------------------------------------------------------------------------------------- self-test
def selftest():
    fails = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg); cond or fails.append(msg)

    save_at = [1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 20000, 24000, 28000, 32000, 36000, 40000]
    check(choose(save_at, 3000, 3000) == [4000, 6000, 10000, 12000, 16000, 20000, 24000, 28000, 32000, 36000, 40000],
          f"picks over the save_at list: {choose(save_at, 3000, 3000)}")
    check(choose([1000, 2000], 3000, 3000) == [], "nothing before 3000")
    check(choose([2000, 4000, 6000, 8000, 10000], 3000, 3000) == choose([2000, 4000], 3000, 3000) + [6000, 10000],
          "catch-up equals incremental picking")

    tmp = tempfile.mkdtemp(prefix="s1watch_selftest_", dir=os.environ.get("TMPDIR"))
    run, root = f"{tmp}/runs/wan_s1", f"{tmp}/runs/previews"
    os.makedirs(run)

    def trainer_save(k, path=None):  # the frozen trainer's pattern: .tmp then os.replace; old mtime so min_age passes
        p = path or f"{run}/ckpt_{k}.pt"
        with open(p + ".tmp", "wb") as f:
            f.write(json.dumps({"step": k}).encode() + os.urandom(3000))
        os.replace(p + ".tmp", p); os.utime(p, (time.time() - 3600, time.time() - 3600))

    def run_digest():
        return sorted((f, sha256_file(f"{run}/{f}"), os.stat(f"{run}/{f}").st_mtime_ns) for f in os.listdir(run))

    class Fake(Cluster):
        def __init__(s):
            super().__init__(); s.jobs, s.next_id, s.sbatch_ok, s.gpu, s.prod, s.fail_next, s.calls = {}, 100, True, False, "alive", set(), []

        def job_state(s, jid):
            return s.prod if jid == "PROD" else s.jobs.get(jid, "gone")

        def slots_ok(s):
            return True

        def submit(s, ck, out_dir, name):
            s.calls.append(("sbatch", name))
            if not s.sbatch_ok:
                raise RuntimeError("sbatch: error: not allowed from compute nodes (fake)")
            jid = str(s.next_id); s.next_id += 1; s.jobs[jid] = "alive"; s.pending = getattr(s, "pending", {}); s.pending[jid] = (ck, out_dir, name)
            return jid

        def finish_jobs(s):  # the render jobs run: write the JSON (unless told to fail), leave the queue
            for jid, (ck, out_dir, name) in list(getattr(s, "pending", {}).items()):
                k = int(name.split("-u")[1])
                if k not in s.fail_next:
                    fake_render(ck, out_dir, k)
                s.jobs[jid] = "gone"; del s.pending[jid]

        def gpu_present(s):
            return s.gpu

        def render_inproc(s, ck, out_dir):
            s.calls.append(("inproc", ck)); fake_render(ck, out_dir, json.loads(open(ck, "rb").read().split(b"}")[0] + b"}")["step"])
            return 0

        def read_step(s, ck):
            return json.loads(open(ck, "rb").read().split(b"}")[0] + b"}")["step"]

    def fake_render(ck, out_dir, k):
        json.dump({"step": k, "ckpt_sha16": sha256_file(ck)[:16], "note": "fake"}, open(f"{out_dir}/preview_u{k}.json", "w"))
        open(f"{out_dir}/preview_u{k}.mp4", "wb").write(b"fake")

    A = parse(["--run", run, "--until_job", "PROD", "--root", root, "--interval_s", "0", "--drain_min", "0.01"])
    F = Fake()
    W = Watcher(A, F)
    for k in (1000, 2000):
        trainer_save(k)
    open(f"{run}/ckpt_4000.pt.tmp", "wb").write(b"partial")  # an unfinished save: never picked
    trainer_save(500, f"{run}/ckpt.pt")
    d0 = run_digest(); W.one_pass()
    check(W.st["picks"] == {} and run_digest() == d0, "1000 / 2000 / .tmp: nothing picked, run folder untouched")
    os.remove(f"{run}/ckpt_4000.pt.tmp"); trainer_save(4000)
    d0 = run_digest(); W.one_pass()
    r = W.st["picks"].get("4000", {})
    check(r.get("status") == "submitted" and r.get("sha16") == sha256_file(f"{run}/ckpt_4000.pt")[:16]
          and sha256_file(r["copy"])[:16] == r["sha16"], f"4000 copied (sha verified) and submitted: {r.get('status')}")
    check(run_digest() == d0, "run folder untouched by copy / submit")
    F.finish_jobs(); trainer_save(6000); trainer_save(8000); W.one_pass()
    check(W.st["picks"]["4000"]["status"] == "done" and not os.path.exists(f"{W.dir}/ckpt_4000.pt"), "4000 done, copy pruned")
    check(W.st["picks"].get("6000", {}).get("status") == "submitted" and "8000" not in W.st["picks"], "6000 submitted, 8000 not a pick")
    F.fail_next = {6000}; F.finish_jobs(); trainer_save(10000); W.one_pass()
    check(W.st["picks"]["6000"]["status"] == "failed", "6000 render job died -> failed, skipped")
    check(W.st["picks"].get("10000", {}).get("status") == "submitted", "10000 submitted after the failure")
    # restart: a new watcher reads state.json and redoes nothing
    n_sb = len([c for c in F.calls if c[0] == "sbatch"])
    W = Watcher(A, F); F.finish_jobs(); W.one_pass()
    check(W.st["picks"]["10000"]["status"] == "done" and len([c for c in F.calls if c[0] == "sbatch"]) == n_sb,
          "restarted watcher: no re-copy / re-submit, 10000 resolved done")
    # copy verification: corrupt the copy once -> retried, never submitted from a bad copy
    for k in (12000, 14000, 16000):
        trainer_save(k)
    real_sha = sha256_file
    bad = {"n": 1}

    def flaky(path):
        if path.endswith(".part") and bad["n"]:
            bad["n"] -= 1; return "0" * 64
        return real_sha(path)
    globals()["sha256_file"] = flaky
    W.one_pass()
    globals()["sha256_file"] = real_sha
    r = W.st["picks"]["12000"]
    check(r["status"] == "new" and r.get("attempts_copy") == 1 and not os.path.exists(f"{W.dir}/ckpt_12000.pt.part"),
          "corrupt copy rejected (attempt 1), nothing submitted")
    W.one_pass()
    check(W.st["picks"]["12000"]["status"] == "submitted" and W.st["picks"].get("16000", {}).get("status", "new") == "new",
          "12000 copied on retry and submitted; max_inflight 1 holds 16000 back")
    F.finish_jobs(); W.one_pass(); F.finish_jobs(); W.one_pass()
    check(W.st["picks"]["16000"]["status"] == "done", "16000 done")
    # sbatch impossible on compute nodes: auto mode with a GPU renders in-process
    trainer_save(20000)
    F.sbatch_ok, F.gpu = False, True; W.a.mode = "auto"; W.one_pass()
    check(W.st["picks"]["20000"]["status"] == "done" and ("inproc", f"{W.dir}/ckpt_20000.pt") in F.calls, "auto: sbatch fails -> in-process render")
    trainer_save(24000); F.gpu = False; W.one_pass()
    check(W.st["picks"]["24000"]["status"] == "copied" and W.st["picks"]["24000"].get("attempts_submit") == 1,
          "auto without a GPU: sbatch failure retried next pass")
    F.sbatch_ok = True; W.a.mode = "sbatch"; W.one_pass(); F.finish_jobs()
    # end of training: rolling ckpt.pt at 26750 -> final pass previews it, then exit
    trainer_save(26750, f"{run}/ckpt.pt"); F.prod = "gone"
    d0 = run_digest(); W.loop(sleep=lambda s_: F.finish_jobs())
    check(W.st["picks"].get("26750", {}).get("status") == "done" and W.st["picks"]["24000"]["status"] == "done",
          f"final pass: 24000 done, rolling ckpt.pt previewed at 26750 ({W.st['picks'].get('26750', {}).get('status')})")
    check(run_digest() == d0, "run folder untouched through the final pass")
    check(sorted(int(k) for k in W.st["picks"]) == [4000, 6000, 10000, 12000, 16000, 20000, 24000, 26750], f"picks {sorted(int(k) for k in W.st['picks'])}")
    src = open(os.path.abspath(__file__)).read().split("def selftest")[0].split('"' * 3, 2)[2]  # code after the module docstring
    check(not re.search(r"scancel|scontrol|os\.kill|signal\.|\.unlink\(|shutil\.rmtree", src), "no cancel / signal / run-folder delete in the watcher code")
    rm = [l for l in src.splitlines() if "os.remove(" in l]
    check(all("run" not in l.split("os.remove(")[1].split(")")[0] for l in rm), f"os.remove only on our own copies: {len(rm)} sites")
    print(f"SELFTEST {'PASS' if not fails else 'FAIL'} ({len(fails)} failures); temp {tmp}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    A_ = parse()
    sys.exit(selftest() if A_.selftest else main(A_))
