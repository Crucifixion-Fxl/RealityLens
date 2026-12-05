"""BILLED slice cost of slurm/wan_det_resume.sh forecast from records already on disk (council/review-20261128-2030-fable.md (a''):
the replay was never re-priced; submit only if the forecast is <= 1.0, Astra's hard cap). CPU, read-only. NEW file; it changes
nothing the replay's dry-run record binds.
Billed = everything after the outer heartbeat starts (the CPU test suite runs BEFORE it: outside the bill, inside the time limit):
  forecast_h = 1.15 x [ cold stage-in + 4 process start-ups (smoke, S, D1, D2) + restore check + 30 regular updates + 8 saves
               + misc (memcheck / sweep / free / copy checks / final hashes) ] / 3600         (raw = the same without the 1.15)
  34 updates (smoke 2 + S 16 + D1 8 + D2 8) = 4 first updates (inside each process's start-up: process_to_first_update_s ends after
               the first update) + 30 regular updates at a TYPICAL per-update time; 8 saves priced separately at the measured
               post-save spike (4 inside a process: S after 8 and 9, D1 / D2 after 9; 4 final: smoke 2, S 16, D1 16, D2 16)
               (Neon 21:30 W3 / pin-verify 4.1: max(e2e) times 34 multiplied one save spike by 34)
  cold stage-in : the replay's FULL file set (144 train drives + Wan, no dev: --val_every 0) at the measured FULL-SET /disk/scratch
                  rates (stage-rehearsal p1.json mb_s, any --rate_mb_s given): best = fastest, typical = median, worst = slowest.
                  Wan-only stage rates (6 GB, e.g. the dry runs' stage_wan.json) are listed apart and NOT used for the full set
  start-up      : per fresh process, process_to_first_update_s - stage_in_s (the copy; a warm start keeps its re-hash) from every
                  startup record found (re-time timing.json, the control's A1 / A2, the old resume legs, the replay's own legs, any
                  --start_s given): best / typical / worst = min / median / max, each applied to all four processes
  updates       : per run, the MEDIAN logged e2e_s after dropping each process's first logged update and the post-save spikes
                  (e2e > 1.5 x the run's median); production_loop.wall_s of re-time records; best / typical / worst = min / median /
                  max(max, the overfit's ~3.0 s + 0.05) over runs (strict deterministic mode may be slower)
  save          : (Neon 22:30 W2: the old default inputs held no save, so the forecast always stopped) in this order:
                  (1) the trainer's own save points in runs logged once per update (the overfit 3757187 logs every update, TEST
                      mode): the update after k x --save_every (500) holds the rolling save; it is matched against the updates
                      after the overfit eval points (every 100, eval only) so the eval time is not counted as save time;
                  (2) timing records' save_s (train_wan_teacher.py --timing times one full checkpoint save directly);
                  (3) per-update logs with a spike after a save (e2e > 1.5 x median): median(spike) - typical;
                  --save_s: added as given. min / median / max over all of them.
                  FALLBACK, only when (1)-(3) and --save_s give nothing: checkpoint size on disk / an assumed write rate
                  (--save_write_mb_s, default = the SLOWEST full-set stage rate measured), printed as a fallback, never silent
  restore       : ONLY restores that built Wan from the staged scratch folder (the billed replay restores from $STAGE/wan; Neon
                  21:30 W3: the Lustre load of restore-dry-3757580 is excluded): control / replay job logs ("== HH:MM:SS restore" ->
                  next "== " line, with '"wan_source": "staged folder"' or "restore wan source: staged folder" in that window);
                  stand-alone restore-check job logs (logs2/restore-dry-*.out: 'start' -> 'end' around a RESTORE_CHECK that ran
                  AND reports the staged folder); restore records with their own timing and wan_source == staged folder; a dry
                  run's restore PASS step wall_s when the same record shows the restore built from the staged folder;
                  --restore_s: min / median / max
GO only if typical <= REPLAY_CAP_H (Astra's hard cap) AND worst <= S1_TOTAL_CAP_H - ledger (mrv.wan_plan.Ledger over
runs/wan_s1_ledger.jsonl, blank lines skipped) AND the most time the job can have LEFT when its billed heartbeat starts <= S1_TOTAL_CAP_H -
ledger (Fable 00:30 (a)5: the job's own stop, scripts/wan_s1_guards.py budget, compares its time left at billing start, so a GO here is
a job that will start). That most = the printed time limit - the FASTEST unbilled phase measured (--tests_min_s 904 s, Fable 23:30, +
--pre_min_s 0): a faster suite leaves more time on the clock. Any component with no measurement -> NO-GO.
Caps (Fable 00:30 (a)4): REPLAY_CAP_H / S1_TOTAL_CAP_H come from the signed, pinned council/S1-caps.md through
scripts/wan_s1_guards.py load_caps (absent: 1.0 / 7.5); a present but unsigned / unpinned file -> exit 2, nothing priced.
Warmed start-ups (Fable 00:30 (c)1): a start-up from a run whose job was warmed by slurm/venv_warm.sh (a runs/venv_warm/<job>.json
names it as until_job, or its window covers the run) is used only if that warmer's job id is in the run's own record
(runs/*_<job>/budget.json venv_warm_jobs, written by the job's budget stop); otherwise it is excluded and listed.
Time limit (Fable 23:30 blocker 2: the old 1:40 cap would kill a worst-case replay, void, ~1.6 slice-h lost) = the WORST billed case
(already x1.15) + 1.15 x everything the job runs inside its allocation before the heartbeat (the CPU suite --tests_s, default 1,022 s =
the slowest measured tonight; pin loop / dry-run check / memcheck / sweep / free / budget check --pre_s) + 10 min, rounded up to the
minute; never capped.
Traceable (guard 23:30 W1): the record and the printout carry priced_at_utc and priced_from (every file that contributed a number,
with its mtime and sha256 prefix), so a quoted price names the moment and the records it came from.
Exit 0 GO, 1 NO-GO, 2 caps file refused, 3 NO-GO (cannot forecast).
  python scripts/wan_replay_forecast.py      (defaults read the cluster paths of 28 Nov; see --help)
"""
import argparse, glob, hashlib, json, math, os, re, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wan_s1_guards as G   # caps file + the warmed-start rule (same file the jobs' stops use)
MARGIN, HARD_CAP_H, LEDGER_CAP_H = 1.15, G.DEFAULT_CAPS["REPLAY_CAP_H"], G.DEFAULT_CAPS["S1_TOTAL_CAP_H"]   # defaults only: main() reads council/S1-caps.md
TESTS_MIN_S = 904.0                         # fastest in-job CPU suite measured (Fable 23:30: 904-1,022 s)
PAD_MIN = 10                                # flat pad on the time limit (minutes), on top of the margins
UPDATES = 2 + 16 + 8 + 8
PROCESSES = 4
FIRSTS = PROCESSES                         # each process's first update is inside its start-up (process_to_first_update_s)
REGULAR = UPDATES - FIRSTS                 # 30
SAVES = 4 + 4                              # 4 post-save spikes inside processes + 4 final saves
SPIKE = 1.5                                # an update with e2e > 1.5 x the run's median is a save spike
SAVE_EVERY, EVAL_EVERY = 500, 100           # scripts/train_wan_teacher.py defaults: rolling save every 500; overfit eval every 100
STAGED = "staged folder"
PESSIMISTIC_UPDATE_S = 3.05                 # the overfit's last 500 updates on a busy saxa: 3.02 + 0.05 (Fable 20:30)


def jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path, errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def startups_of_run(run_dir):
    return [r["startup"] for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("startup"), dict)]


def start_beyond_stage(su):
    p, s = su.get("process_to_first_update_s"), su.get("stage_in_s") or 0.0
    return round(p - s, 1) if isinstance(p, (int, float)) else None


def e2e_of_run(run_dir):
    return [r["e2e_s"] for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("update"), int) and isinstance(r.get("e2e_s"), (int, float))]


def update_stats(run_dir):
    """-> (typical e2e, save extra or None, how) for one run dir: each process's first logged update dropped (a 'startup' record
    starts a process), post-save spikes (> SPIKE x median) priced apart; None when no regular update is logged"""
    first, regs = True, []
    for r in jsonl(os.path.join(run_dir, "log.jsonl")):
        if isinstance(r.get("startup"), dict):
            first = True; continue
        if isinstance(r.get("update"), int) and isinstance(r.get("e2e_s"), (int, float)):
            if first:
                first = False; continue
            regs.append(float(r["e2e_s"]))
    if not regs:
        return None, None, "no regular update logged"
    med = statistics.median(regs)
    spikes = [x for x in regs if x > SPIKE * med]
    normal = [x for x in regs if x <= SPIKE * med]
    typ = statistics.median(normal)
    extra = (statistics.median(spikes) - typ) if spikes else None
    return typ, extra, f"{len(normal)} regular (median {typ}), {len(spikes)} spikes {spikes}"


def known_save_stats(run_dir, save_every=SAVE_EVERY, eval_every=EVAL_EVERY):
    """the trainer's own save points in a run logged once per update (window 1): the update logged right after update
    k x save_every carries the rolling save (and, in overfit mode, the eval at that point); the updates after the other eval
    points (j x eval_every, not a save point) carry the eval only. -> (save extra s or None, how)"""
    post, ev, reg, prev = [], [], [], None
    for r in jsonl(os.path.join(run_dir, "log.jsonl")):
        if isinstance(r.get("startup"), dict):
            prev = None; continue
        u, e = r.get("update"), r.get("e2e_s")
        if not (isinstance(u, int) and isinstance(e, (int, float))):
            continue
        if prev is not None and u - prev == 1 and u > 1:   # window of exactly one update (and not a process's first)
            if (u - 1) % save_every == 0:
                post.append(float(e))
            elif (u - 1) % eval_every == 0:
                ev.append(float(e))
            else:
                reg.append(float(e))
        prev = u
    if not post:
        return None, "no once-per-update row right after a save point"
    base, kind = (statistics.median(ev), f"{len(ev)} eval-only rows") if ev else ((statistics.median(reg), f"{len(reg)} regular rows") if reg else (None, ""))
    if base is None:
        return None, "no baseline rows"
    return max(0.0, statistics.median(post) - base), f"{len(post)} post-save rows (median {statistics.median(post)}) vs {kind} (median {base})"


def ckpt_size_fallback(run_patterns, write_mb_s):
    """FALLBACK save seconds = largest checkpoint on disk / an assumed write rate (not a measurement). -> (seconds or None, how)"""
    sizes = []
    for pat in run_patterns:
        for d in glob.glob(pat):
            sizes += [(os.path.getsize(f), f) for f in glob.glob(os.path.join(d, "ckpt*.pt")) if os.path.isfile(f)]
    if not sizes or not write_mb_s or write_mb_s <= 0:
        return None, f"no checkpoint file found under {run_patterns}" if not sizes else "no write rate"
    b, f = max(sizes)
    return b / (write_mb_s * 1e6), f"FALLBACK (not measured): largest checkpoint {f} {b / 1e9:.2f} GB / assumed write rate {write_mb_s} MB/s"


def log_phase_seconds(job_log, name="restore", require_staged=False):
    """seconds from '== HH:MM:SS <name>' to the next '== HH:MM:SS ...' line (midnight wrap); require_staged: only when that window
    shows the restore built from the staged scratch folder"""
    if not job_log or not os.path.exists(job_log):
        return None
    raw = [l.strip() for l in open(job_log, errors="replace")]
    marks = [(i, m) for i, m in ((i, re.match(r"== (\d\d):(\d\d):(\d\d) (\S+)", l)) for i, l in enumerate(raw)) if m]
    for k, (i, m) in enumerate(marks[:-1]):
        if m.group(4) == name:
            j, n = marks[k + 1]
            if require_staged and not staged_in(raw[i:j + 1]):
                return None
            t = lambda x: int(x.group(1)) * 3600 + int(x.group(2)) * 60 + int(x.group(3))
            return (t(n) - t(m)) % 86400
    return None


def staged_in(lines):
    """the restore in these log lines reports the staged scratch folder as its Wan source"""
    return any(('"wan_source": "' + STAGED) in l or ("restore wan source: " + STAGED) in l for l in lines)


def restore_log_seconds(log):
    """a stand-alone restore-check job log (slurm/py.sbatch: 'start <date> on <host>' ... 'RESTORE_CHECK PASS|MISMATCH ...' ...
    'end <date> rc=<n>'): seconds from start to end, only when the check RAN (a COULD_NOT_RUN crash is not a restore time)"""
    if not log or not os.path.exists(log):
        return None
    t0 = t1 = None; ran = False
    for line in open(log, errors="replace"):
        m = re.search(r"(\d\d):(\d\d):(\d\d)", line)
        if line.startswith("start ") and m and t0 is None:
            t0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        elif (line.startswith("RESTORE_CHECK PASS") or line.startswith("RESTORE_CHECK MISMATCH")) and staged_in([line]):
            ran = True   # Neon 21:30 W3: a restore that loaded Wan from Lustre / the HF cache is not the billed replay's restore
        elif line.startswith("end ") and m and t0 is not None:
            t1 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return (t1 - t0) % 86400 if ran and t0 is not None and t1 is not None else None


def restore_record_seconds(path):
    """a restore.json with its own timing (wall_s / seconds / t_start + t_end), if the writer recorded one"""
    try:
        j = json.load(open(path))
    except Exception:  # noqa: BLE001
        return None
    if j.get("ran") is False or j.get("wan_source") != STAGED:
        return None
    for k in ("wall_s", "seconds", "elapsed_s"):
        if isinstance(j.get(k), (int, float)):
            return float(j[k])
    if isinstance(j.get("t_start"), (int, float)) and isinstance(j.get("t_end"), (int, float)):
        return float(j["t_end"] - j["t_start"])
    return None


def ledger_hours(path):
    from mrv import wan_plan as WP
    return sum(WP.Ledger.charge_h(j) for j in WP.Ledger.read(path).values())


def file_ref(path):
    """-> {path, mtime_utc, sha16} of one input file (W1: a price names the exact records it came from)"""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        return {"path": path, "mtime_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(os.path.getmtime(path))), "sha16": h.hexdigest()[:16]}
    except OSError as e:
        return {"path": path, "error": type(e).__name__}


def gather(a):
    """-> measured samples + their sources (every number traceable to a file or an explicit flag); src["priced_from"] lists every
    file that contributed a number"""
    used = []
    use = lambda p_: used.append(p_) if p_ not in used else None
    src = {"rates": [], "rates_wan_only_not_used": [], "starts": [], "updates": [], "saves": [], "restores": [], "excluded": [], "saves_searched": []}
    rates, starts, upd, rst, saves, wan_rates = [], [], [], [], [], []
    for f in a.rate_records:
        for p in glob.glob(f):
            j = json.load(open(p))
            if isinstance(j.get("mb_s"), (int, float)) and j["mb_s"] > 0 and j.get("files"):
                if j.get("wan_only") is True or (isinstance(j.get("total_bytes"), (int, float)) and j["total_bytes"] < 20e9):
                    wan_rates.append(j["mb_s"]); src["rates_wan_only_not_used"].append(f"{p}: {j['mb_s']} (Wan-only stage, kept apart)")
                else:
                    rates.append(j["mb_s"]); src["rates"].append(f"{p}: {j['mb_s']} (full set)"); use(p)
    for r in a.rate_mb_s:
        if r > 0:
            rates.append(r); src["rates"].append(f"--rate_mb_s {r}")
    warm_glob, root = getattr(a, "warm_records", G.WARM_GLOB), getattr(a, "records_root", "runs")
    for p in a.timing:
        if os.path.exists(p):
            j = json.load(open(p))
            su = j.get("startup") or {}
            v = start_beyond_stage(su)
            wu, wnote = G.warm_rule(su.get("job") or j.get("job") or G.job_of_path(p), warm_glob, root, [os.path.getmtime(p)])
            if v is not None and not wu:
                src["excluded"].append(f"{p}: start-up {v} s excluded ({wnote})")
            elif v is not None:
                starts.append(v); src["starts"].append(f"{p}: {su.get('process_to_first_update_s')} - stage {su.get('stage_in_s')} = {v}" + (f" ({wnote})" if "warmed" in wnote else "")); use(p)
            w = (j.get("production_loop") or {}).get("wall_s")
            if isinstance(w, (int, float)):
                upd.append(w); src["updates"].append(f"{p}: production_loop.wall_s {w}"); use(p)
            if isinstance(j.get("save_s"), (int, float)) and j["save_s"] > 0:
                saves.append(float(j["save_s"])); src["saves"].append(f"{p}: save_s {j['save_s']} (one full checkpoint save, timed directly)"); use(p)
    for pat in a.runs:
        for d in sorted(glob.glob(pat)):
            lj = os.path.join(d, "log.jsonl")
            for su in startups_of_run(d):
                v = start_beyond_stage(su)
                if v is None:
                    continue
                wu, wnote = G.warm_rule(su.get("job") or G.job_of_path(d), warm_glob, root, [os.path.getmtime(lj)] if os.path.exists(lj) else [])
                if not wu:
                    src["excluded"].append(f"{d}: start-up {v} s excluded ({wnote})"); continue
                starts.append(v); src["starts"].append(f"{d}: {su.get('process_to_first_update_s')} - stage {su.get('stage_in_s')} = {v} (cold {su.get('stage_cold')})"
                                                       + (f" ({wnote})" if "warmed" in wnote else "")); use(lj)
            typ, extra, how = update_stats(d)
            if typ is not None:
                upd.append(typ); src["updates"].append(f"{d}: typical e2e_s {typ} ({how})"); use(lj)
            kx, khow = known_save_stats(d, a.save_every)
            if kx is not None:
                saves.append(kx); src["saves"].append(f"{d}: save extra {round(kx, 2)} s at the trainer's save points ({khow})"); use(lj)
            elif extra is not None:
                saves.append(extra); src["saves"].append(f"{d}: save spike extra {round(extra, 2)} s"); use(lj)
            else:
                src["saves_searched"].append(f"{d}: no save measurable ({khow}; {how})")
    for s in a.start_s:
        starts.append(s); src["starts"].append(f"--start_s {s}")
    for s in a.save_s:
        saves.append(s); src["saves"].append(f"--save_s {s}")
    saves_basis = "measured" if saves else None
    if not saves:   # documented conservative fallback, printed as such (never a silent exit 3)
        wr = a.save_write_mb_s or (min(rates) if rates else None)
        fb, fhow = ckpt_size_fallback(a.runs, wr)
        if fb is not None:
            saves.append(fb); src["saves"].append(fhow); saves_basis = "fallback_ckpt_size"
            fbm = re.search(r"largest checkpoint (\S+) ", fhow)
            if fbm:
                use(fbm.group(1))
        else:
            src["saves_searched"].append(f"fallback: {fhow}")
    for lg in a.job_logs:
        for p in glob.glob(lg):
            v = log_phase_seconds(p, "restore", require_staged=True)
            if v is not None:
                rst.append(v); src["restores"].append(f"{p}: restore {v} s (staged folder)"); use(p)
            elif log_phase_seconds(p, "restore") is not None:
                src["excluded"].append(f"{p}: restore phase without a staged-folder source (not the billed path)")
    for pat in a.dryrun_records:
        for p in glob.glob(pat):
            try:
                j = json.load(open(p))
            except Exception:  # noqa: BLE001
                continue
            staged = any(s_.get("wan_source") == STAGED for s_ in j.get("steps") or [])
            for s_ in j.get("steps") or []:
                if str(s_.get("name", "")).startswith("restore PASS") and isinstance(s_.get("wall_s"), (int, float)):
                    if staged:
                        rst.append(s_["wall_s"]); src["restores"].append(f"{p}: {s_['name'][:40]} {s_['wall_s']} s (staged folder)"); use(p)
                    else:
                        src["excluded"].append(f"{p}: restore PASS step without a staged-folder source")
    for pat in a.restore_logs:
        for p in sorted(glob.glob(pat)):
            v = restore_log_seconds(p)
            if v is not None:
                rst.append(v); src["restores"].append(f"{p}: start -> end around a RESTORE_CHECK that ran from the staged folder = {v} s"); use(p)
            else:
                src["excluded"].append(f"{p}: not a staged-folder restore that ran (e.g. a Lustre / HF-cache load)")
    for pat in a.restore_records:
        for p in sorted(glob.glob(pat)):
            v = restore_record_seconds(p)
            if v is not None:
                rst.append(v); src["restores"].append(f"{p}: {v} s (staged folder)"); use(p)
    for s in a.restore_s:
        rst.append(s); src["restores"].append(f"--restore_s {s}")
    stage_bytes = a.stage_gb * 1e9 if a.stage_gb else None
    if stage_bytes is None and a.manifest and os.path.exists(a.manifest):
        from mrv import wan_stage as WS
        man, _ = WS.load_manifest(a.manifest)
        stage_bytes = WS.staged_bytes(man, sorted((man.get("split") or {}).get("train") or []), man["roots"], bool(man.get("use_tokens", True)), True)
        src["stage_bytes"] = f"{a.manifest}: 144 train drives + Wan (no dev) = {stage_bytes / 1e9:.2f} GB"; use(a.manifest)
    elif stage_bytes:
        src["stage_bytes"] = f"--stage_gb {a.stage_gb}"
    src["priced_from"] = [file_ref(p_) for p_ in used]
    return {"rates": rates, "starts": starts, "updates": upd, "saves": saves, "restores": rst, "stage_bytes": stage_bytes, "misc_s": a.misc_s,
            "tests_s": a.tests_s, "pre_s": getattr(a, "pre_s", 0.0), "tests_min_s": getattr(a, "tests_min_s", TESTS_MIN_S), "pre_min_s": getattr(a, "pre_min_s", 0.0),
            "wan_rates": wan_rates, "saves_basis": saves_basis}, src


def forecast(m, ledger_h, margin=MARGIN, replay_cap_h=HARD_CAP_H, total_cap_h=LEDGER_CAP_H):
    miss = [k for k in ("rates", "starts", "updates", "saves", "restores") if not m.get(k)] + ([] if m.get("stage_bytes") else ["stage_bytes"])
    if miss:
        return {"decision": "NO-GO", "why": f"cannot forecast: no measurement of {miss}", "exit": 3, "ledger_h": ledger_h, "missing": miss}
    rate = {"best": max(m["rates"]), "typical": statistics.median(m["rates"]), "worst": min(m["rates"])}
    start = {"best": min(m["starts"]), "typical": statistics.median(m["starts"]), "worst": max(m["starts"])}
    upd = {"best": min(m["updates"]), "typical": statistics.median(m["updates"]), "worst": max(max(m["updates"]), PESSIMISTIC_UPDATE_S)}
    sav = {"best": min(m["saves"]), "typical": statistics.median(m["saves"]), "worst": max(m["saves"])}
    rst = {"best": min(m["restores"]), "typical": statistics.median(m["restores"]), "worst": max(m["restores"])}
    out = {}
    for c in ("best", "typical", "worst"):
        parts = {"stage_in_s": m["stage_bytes"] / (rate[c] * 1e6), "startups_s": PROCESSES * start[c], "restore_s": rst[c],
                 "updates_s": REGULAR * upd[c], "saves_s": SAVES * sav[c], "misc_s": m["misc_s"]}
        out[c] = {"slice_h": round(margin * sum(parts.values()) / 3600, 3), "raw_h": round(sum(parts.values()) / 3600, 3),
                  "parts_s": {k: round(v, 1) for k, v in parts.items()},
                  "inputs": {"rate_mb_s": rate[c], "start_s": start[c], "update_s": upd[c], "save_s": round(sav[c], 2), "restore_s": rst[c]}}
    left = total_cap_h - ledger_h
    tl = time_limit_min(out["worst"]["slice_h"], m.get("tests_s") or 0.0, m.get("pre_s") or 0.0, margin)
    unb_min_s = (m.get("tests_min_s") or 0.0) + (m.get("pre_min_s") or 0.0)
    tl_left_h = max(0.0, tl["minutes"] * 60 - unb_min_s) / 3600   # the most time the job can have left when its heartbeat starts
    go = out["typical"]["slice_h"] <= replay_cap_h and out["worst"]["slice_h"] <= left and tl_left_h <= left + 1e-9
    why = []
    if out["typical"]["slice_h"] > replay_cap_h:
        why.append(f"typical {out['typical']['slice_h']} > Astra's hard cap {replay_cap_h}")
    if out["worst"]["slice_h"] > left:
        why.append(f"worst {out['worst']['slice_h']} > {total_cap_h} - ledger {ledger_h:.4f} = {left:.4f}")
    if tl_left_h > left + 1e-9:
        why.append(f"time limit {tl['text']} leaves up to {tl_left_h:.3f} h at billing start (- the fastest unbilled phase {unb_min_s:.0f} s) > {total_cap_h} - ledger "
                   f"{ledger_h:.4f} = {left:.4f} h left: the job would refuse itself unbilled (scripts/wan_s1_guards.py budget, time left)")
    return {"decision": "GO" if go else "NO-GO", "saves_basis": m.get("saves_basis"), **{c: out[c] for c in out}, "ledger_h": round(ledger_h, 4), "left_h": round(left, 4),
            "replay_cap_h": replay_cap_h, "total_cap_h": total_cap_h,
            "time_limit": tl["text"], "time_limit_min": tl["minutes"], "time_limit_parts_min": tl["parts_min"], "time_limit_capped": False,
            "time_left_at_billing_max_h": round(tl_left_h, 4), "unbilled_min_s": unb_min_s,
            "why": why or [f"typical <= {replay_cap_h}, worst fits, time left at billing start fits"], "exit": 0 if go else 1}


def time_limit_min(worst_slice_h, tests_s, pre_s, margin=MARGIN, pad_min=PAD_MIN):
    """Fable 23:30 blocker 2: the worst billed case (already x margin) + margin x the unbilled work inside the allocation (CPU suite +
    pre-heartbeat checks) + a flat pad, rounded up to the minute, NEVER capped. -> {minutes, text, parts_min}"""
    parts = {"worst_billed_min": worst_slice_h * 60, "unbilled_in_allocation_min": margin * (tests_s + pre_s) / 60, "pad_min": pad_min}
    mins = int(math.ceil(sum(parts.values()) - 1e-9))
    return {"minutes": mins, "text": f"{mins // 60}:{mins % 60:02d}:00", "parts_min": {k: round(v, 1) for k, v in parts.items()}}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--rate_records", nargs="*", default=["runs/stage_rehearsal_3757644/p1.json", "runs/dryrun/work_*/stage_wan.json"])
    p.add_argument("--rate_mb_s", nargs="*", type=float, default=[])
    p.add_argument("--timing", nargs="*", default=["runs/wan_timing_3757153/timing.json"])
    p.add_argument("--runs", nargs="*", default=["runs/wan_ctest_ctlA1_3757463", "runs/wan_ctest_ctlA2_3757463", "runs/wan_ctest_resA_3757188",
                                                 "runs/wan_ctest_resB_3757188", "runs/wan_ctest_det*_*", "runs/wan_ctest_overfit_3757187"])
    p.add_argument("--save_every", type=int, default=SAVE_EVERY, help="the trainer's rolling-save interval in the --runs (default 500)")
    p.add_argument("--save_write_mb_s", type=float, default=0.0, help="FALLBACK only: assumed checkpoint write rate (default: slowest stage rate)")
    p.add_argument("--start_s", nargs="*", type=float, default=[])
    p.add_argument("--save_s", nargs="*", type=float, default=[], help="extra seconds of one checkpoint save (else measured from post-save spikes)")
    p.add_argument("--job_logs", nargs="*", default=["logs2/wan-resctl-*.out", "logs2/wan-det-*.out"])
    p.add_argument("--dryrun_records", nargs="*", default=["runs/dryrun/*.json"])
    p.add_argument("--restore_logs", nargs="*", default=["logs2/restore-dry-*.out"], help="stand-alone restore-check job logs (py.sbatch)")
    p.add_argument("--restore_records", nargs="*", default=["runs/restore_dryrun/restore.json", "runs/wan_resume_control_*/restore.json",
                                                            "runs/wan_det_resume_*/restore.json"])
    p.add_argument("--restore_s", nargs="*", type=float, default=[])
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--stage_gb", type=float, default=0.0)
    p.add_argument("--misc_s", type=float, default=120.0, help="memcheck, sweep, free check, two copy checks, final hashes (assumed)")
    p.add_argument("--tests_s", type=float, default=1022.0, help="the in-job CPU suite: outside the bill, inside --time (default: slowest measured, 3757904)")
    p.add_argument("--pre_s", type=float, default=180.0, help="pre-heartbeat checks inside --time: pin loop, dry-run check, memcheck, sweep, free, budget (assumed)")
    p.add_argument("--tests_min_s", type=float, default=TESTS_MIN_S, help="the FASTEST in-job CPU suite (time-left rule; default 904 s, Fable 23:30)")
    p.add_argument("--pre_min_s", type=float, default=0.0, help="the fastest pre-heartbeat checks (time-left rule; default 0)")
    p.add_argument("--ledger", default="runs/wan_s1_ledger.jsonl"); p.add_argument("--ledger_h", type=float, default=None)
    p.add_argument("--caps", default=G.CAPS_FILE); p.add_argument("--freeze", default=G.FREEZE)
    p.add_argument("--warm_records", default=G.WARM_GLOB); p.add_argument("--records_root", default="runs")
    p.add_argument("--out", default="runs/wan_replay_forecast.json")
    a = p.parse_args(argv)
    priced_at = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    cok, caps, cwhy = G.load_caps(a.caps, a.freeze)
    print("REPLAY_FORECAST caps", "ok" if cok else "REFUSED", json.dumps({k: caps.get(k) for k in ("total_h", "replay_h", "source", "sha256", "signed")}), cwhy)
    if not cok:
        print(f"REPLAY_FORECAST REFUSED: {a.caps} is present but refused ({cwhy}); nothing priced")
        return 2
    m, src = gather(a)
    lh = a.ledger_h if a.ledger_h is not None else ledger_hours(a.ledger)
    if a.ledger_h is None:
        src["priced_from"].append({**file_ref(a.ledger), "role": f"S1 ledger = {lh:.4f} slice-h"})
    if caps.get("sha256"):
        src["priced_from"].append({**file_ref(a.caps), "role": f"signed caps: replay {caps['replay_h']}, total {caps['total_h']}"})
    rec = forecast(m, lh, replay_cap_h=caps["replay_h"], total_cap_h=caps["total_h"])
    rec["caps"] = caps
    rec.update(priced_at_utc=priced_at, priced_from=src["priced_from"], sources=src, samples={k: m[k] for k in ("rates", "starts", "updates", "saves", "restores", "wan_rates")}, stage_gb=round((m["stage_bytes"] or 0) / 1e9, 2),
               ledger_source="--ledger_h" if a.ledger_h is not None else a.ledger)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(f"REPLAY_FORECAST priced_at {priced_at} UTC from {len(src['priced_from'])} records (guard W1: quote the price with this moment and list)")
    for r_ in src["priced_from"]:
        print(f"REPLAY_FORECAST record {r_.get('path')} mtime {r_.get('mtime_utc', '?')} UTC sha256 {r_.get('sha16', r_.get('error'))}"
              + (f" ({r_['role']})" if r_.get("role") else ""))
    print(f"REPLAY_FORECAST inputs: {UPDATES} updates = {FIRSTS} first (in start-ups) + {REGULAR} regular; {SAVES} saves; margin {MARGIN}")
    for k, v in src.items():
        if k == "priced_from":
            continue
        for line in (v if isinstance(v, list) else [v]):
            print(f"REPLAY_FORECAST input [{k}] {line}")
    if "best" in rec:
        print(f"REPLAY_FORECAST raw (no margin) best {rec['best']['raw_h']} / typical {rec['typical']['raw_h']} / worst {rec['worst']['raw_h']} slice-h; "
              f"inputs typical {rec['typical']['inputs']}")
        print(f"REPLAY_FORECAST {rec['decision']} best {rec['best']['slice_h']} / typical {rec['typical']['slice_h']} / worst {rec['worst']['slice_h']} slice-h "
              f"(ledger {rec['ledger_h']}, left {rec['left_h']} under caps {rec['replay_cap_h']} / {rec['total_cap_h']}; --time {rec['time_limit']} = {rec['time_limit_parts_min']} min, up to {rec['time_left_at_billing_max_h']} h left at billing start) {'; '.join(rec['why'])} "
              f"[priced_at {priced_at} UTC]")
    else:
        print("REPLAY_FORECAST", rec["decision"], rec["why"])
    if rec["exit"] == 3:   # never silent: say exactly what is missing and where it was looked for
        what = {"rates": a.rate_records + [f"--rate_mb_s {a.rate_mb_s}"], "starts": a.timing + a.runs, "updates": a.timing + a.runs,
                "saves": a.timing + a.runs + ["--save_s", "checkpoint-size fallback"],
                "restores": a.job_logs + a.dryrun_records + a.restore_logs + a.restore_records, "stage_bytes": [a.manifest, "--stage_gb"]}
        for k in rec.get("missing", []):
            print(f"REPLAY_FORECAST MISSING {k}: searched {what.get(k)}; found nothing usable")
        for line in src.get("saves_searched", []):
            print(f"REPLAY_FORECAST MISSING-detail [saves] {line}")
    elif rec.get("saves_basis") == "fallback_ckpt_size":
        print("REPLAY_FORECAST NOTE: saves priced by the checkpoint-size FALLBACK (not measured); see input [saves]")
    return rec["exit"]


if __name__ == "__main__":
    sys.exit(main())
