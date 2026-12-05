"""Mechanical stops for the billed S1 gate jobs and the production submit (guard 23:30 M1 + M2; Fable 00:30 (a)4 / (a)5 / PLAN (2)).
CPU, read-only (it writes only the --out record it is given).
  caps    (Fable 00:30 (a)4): the caps come from ONE signed council file, council/S1-caps.md, never from constants in a pinned script:
          ABSENT -> the current caps (S1_TOTAL_CAP_H 7.5, REPLAY_CAP_H 1.0, S1_TRAIN_BUDGET_H 24). PRESENT -> honoured only if it is a
          regular file (no symlink) whose full sha256 is pinned in council/FREEZE-s1.md on its own line '<sha256>  council/S1-caps.md'
          (anchored, exact path: revoking it = deleting that line), it carries 'SIGNED: Astra <date>' and both S1_TOTAL_CAP_H and
          REPLAY_CAP_H, each key once, positive and finite, REPLAY_CAP_H <= S1_TOTAL_CAP_H <= S1_TRAIN_BUDGET_H <= 24 (the frozen trainer's
          --budget_hours), and no other 'KEY: value' line. Anything else -> REFUSED (exit 2, unbilled): never silently the defaults.
          Format: council/S1-caps.example.md. Every other command reads the caps through load_caps().
  budget  (M2, re-based by Fable 00:30 (a)5; slurm/wan_det_resume.sh + slurm/wan_resume_control.sh, the LAST check BEFORE the billed
          heartbeat): the job's time LEFT at this moment (squeue -h -j <job> -o %L; if unreadable, its end time %e minus now) must be
          <= S1_TOTAL_CAP_H - the S1 ledger (mrv.wan_plan.Ledger.read + charge_h over runs/wan_s1_ledger.jsonl). The time already
          spent on the unbilled tests and checks is NOT counted (it was in the old whole-limit rule: +0.56 h on every menu total). A
          job that could bill past the cap refuses UNBILLED (exit 2); a time left that cannot be read, or a refused caps file, also
          refuses (exit 2). The record also lists the venv warmers (slurm/venv_warm.sh, job name venv-warm) RUNNING on this node at
          this moment (venv_warm_jobs): the forecasts use a start-up from a warmed run only if its warmer is listed here (Fable
          00:30 (c)1). --report: print the same numbers, exit 0 whatever they say (the off-ledger rehearsal: exit 3 only if it cannot
          compute or the caps file is refused).
  staged  (M1; slurm/wan_det_resume.sh after the restore check): the restore record's wan_source must be exactly "staged folder"
          (scripts/wan_restore_check2.py falls back to the HF cache on Lustre when <stage>/wan is unloadable; resume-r2 (iii)
          forbids a billed Lustre load). Anything else, or no record -> exit 3 (the job labels the replay INVALID).
  submit  (slurm/wan_s1_submit.sh --time, Fable 00:30 PLAN (2)): the production train job's --time must be readable, <= the default
          partition's limit (sinfo -h -o '%P %l', the row marked '*'; unreadable -> refused) and <= S1_TRAIN_BUDGET_H - the S1
          ledger (each job: the frozen trainer also stops itself on the ledger). Refused -> exit 2, nothing submitted.
  scope   (slurm/wan_s1_submit.sh; Fable 23:30 option B): a resume_test PASS carrying "scope" (the 'job 1 only' line written by
          scripts/wan_resume_adjudicate2.py --scope job1) is NEVER a full G1-G6 PASS: --jobs > 1 needs a resume_test PASS for the
          gate key WITHOUT a scope (the full adjudicated or the plain PASS); with only the scoped line -> exit 2.
  selftest: the refusal paths on synthetic inputs (the rehearsals run it; exit 0 only if every case holds).
  python scripts/wan_s1_guards.py caps | budget --job $SLURM_JOB_ID | staged --restore <restore.json> | submit --time 12:00:00 --jobs 1
"""
import argparse, hashlib, json, math, os, re, socket, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAPS_FILE = "council/S1-caps.md"
FREEZE = "council/FREEZE-s1.md"
DEFAULT_CAPS = {"S1_TOTAL_CAP_H": 7.5, "REPLAY_CAP_H": 1.0, "S1_TRAIN_BUDGET_H": 24.0}
CAP_KEYS = tuple(DEFAULT_CAPS)
REQUIRED_KEYS = ("S1_TOTAL_CAP_H", "REPLAY_CAP_H")
TRAINER_MAX_H = 24.0                 # scripts/train_wan_teacher.py refuses --budget_hours > 24 without an EXTEND verdict
CAP_H = DEFAULT_CAPS["S1_TOTAL_CAP_H"]   # the default only; the caps in force come from load_caps()
STAGED = "staged folder"
LEDGER = "runs/wan_s1_ledger.jsonl"
GATES = "runs/wan_gates/gates.jsonl"
GATE_KEY = "6a01139c7338c56b"        # = scripts/wan_resume_adjudicate2.py GATE_KEY (a test checks they agree)
WARM_NAME = "venv-warm"              # slurm/venv_warm.sh's job name
WARM_GLOB = "runs/venv_warm/*.json"  # the warmer's own records (scripts/venv_warm.py)
WARM_KEEP_S = 600                    # Fable 00:30 (a)3: the node drops cached files untouched for 10 min


# ------------------------------------------------------------------------------------------------------------------- caps
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pinned_exact(freeze, sha, relpath):
    """True only if FREEZE has a line that is exactly '<sha>  <relpath>' (whitespace-trimmed; full 64-hex sha; same normalised path).
    Stricter than a substring grep (guard 00:30 M3): a struck-through, commented or '<path>.old' line never counts."""
    if not os.path.exists(freeze):
        return False
    for line in open(freeze, errors="replace"):
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", line.strip())
        if m and m.group(1) == sha and os.path.normpath(m.group(2)) == os.path.normpath(relpath):
            return True
    return False


def parse_caps_text(text):
    """-> (caps {key: float}, signed line or None, problems [..]). Lines 'KEY: value' with KEY in capitals are machine lines."""
    caps, signed, bad, seen = {}, [], [], set()
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        m = re.match(r"^([A-Z][A-Z0-9_]*):\s*(.*?)\s*$", line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k == "SIGNED":
            signed.append(v); continue
        if k not in CAP_KEYS:
            bad.append(f"unknown key {k!r} (allowed: {', '.join(CAP_KEYS)}, SIGNED)"); continue
        if k in seen:
            bad.append(f"{k} given twice"); continue
        seen.add(k)
        try:
            x = float(v)
        except ValueError:
            bad.append(f"{k}: {v!r} is not a number"); continue
        if not (math.isfinite(x) and x > 0):
            bad.append(f"{k}: {v!r} must be positive and finite"); continue
        caps[k] = x
    # owner 29 Nov ~05:45 UTC (relayed): the owner's signature counts as the caps signature, like Astra's
    good_sig = [s for s in signed if re.match(r"^(Astra|owner)\s+\S+", s)]
    if not good_sig:
        bad.append("no 'SIGNED: Astra <date>' or 'SIGNED: owner <date>' line")
    if len(signed) != len(good_sig):
        bad.append(f"a SIGNED line not by Astra or the owner: {[s for s in signed if s not in good_sig]}")
    for k in REQUIRED_KEYS:
        if k not in caps and not any(b.startswith(k) for b in bad):
            bad.append(f"{k} missing")
    return caps, (good_sig[0] if good_sig else None), bad


def load_caps(path=CAPS_FILE, freeze=FREEZE):
    """-> (ok, caps record, why). caps record: {total_h, replay_h, train_budget_h, source, sha256, signed}."""
    base = {"total_h": DEFAULT_CAPS["S1_TOTAL_CAP_H"], "replay_h": DEFAULT_CAPS["REPLAY_CAP_H"], "train_budget_h": DEFAULT_CAPS["S1_TRAIN_BUDGET_H"],
            "path": path, "freeze": freeze}
    if not os.path.lexists(path):
        return True, {**base, "source": f"default ({path} absent)", "sha256": None, "signed": None}, "no caps file: the current caps"
    if os.path.islink(path) or not os.path.isfile(path):
        return False, {**base, "source": "REFUSED"}, f"{path} is a symlink or not a regular file"
    sha = sha256_file(path)
    caps, signed, bad = parse_caps_text(open(path, errors="replace").read())
    if not pinned_exact(freeze, sha, path):
        bad.insert(0, f"{path} (sha256 {sha}) is not pinned in {freeze} as '<sha256>  {path}'")
    rec = {**base, "source": path, "sha256": sha, "signed": signed}
    if not bad:
        rec.update(total_h=caps["S1_TOTAL_CAP_H"], replay_h=caps["REPLAY_CAP_H"], train_budget_h=caps.get("S1_TRAIN_BUDGET_H", DEFAULT_CAPS["S1_TRAIN_BUDGET_H"]))
        if rec["replay_h"] > rec["total_h"]:
            bad.append(f"REPLAY_CAP_H {rec['replay_h']} > S1_TOTAL_CAP_H {rec['total_h']}")
        if rec["total_h"] > rec["train_budget_h"]:
            bad.append(f"S1_TOTAL_CAP_H {rec['total_h']} > S1_TRAIN_BUDGET_H {rec['train_budget_h']}")
        if rec["train_budget_h"] > TRAINER_MAX_H:
            bad.append(f"S1_TRAIN_BUDGET_H {rec['train_budget_h']} > {TRAINER_MAX_H} (the frozen trainer's --budget_hours limit)")
    if bad:
        return False, {**rec, "source": "REFUSED", "total_h": None, "replay_h": None, "train_budget_h": None}, "; ".join(bad)
    return True, rec, f"signed caps file {path} (sha256 {sha[:16]}, pinned)"


# ------------------------------------------------------------------------------------------------------------- slurm reads
def parse_slurm_time(t):
    """Slurm %l / %L / --time text -> seconds, or None (UNLIMITED / NOT_SET / INVALID / empty / malformed / zero).
    Forms: 'D-HH:MM:SS', 'D-HH:MM', 'D-HH', 'HH:MM:SS', 'MM:SS', 'MM' (squeue prints minutes:seconds below one hour)."""
    t = (t or "").strip()
    if not t or not any(c.isdigit() for c in t):
        return None
    try:
        d, _, h = t.rpartition("-")
        days = int(d) if d else 0
        p = [int(x) for x in h.split(":")]
        if days < 0 or any(x < 0 for x in p):
            return None
        if d:   # days given: H, H:M, H:M:S
            if len(p) > 3:
                return None
            p = p + [0] * (3 - len(p))
            s = days * 86400 + p[0] * 3600 + p[1] * 60 + p[2]
        else:   # no days: M, M:S, H:M:S
            if len(p) == 1:
                s = p[0] * 60
            elif len(p) == 2:
                s = p[0] * 60 + p[1]
            elif len(p) == 3:
                s = p[0] * 3600 + p[1] * 60 + p[2]
            else:
                return None
    except ValueError:
        return None
    return s if s > 0 else None


def parse_end_time(txt, now=None):
    """squeue %e ('2026-11-29T03:21:00', local time) -> seconds from now to then, or None"""
    try:
        t_end = time.mktime(time.strptime((txt or "").strip(), "%Y-%m-%dT%H:%M:%S"))
    except (ValueError, OverflowError):
        return None
    left = t_end - (time.time() if now is None else now)
    return int(left) if left > 0 else None


def _squeue(args):
    try:
        r = subprocess.run(["squeue"] + args, capture_output=True, text=True, timeout=60)
        return r.stdout if r.returncode == 0 else None
    except Exception:  # noqa: BLE001  (no squeue on this host, timeout)
        return None


def job_times(job):
    """the running job's time LEFT now (%L, else end %e - now) and its whole limit (%l) as squeue reports them"""
    out = _squeue(["-h", "-j", str(job), "-o", "%L|%l|%e"])
    if not out or not out.strip():
        return {"time_left_text": "<squeue failed or no such job>", "time_left_s": None, "time_limit_text": None, "time_limit_s": None,
                "end_text": None, "left_from": None}
    f = (out.strip().splitlines()[0].split("|") + ["", "", ""])[:3]
    left, src = parse_slurm_time(f[0]), "squeue %L"
    if left is None:
        left, src = parse_end_time(f[2]), "squeue %e - now"
    return {"time_left_text": f[0], "time_left_s": left, "time_limit_text": f[1], "time_limit_s": parse_slurm_time(f[1]), "end_text": f[2],
            "left_from": src if left is not None else None}


def running_warmers(node=None):
    """job ids of venv warmers (job name venv-warm) RUNNING on this node now -> (ids, note)"""
    node = (node or socket.gethostname()).split(".")[0]
    out = _squeue(["-h", "-n", WARM_NAME, "-t", "RUNNING", "-o", "%i %N"])
    if out is None:
        return [], "squeue failed: no warmer could be listed"
    ids = [w[0] for w in (l.split() for l in out.splitlines()) if len(w) == 2 and w[1].split(".")[0] == node]
    return ids, f"{len(ids)} venv warmer(s) running on {node}"


def partition_limit(partition=None):
    """-> (name, limit text, seconds or None) of the given partition or the default one (sinfo marks it with '*')"""
    try:
        r = subprocess.run(["sinfo", "-h", "-o", "%P %l"], capture_output=True, text=True, timeout=60)
        rows = [l.split() for l in r.stdout.splitlines() if len(l.split()) == 2] if r.returncode == 0 else []
    except Exception:  # noqa: BLE001
        rows = []
    for name, lim in rows:
        if (partition and name.rstrip("*") == partition) or (not partition and name.endswith("*")):
            return name.rstrip("*"), lim, parse_slurm_time(lim)
    return partition, None, None


def ledger_h(path, now=None):
    from mrv import wan_plan as WP   # frozen (council/FREEZE-s1.md): read only
    return sum(WP.Ledger.charge_h(j, now) for j in WP.Ledger.read(path).values())


# ------------------------------------------------------------------------------------------------------- warmed start-ups
def job_of_path(path):
    """the Slurm job id at the end of a run / job folder name (runs/wan_ctest_detD1_3758123 -> '3758123'), or None"""
    import re as _re
    m = _re.search(r"_(\d+)$", os.path.basename(os.path.normpath(os.path.dirname(path) if path.endswith(".json") else path)))
    return m.group(1) if m else None


def warm_rule(job, warm_glob=WARM_GLOB, root="runs", t_hints=()):
    """Fable 00:30 (c)1: may a start-up of job `job` feed a price? -> (usable, note).
    warmed_by = warmers (runs/venv_warm/<w>.json) whose until_job is this job, or whose active window [t_start, t_last + 600 s]
    covers the job's billing start (budget.json when_epoch) or any time hint (the run log's mtime). declared = venv_warm_jobs in the
    job's own records (runs/*_<job>/budget.json). Usable only if every warmer in warmed_by is declared. No warmer near it -> usable."""
    import glob as _glob
    job = None if job is None else str(job)
    declared, times = set(), list(t_hints)
    if job:
        for b in _glob.glob(os.path.join(root, f"*_{job}", "budget.json")):
            try:
                j = json.load(open(b))
            except Exception:  # noqa: BLE001
                continue
            declared |= {str(x) for x in (j.get("venv_warm_jobs") or [])}
            if isinstance(j.get("when_epoch"), (int, float)):
                times.append(j["when_epoch"])
    warmed = set()
    for w in _glob.glob(warm_glob):
        try:
            r = json.load(open(w))
        except Exception:  # noqa: BLE001
            continue
        wid = str(r.get("warm_job") or os.path.splitext(os.path.basename(w))[0])
        t0, t1 = r.get("t_start"), r.get("t_last") or r.get("t_end") or r.get("t_start")
        hit = job is not None and str(r.get("until_job")) == job
        if not hit and isinstance(t0, (int, float)) and isinstance(t1, (int, float)):
            hit = any(t0 <= t <= t1 + WARM_KEEP_S for t in times if isinstance(t, (int, float)))
        if hit:
            warmed.add(wid)
    if not warmed and not declared:
        return True, "no venv warmer near this run"
    if warmed - declared:
        return False, f"warmed by venv warmer(s) {sorted(warmed - declared)} not named in job {job}'s record (runs/*_{job}/budget.json venv_warm_jobs): Fable 00:30 (c)1"
    return True, f"warmed by {sorted(warmed | declared)}, named in job {job}'s record"


# ------------------------------------------------------------------------------------------------------------------ checks
def budget_check(left_s, used_h, cap_h=CAP_H):
    """-> (ok, record). Fable 00:30 (a)5: ok only if the job's time LEFT at the moment the billed heartbeat is about to start fits in
    what is left of the cap (the unbilled tests and checks already run are not billed, so they are not counted)."""
    left = cap_h - used_h
    rec = {"cap_h": cap_h, "ledger_h": round(used_h, 4), "left_h": round(left, 4),
           "time_left_s": left_s, "time_left_h": None if left_s is None else round(left_s / 3600, 4)}
    if left_s is None:
        return False, {**rec, "why": "the job's time left could not be read (UNLIMITED / not set / squeue failed): refuse"}
    ok = left_s / 3600 <= left + 1e-9
    return ok, {**rec, "why": (f"time left at billing start {left_s / 3600:.4f} h <= {cap_h} - ledger {used_h:.4f} = {left:.4f} h" if ok else
                               f"time left at billing start {left_s / 3600:.4f} h > {cap_h} - ledger {used_h:.4f} = {left:.4f} h left: this job could bill past the S1 cap")}


def submit_check(time_s, part_s, used_h, budget_h):
    """-> (ok, why) for one production train job's --time"""
    if time_s is None:
        return False, "--time is not a readable Slurm time"
    if part_s is None:
        return False, "the partition's time limit could not be read (sinfo): refuse"
    if time_s > part_s:
        return False, f"--time {time_s / 3600:.3f} h > the partition limit {part_s / 3600:.3f} h"
    left = budget_h - used_h
    if time_s / 3600 > left + 1e-9:
        return False, f"--time {time_s / 3600:.3f} h > S1_TRAIN_BUDGET_H {budget_h} - ledger {used_h:.4f} = {left:.4f} h left"
    return True, f"--time {time_s / 3600:.3f} h <= partition {part_s / 3600:.3f} h and <= {budget_h} - ledger {used_h:.4f} = {left:.4f} h"


def gate_records(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path, errors="replace"):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def resume_scope(path, key=GATE_KEY):
    """-> 'full' (a resume_test PASS without scope for the key), 'job1' (only scoped PASS lines), or None (no PASS)"""
    ps = [r for r in gate_records(path) if r.get("kind") == "resume_test" and r.get("status") == "PASS" and str(r.get("gate_key", "")).startswith(key)]
    if any("scope" not in r for r in ps):
        return "full"
    return "job1" if ps else None


def scope_check(path, jobs, key=GATE_KEY):
    s = resume_scope(path, key)
    if jobs <= 1:
        return True, s, ("one job: the frozen trainer checks the gate registry itself" + (" (scoped 'job 1 only' resume PASS: one job allowed)" if s == "job1" else ""))
    if s == "full":
        return True, s, f"a full (unscoped) resume_test PASS for {key} is on record"
    return False, s, (f"--jobs {jobs} refused: the only resume_test PASS for {key} is the scoped 'job 1 only' line (never a full G1-G6 PASS)" if s == "job1"
                      else f"--jobs {jobs} refused: no full resume_test PASS for {key} in {path}")


def staged_check(restore_json):
    """-> (ok, source or reason)"""
    try:
        j = json.load(open(restore_json))
    except Exception as e:  # noqa: BLE001
        return False, f"no readable restore record {restore_json} ({type(e).__name__})"
    s = j.get("wan_source")
    return s == STAGED, s


def selftest():
    res = []
    t = lambda name, cond: res.append((name, bool(cond)))
    t("slurm time forms", parse_slurm_time("1:30:00") == 5400 and parse_slurm_time("30:00") == 1800 and parse_slurm_time("2-00:00:00") == 172800
      and parse_slurm_time("45") == 2700 and parse_slurm_time("1-2") == 93600 and parse_slurm_time("1-02:30") == 95400)
    t("unreadable limits -> None", all(parse_slurm_time(x) is None for x in ("UNLIMITED", "NOT_SET", "INVALID", "", None, "1:2:3:4", "a:b", "0:00")))
    t("end time - now", parse_end_time("2026-11-29T03:00:00", time.mktime(time.strptime("2026-11-29T02:00:00", "%Y-%m-%dT%H:%M:%S"))) == 3600
      and parse_end_time("N/A") is None and parse_end_time("2026-11-29T01:00:00", time.mktime(time.strptime("2026-11-29T02:00:00", "%Y-%m-%dT%H:%M:%S"))) is None)
    t("fits: 1:30 left with 1.6805 left of the cap", budget_check(5400, 5.8195)[0])
    t("does not fit: 1:45 left with 1.6805 left", not budget_check(6300, 5.8195)[0])
    t("exactly the budget left fits", budget_check(3600, 6.5)[0])
    t("unreadable time left refuses", not budget_check(None, 0.0)[0])
    t("a raised cap is used: 1:45 left fits under 7.8", budget_check(6300, 5.8195, 7.8)[0])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        json.dump({"wan_source": STAGED}, open(p, "w"))
        a_ = staged_check(p)[0]
        json.dump({"wan_source": "HF cache (fallback: stage unloadable)"}, open(p, "w"))
        b_ = staged_check(p)[0]
        json.dump({}, open(p, "w"))
        c_ = staged_check(p)[0]
        led = os.path.join(d, "l.jsonl")
        now = time.time()
        open(led, "w").write("\n" + json.dumps({"job": "alloc-1", "kind": "alloc_x", "t0": now - 7200, "t": now - 3600, "note": "end"}) + "\n\n")
        lh = ledger_h(led, now)
        cf, fz = os.path.join(d, "S1-caps.md"), os.path.join(d, "FREEZE.md")
        open(fz, "w").write("```\n```\n")
        absent = load_caps(cf, fz)
        good = "# caps\nS1_TOTAL_CAP_H: 7.8\nREPLAY_CAP_H: 1.9\nSIGNED: Astra 2026-11-29\n"
        open(cf, "w").write(good)
        unpinned = load_caps(cf, fz)
        open(fz, "w").write(f"```\n{sha256_file(cf)}  {cf}\n```\n")
        pinned = load_caps(cf, fz)
        open(fz, "w").write(f"```\n~~{sha256_file(cf)}  {cf}~~ REVOKED\n{sha256_file(cf)}  {cf}.old\n```\n")
        struck = load_caps(cf, fz)
        cases = {}
        for nm, txt in (("unsigned", "S1_TOTAL_CAP_H: 7.8\nREPLAY_CAP_H: 1.9\n"), ("signed by someone else", "S1_TOTAL_CAP_H: 7.8\nREPLAY_CAP_H: 1.9\nSIGNED: Fable 2026-11-29\n"),
                        ("typo key", "S1_TOTAL_CAP: 9\nS1_TOTAL_CAP_H: 7.8\nREPLAY_CAP_H: 1.9\nSIGNED: Astra 2026-11-29\n"),
                        ("replay > total", "S1_TOTAL_CAP_H: 1.5\nREPLAY_CAP_H: 1.9\nSIGNED: Astra 2026-11-29\n"),
                        ("missing replay cap", "S1_TOTAL_CAP_H: 7.8\nSIGNED: Astra 2026-11-29\n"), ("negative", "S1_TOTAL_CAP_H: -1\nREPLAY_CAP_H: 1\nSIGNED: Astra x\n"),
                        ("twice", "S1_TOTAL_CAP_H: 7.8\nS1_TOTAL_CAP_H: 9\nREPLAY_CAP_H: 1.9\nSIGNED: Astra 2026-11-29\n"),
                        ("train budget > 24", "S1_TOTAL_CAP_H: 7.8\nREPLAY_CAP_H: 1.9\nS1_TRAIN_BUDGET_H: 30\nSIGNED: Astra 2026-11-29\n")):
            open(cf, "w").write(txt); open(fz, "w").write(f"```\n{sha256_file(cf)}  {cf}\n```\n")
            cases[nm] = load_caps(cf, fz)[0]
        open(cf, "w").write(good); open(fz, "w").write(f"```\n{sha256_file(cf)}  {cf}\n```\n"); open(cf, "a").write("\n")
        edited = load_caps(cf, fz)[0]
        os.remove(cf); real = os.path.join(d, "real.md"); open(real, "w").write(good); os.symlink(real, cf)
        open(fz, "w").write(f"```\n{sha256_file(real)}  {cf}\n```\n")
        link = load_caps(cf, fz)[0]
        gp = os.path.join(d, "gates.jsonl")
        open(gp, "w").write("\n" + json.dumps({"kind": "resume_test", "gate_key": GATE_KEY, "status": "PASS", "scope": "job 1 only"}) + "\n")
        sc1 = (scope_check(gp, 1)[0], scope_check(gp, 2)[0])
        open(gp, "a").write("\n" + json.dumps({"kind": "resume_test", "gate_key": GATE_KEY, "status": "PASS", "adjudicated": True}) + "\n")
        sc2 = scope_check(gp, 2)[0]
    t("staged folder -> ok; HF-cache fallback / missing field -> refused", a_ and not b_ and not c_)
    t("missing restore record -> refused", not staged_check("/nonexistent/restore.json")[0])
    t("ledger read with mrv.wan_plan.Ledger (one ended 1 h job, blank lines skipped)", abs(lh - 1.0) < 1e-6)
    t("caps file absent -> the current caps 7.5 / 1.0 / 24", absent[0] and (absent[1]["total_h"], absent[1]["replay_h"], absent[1]["train_budget_h"]) == (7.5, 1.0, 24.0))
    t("caps file signed but NOT pinned -> refused", not unpinned[0])
    t("caps file signed AND pinned -> honoured (7.8 / 1.9)", pinned[0] and pinned[1]["total_h"] == 7.8 and pinned[1]["replay_h"] == 1.9)
    t("caps file with only a struck-through / '.old' pin line -> refused", not struck[0])
    t("caps file unsigned / not Astra / typo key / replay > total / missing key / negative / twice / budget > 24 -> refused", not any(cases.values()))
    t("caps file edited after its pin -> refused; a symlink -> refused", not edited and not link)
    t("scope: a 'job 1 only' PASS allows one job, refuses --jobs 2; a full PASS beside it allows --jobs 2", sc1 == (True, False) and sc2)
    t("submit --time: over the partition / over the budget / unreadable -> refused; fits -> ok",
      submit_check(43200, 172800, 7.7, 24.0)[0] and not submit_check(43200, 36000, 7.7, 24.0)[0] and not submit_check(43200, 172800, 13.0, 24.0)[0]
      and not submit_check(None, 172800, 0, 24.0)[0] and not submit_check(43200, None, 0, 24.0)[0])
    return all(ok for _, ok in res), res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["caps", "budget", "staged", "submit", "scope", "selftest"])
    p.add_argument("--job", default=os.environ.get("SLURM_JOB_ID", ""))
    p.add_argument("--time_left", default=None, help="tests only: instead of squeue %%L")
    p.add_argument("--ledger", default=LEDGER); p.add_argument("--ledger_h", type=float, default=None, help="tests only: instead of the ledger")
    p.add_argument("--caps", default=CAPS_FILE); p.add_argument("--freeze", default=FREEZE)
    p.add_argument("--report", action="store_true")
    p.add_argument("--restore", default=""); p.add_argument("--out", default="")
    p.add_argument("--time", default="12:00:00", help="submit: the production train job's --time"); p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--partition", default=None); p.add_argument("--gates", default=GATES); p.add_argument("--gate_key", default=GATE_KEY)
    a = p.parse_args(argv)
    if a.cmd == "selftest":
        ok, res = selftest()
        for name, good in res:
            print(f"S1_GUARDS_SELFTEST {'ok' if good else 'FAIL'} {name}")
        print("S1_GUARDS_SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    if a.cmd == "staged":
        ok, s = staged_check(a.restore)
        print("restore wan source:", s)   # the replay forecast reads this line from the job log (staged-folder restores only)
        print("S1_GUARD staged", "ok" if ok else f"REFUSED: the restore did not build Wan from the staged scratch folder ({s})")
        return 0 if ok else 3
    if a.cmd == "scope":
        ok, s, why = scope_check(a.gates, a.jobs, a.gate_key)
        print("S1_GUARD scope", "ok" if ok else "REFUSED", json.dumps({"resume_pass": s, "jobs": a.jobs, "why": why}))
        return 0 if ok else 2
    cok, caps, cwhy = load_caps(a.caps, a.freeze)
    print("S1_CAPS", "ok" if cok else "REFUSED", json.dumps({**caps, "why": cwhy}))
    if a.cmd == "caps":
        return 0 if cok else 2
    if not cok:
        print(f"S1_GUARD {a.cmd} REFUSED: the caps file is refused ({cwhy}); nothing billed / submitted")
        return 3 if (a.cmd == "budget" and a.report) else 2
    used = a.ledger_h if a.ledger_h is not None else ledger_h(a.ledger)
    if a.cmd == "submit":
        name, ptxt, part_s = partition_limit(a.partition)
        t_s = parse_slurm_time(a.time)
        ok, why = submit_check(t_s, part_s, used, caps["train_budget_h"])
        print("S1_GUARD submit", "ok" if ok else "REFUSED", json.dumps({"time": a.time, "time_s": t_s, "partition": name, "partition_limit": ptxt, "ledger_h": round(used, 4),
                                                                      "train_budget_h": caps["train_budget_h"], "caps_source": caps["source"], "why": why}))
        return 0 if ok else 2
    if a.time_left is not None:
        jt = {"time_left_text": a.time_left, "time_left_s": parse_slurm_time(a.time_left), "time_limit_text": None, "time_limit_s": None, "end_text": None,
              "left_from": "--time_left"}
        warm, wnote = [], "not listed (--time_left test input)"
    else:
        jt = job_times(a.job) if a.job else {"time_left_text": "<no job id>", "time_left_s": None, "time_limit_text": None, "time_limit_s": None,
                                             "end_text": None, "left_from": None}
        warm, wnote = running_warmers()
    ok, rec = budget_check(jt["time_left_s"], used, caps["total_h"])
    rec.update(job=a.job or None, **{k: v for k, v in jt.items() if k != "time_left_s"}, ledger=a.ledger if a.ledger_h is None else "--ledger_h",
               caps=caps, replay_cap_h=caps["replay_h"], venv_warm_jobs=warm, venv_warm_note=wnote,
               when_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), when_epoch=round(time.time(), 1), ok=ok)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(rec, open(a.out, "w"), indent=1)
    print("S1_GUARD budget", "ok" if ok else "REFUSED", json.dumps(rec))
    if a.report:
        return 0 if jt["time_left_s"] is not None else 3
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
