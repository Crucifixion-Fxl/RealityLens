"""Pin helper (Fable 22:30 O1: "Neon pins both chains"). CPU, read-only: it NEVER writes council/FREEZE-s1.md (pins are added by the
lead after Neon verifies). NEW file.
For each file given (or a named set), prints a FREEZE-s1.md-style line '<full sha256>  <path>' and its state against the current
FREEZE file:  PINNED (the same sha is listed for that path) | STALE (the path is listed with another sha: the file changed after
its pin) | UNPINNED (not listed). --block prints just the ``` block to paste. Exit 0 if every file is PINNED, 1 otherwise,
2 if a file is missing.
Named sets (--set): the files the S1 gate's own refusals check (every file whose pin or dry-run binding gates a billed step):
  replay   : slurm/wan_det_resume.sh pin loop + scripts/wan_det_dryrun.py HELPERS
  control  : slurm/wan_resume_control.sh pin loop + scripts/wan_resume_dryrun.py HELPERS
  adjudicator: scripts/wan_resume_adjudicate2.py INPUTS (it refuses unless each is pinned)
  s1gate   : the union of the three + the two price tools that set GO and --time for the billed replay / forks (guard 23:30 M4:
             scripts/wan_replay_forecast.py, scripts/wan_fork_forecast.py) + the production submit (slurm/wan_s1_submit.sh, merged in
             93238a9: its --jobs 1 / --no-requeue / countersign refusals are the gate's lock on a restart)
  s2timing : slurm/wan_s2_timing.sh pin loop + scripts/wan_s2_dryrun.py HELPERS (guard 23:30 M3: the S2 job now refuses unless each
             is pinned)
  python scripts/wan_pin.py --set s1gate            |   python scripts/wan_pin.py scripts/a.py scripts/b.py --block
"""
import argparse, hashlib, importlib.util, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREEZE = "council/FREEZE-s1.md"


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def freeze_lines(path=FREEZE):
    """-> {path: [sha, ...]} from every '<64 hex>  <path>' line of the FREEZE file"""
    out = {}
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            m = re.match(r"^([0-9a-f]{64})\s+(\S+)\s*$", line.strip())
            if m:
                out.setdefault(os.path.normpath(m.group(2)), []).append(m.group(1))
    return out


def state(f, listed):
    s = sha(f)
    have = listed.get(os.path.normpath(f), [])
    return s, ("PINNED" if s in have else ("STALE" if have else "UNPINNED"))


def _mod(path, name):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def shell_pin_loop(script):
    """the files a slurm script's pin loop checks ('for f in <files>; do ... pinned' with backslash continuations)"""
    src = open(os.path.join(ROOT, script)).read().replace("\\\n", " ")
    files = []
    for m in re.finditer(r"for f in ([^;]+); do", src):
        files += [w for w in m.group(1).split() if "/" in w and not w.startswith("$")]
    return files


S1GATE_EXTRA = ("scripts/wan_replay_forecast.py", "scripts/wan_fork_forecast.py", "slurm/wan_s1_submit.sh")
SETS = ("replay", "control", "adjudicator", "s1gate", "s2timing")


def named(setname):
    sets = {}
    sets["replay"] = shell_pin_loop("slurm/wan_det_resume.sh") + list(_mod("scripts/wan_det_dryrun.py", "_dd").HELPERS)
    sets["control"] = shell_pin_loop("slurm/wan_resume_control.sh") + list(_mod("scripts/wan_resume_dryrun.py", "_rd").HELPERS)
    sets["adjudicator"] = list(_mod("scripts/wan_resume_adjudicate2.py", "_adj").INPUTS)
    sets["s1gate"] = sets["replay"] + sets["control"] + sets["adjudicator"] + list(S1GATE_EXTRA)
    sets["s2timing"] = shell_pin_loop("slurm/wan_s2_timing.sh") + list(_mod("scripts/wan_s2_dryrun.py", "_sd").HELPERS)
    out, seen = [], set()
    for f in sets[setname]:
        if f not in seen:
            seen.add(f); out.append(f)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*"); p.add_argument("--set", choices=SETS, default=None)
    p.add_argument("--freeze", default=FREEZE); p.add_argument("--block", action="store_true", help="print only the ``` block to paste")
    a = p.parse_args(argv)
    os.chdir(ROOT)
    files = (named(a.set) if a.set else []) + [f for f in a.files]
    if not files:
        p.error("give files or --set")
    miss = [f for f in files if not os.path.isfile(f)]
    if miss:
        print("PIN MISSING", miss)
        return 2
    listed = freeze_lines(a.freeze)
    rows = [(f,) + state(f, listed) for f in files]
    if a.block:
        print("```"); [print(f"{s}  {f}") for f, s, _ in rows]; print("```")
    else:
        for f, s, st in rows:
            print(f"{s}  {f}    # {st}")
        n = {k: sum(1 for r in rows if r[2] == k) for k in ("PINNED", "STALE", "UNPINNED")}
        print(f"PIN_SUMMARY {len(rows)} files: {n['PINNED']} pinned, {n['STALE']} stale, {n['UNPINNED']} unpinned (against {a.freeze}; this tool never edits it)")
    return 0 if all(r[2] == "PINNED" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
