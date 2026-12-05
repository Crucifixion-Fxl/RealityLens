"""S1 resume control VERDICT (CPU), per council/s1-resume-r1-sign-astra.md (signed) and the builder amendment: NO adjudicated PASS of
any kind. Refuses unless its own sha256, scripts/wan_restore_check.py's, scripts/wan_resume_summary.py's and mrv/wan_resume_ctl.py's
are pinned in council/FREEZE-s1.md (Neon-verified before the job).
  1 the FROZEN checker (scripts/wan_resume_check.py, subprocess, WITHOUT --gates) on every pair, each JSON saved: F1..F4 vs A1,
    A1 vs A2, A vs A1, A vs A2, B vs A1, B vs A2 (A / B = the old legs of 3757188, untouched);
  2 uncapped per-family counts of every pair and the five-endpoint distances (A1's continuation and F1..F4 at update 16) by
    re-reading the checkpoints (scripts/wan_resume_summary.py logic);
  3 verdict (mrv.wan_resume_ctl.verdict): only if the restore check passed AND update-9 inputs / lr match AND all four forks pass
    the frozen checker vs A1, the frozen checker is run ONCE more WITH --gates on F1 vs A1, so the frozen code itself appends the
    plain resume_test PASS (PASS). Otherwise nothing is appended and the line is FAIL_RESTORE (restore / update-9 / structural /
    non-finite), DIAGNOSE (A1's continuation uniquely the farthest of the five by Astra's max-over-tensors ratio, mean of four
    distances, strict unique maximum) or INCONCLUSIVE (every other case, ties included). Production on DIAGNOSE / INCONCLUSIVE: no.
Writes <dir>/verdict.json (all checker JSONs, all four fork results, summaries) and prints RESUME_CONTROL_VERDICT.
  python scripts/wan_resume_control_verdict.py --job <control job id>
"""
import argparse, hashlib, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_resume_ctl as RC

PINNED = ("scripts/wan_resume_control_verdict.py", "scripts/wan_restore_check.py", "scripts/wan_resume_summary.py", "mrv/wan_resume_ctl.py")


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def frozen_check(a_ck, b_ck, gates=""):
    cmd = [sys.executable, "scripts/wan_resume_check.py", a_ck, b_ck] + (["--gates", gates] if gates else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESUME_CHECK ")), None)
    js = json.loads(line.split(" ", 1)[1]) if line else {"error": (r.stdout + r.stderr)[-500:]}
    js["rc"] = r.returncode
    return js


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, help="control allocation id (dirs runs/wan_ctest_ctl{A1,A2,F1..F4}_<job>, runs/wan_resume_control_<job>)")
    p.add_argument("--old", default="3757188", help="job of the original leg A / leg B")
    p.add_argument("--gates", default="runs/wan_gates/gates.jsonl")
    p.add_argument("--freeze", default="council/FREEZE-s1.md")
    p.add_argument("--root", default="runs")
    a = p.parse_args(argv)
    miss = [f for f in PINNED if not RC.pinned(a.freeze, sha(f), f)]
    if miss:
        print("RESUME_CONTROL_VERDICT REFUSED: not pinned in", a.freeze, miss); return 2
    J, R = a.job, a.root
    D = f"{R}/wan_resume_control_{J}"
    ck = {"A1": f"{R}/wan_ctest_ctlA1_{J}/ckpt.pt", "A2": f"{R}/wan_ctest_ctlA2_{J}/ckpt.pt",
          **{f"F{i}": f"{R}/wan_ctest_ctlF{i}_{J}/ckpt.pt" for i in range(1, 5)},
          "A": f"{R}/wan_ctest_resA_{a.old}/ckpt.pt", "B": f"{R}/wan_ctest_resB_{a.old}/ckpt.pt"}
    rst = json.load(open(f"{D}/restore.json")) if os.path.exists(f"{D}/restore.json") else {"ok": False, "why": ["no restore record"]}
    u9 = json.load(open(f"{D}/update9.json")) if os.path.exists(f"{D}/update9.json") else {"ok": False, "why": ["no update-9 record"]}
    restore_ok = bool(rst.get("ok")) and rst.get("restore_check_sha256") == sha("scripts/wan_restore_check.py")
    update9_ok = bool(u9.get("ok")) and u9.get("restore_check_sha256") == sha("scripts/wan_restore_check.py")
    present = {k: os.path.exists(v) for k, v in ck.items()}
    pairs = [("A1", f"F{i}") for i in range(1, 5)] + [("A1", "A2"), ("A", "A1"), ("A", "A2"), ("B", "A1"), ("B", "A2")]
    checks = {f"{x}_vs_{y}": (frozen_check(ck[x], ck[y]) if present[x] and present[y] else {"error": "missing checkpoint", "PASS": False})
              for x, y in pairs}
    fork_checks = [checks[f"A1_vs_F{i}"] for i in range(1, 5)]
    import torch
    cache = {}
    load = lambda f: cache.setdefault(f, torch.load(f, map_location="cpu", weights_only=False))
    summary, five, nonfinite = {}, None, False
    import importlib.util as _u
    spec = _u.spec_from_file_location("wan_resume_summary", "scripts/wan_resume_summary.py"); SM = _u.module_from_spec(spec); spec.loader.exec_module(SM)
    if all(present[k] for k in ("A1", "F1", "F2", "F3", "F4")):
        summary = SM.summarize([(x, ck[x], y, ck[y]) for x, y in pairs if present[x] and present[y]], load)
        nonfinite = any(c.get("nonfinite") for v in summary.values() for c in v["families"].values())
        names = ["A1", "F1", "F2", "F3", "F4"]
        dist = {(i, j): RC.distance(load(ck[i]), load(ck[j])) for k_, i in enumerate(names) for j in names[k_ + 1:]}
        five = RC.five_way(dist, names, "A1")
        five["distances"] = {f"{i}-{j}": v for (i, j), v in dist.items()}
    v, why = RC.verdict(restore_ok, update9_ok, fork_checks, nonfinite, five)
    appended = None
    if v == "PASS_ELIGIBLE":  # the frozen checker appends the plain PASS itself (F1 vs A1, once)
        g = frozen_check(ck["A1"], ck["F1"], gates=a.gates)
        appended = {"checker": g, "pass_appended_by_frozen_checker": bool(g.get("PASS"))}
        v = "PASS" if g.get("PASS") else "INCONCLUSIVE"
    out = {"verdict": v, "why": why, "restore": rst, "update9": u9, "restore_ok": restore_ok, "update9_ok": update9_ok, "present": present,
           "frozen_checks": checks, "fork_results_preserved": {f"F{i}": checks[f"A1_vs_F{i}"] for i in range(1, 5)}, "summary": summary,
           "five_way": five, "appended": appended, "pinned": {f: sha(f) for f in PINNED}, "job": J}
    os.makedirs(D, exist_ok=True)
    json.dump(out, open(f"{D}/verdict.json", "w"), indent=1, default=str)
    print("RESUME_CONTROL_VERDICT", v, json.dumps({"why": why, "five_scores": (five or {}).get("scores"),
                                                    "fork_pass": [c.get("PASS") for c in fork_checks]}, default=str))
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
