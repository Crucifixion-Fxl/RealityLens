"""C7 stage-rehearsal verdict with the amended stage-in line (council/review-20261128-1930-fable.md (a4) + the main thread's ruling:
a slow stage-in is a COST, not a stop). Wraps mrv.wan_scratch.rehearsal_verdict (unchanged: that module is bound by the replay's
dry-run record) and drops "p1_mb_s_ge_55" from the pass condition: the rate is RECORDED with its band (>= 55 signed line met;
45-55 cost: forecasts redone at the measured rate; < 45 flagged for council) and the forecasts are charged with it. The other
signed lines stand: process 2 reused every file (0 re-copied, cold false), re-hash <= 5 min, no OOM, peak <= the request.
  python scripts/wan_stage_verdict.py --p1 p1.json --p2 p2.json [--sample mem_sample.json] --out verdict.json
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def verdict(p1, p2, sample=None):
    from mrv import wan_scratch as SC
    _, rec = SC.rehearsal_verdict(p1, p2, sample=sample)
    lines = dict(rec["lines"])
    info = lines.pop("p1_mb_s_ge_55")
    mb = p1.get("mb_s")
    band = None if not isinstance(mb, (int, float)) else ("signed line met (>= 55)" if mb >= 55 else "cost (45-55): forecasts at the measured rate"
                                                           if mb >= 45 else "below 45: flag to council (cost, not a stop)")
    ok = all(lines.values())
    return ok, {**rec, "lines": lines, "informational": {"p1_mb_s_ge_55": info, "mb_s": mb, "band": band}}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--p1", required=True); p.add_argument("--p2", required=True); p.add_argument("--sample", default=""); p.add_argument("--out", default="")
    a = p.parse_args(argv)
    smp = json.load(open(a.sample)) if a.sample and os.path.exists(a.sample) else None
    ok, rec = verdict(json.load(open(a.p1)), json.load(open(a.p2)), smp)
    if a.out:
        json.dump({"pass": ok, **rec}, open(a.out, "w"), indent=1, default=str)
    print("STAGE_REHEARSAL", "PASS" if ok else "FAIL", json.dumps(rec, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
