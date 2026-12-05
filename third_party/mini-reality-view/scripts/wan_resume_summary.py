"""S1 resume control: UNCAPPED per-family comparison of trainer checkpoints (CPU). The frozen checker prints at most 20 failing
tensors; this re-reads the checkpoints and counts every tensor, per family (weights / exp_avg / exp_avg_sq), with the frozen
checker's tolerance (rel 1e-3 x max|a| + abs 1e-6, a = the FIRST checkpoint of the pair), bitwise and non-finite counts, the ten
worst ratios, and Astra's signed distance d(a, b) (mrv/wan_resume_ctl.py). Nothing is appended anywhere.
  python scripts/wan_resume_summary.py --pair A1=runs/x/ckpt.pt:F1=runs/y/ckpt.pt [--pair ...] --out summary.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_resume_ctl as RC


def summarize(pairs, load):
    """pairs: [(name_a, path_a, name_b, path_b)]; load(path) -> checkpoint dict (cached by the caller)"""
    out = {}
    for na, pa, nb, pb in pairs:
        A, B = load(pa), load(pb)
        out[f"{na}_vs_{nb}"] = {"a": pa, "b": pb, "step": (A.get("step"), B.get("step")), "families": RC.family_counts(A, B),
                                "distance": RC.distance(A, B)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pair", action="append", required=True, help="NAME_A=path_a:NAME_B=path_b")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import torch
    cache = {}
    load = lambda f: cache.setdefault(f, torch.load(f, map_location="cpu", weights_only=False))
    pairs = []
    for s in a.pair:
        x, y = s.split(":", 1)
        na, pa = x.split("=", 1); nb, pb = y.split("=", 1)
        pairs.append((na, pa, nb, pb))
    res = summarize(pairs, load)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print("RESUME_SUMMARY", k, json.dumps({f: (c.get("failing"), c.get("tensors")) for f, c in v["families"].items()}), "d", round(v["distance"], 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
