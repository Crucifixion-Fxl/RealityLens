"""S1 resume CONTROL logic (council/s1-resume-r1-swap-astra.md, -swap-fable.md, signed rule council/s1-resume-r1-sign-astra.md and
the builder amendment): pure functions shared by scripts/wan_restore_check.py, scripts/wan_resume_summary.py and
scripts/wan_resume_control_verdict.py. NEW file; the frozen trainer / checker are used as they are.

Checkpoints are the frozen trainer's save() dicts: "trainable" {name: fp32 tensor} in the SAVING process's model.trainable() order,
"opt" = AdamW.state_dict() whose state is keyed by parameter INDEX (no name map), "rng" {torch, cuda, python, numpy}, "step",
"pick_chain", "gate_key", ...
  - adam_by_name: index -> name through the saved trainable order (asserting count and shapes). Same-shape tensors (attn1 to_k /
    to_q LoRA, ...) would accept a swapped order silently: restore_report therefore requires the CURRENT trainable() order to
    equal the saved order exactly and lists the same-shape groups.
  - family_counts: UNCAPPED per-family counts (weights / exp_avg / exp_avg_sq) with the frozen checker's tolerance
    (rel x max|a| + abs, a = first checkpoint), bitwise counts, worst ratios, non-finite counts.
  - distance: Astra's signed d(i, j) = max over named weights and both Adam moments of ||x_i - x_j||_inf / (1e-6 + 1e-3 x
    min(||x_i||_inf, ||x_j||_inf)); five_way ranks each endpoint by the mean of its four distances (unrounded) and calls the
    focus endpoint (A1's continuation) farthest only on a strict unique maximum.
  - verdict: PASS_ELIGIBLE (restore bitwise + update-9 inputs / lr equal + all four forks pass the frozen checker vs A1) /
    FAIL_RESTORE (restore, update-9 input, structural or non-finite failure) / DIAGNOSE (A1 uniquely farthest) / INCONCLUSIVE
    (everything else, ties included). There is NO adjudicated PASS: only the frozen checker itself appends a plain PASS.
"""
import json, math, os, random

FAMILIES = ("weights", "exp_avg", "exp_avg_sq")
D_ABS, D_REL = 1e-6, 1e-3          # Astra's signed distance denominator: 1e-6 + 1e-3 x min(||x_i||, ||x_j||)
CHK_REL, CHK_ABS = 1e-3, 1e-6      # the frozen checker's defaults (scripts/wan_resume_check.py)


def saved_names(ck):
    return list(ck["trainable"].keys())


def adam_by_name(ck):
    """{name: {"exp_avg", "exp_avg_sq", "step"}} from the index-keyed optimizer state, through the saved trainable order"""
    names = saved_names(ck)
    st = ck["opt"]["state"]
    idx = sorted(int(i) for i in st)
    if idx != list(range(len(idx))) or len(idx) != len(names):
        raise ValueError(f"optimizer state indices {idx[:3]}..{len(idx)} do not cover the {len(names)} saved trainable tensors")
    out = {}
    for i, n in enumerate(names):
        s = st[i] if i in st else st[str(i)]
        for k in ("exp_avg", "exp_avg_sq"):
            if tuple(s[k].shape) != tuple(ck["trainable"][n].shape):
                raise ValueError(f"Adam {k} of index {i} has shape {tuple(s[k].shape)} != {n} {tuple(ck['trainable'][n].shape)}")
        out[n] = {"exp_avg": s["exp_avg"], "exp_avg_sq": s["exp_avg_sq"], "step": float(s["step"])}
    return out


def families(ck):
    """{family: {name: tensor}}"""
    ad = adam_by_name(ck)
    return {"weights": dict(ck["trainable"]), "exp_avg": {n: v["exp_avg"] for n, v in ad.items()},
            "exp_avg_sq": {n: v["exp_avg_sq"] for n, v in ad.items()}}


def same_shape_groups(named_shapes):
    """[(shape, [names])] for shapes held by more than one trainable tensor (a swapped order would not raise)"""
    g = {}
    for n, s in named_shapes:
        g.setdefault(tuple(s), []).append(n)
    return [(s, ns) for s, ns in g.items() if len(ns) > 1]


def _inf(x):
    return x.abs().max().item() if x.numel() else 0.0


def family_counts(ck_a, ck_b, rel=CHK_REL, abs_=CHK_ABS):
    """uncapped per-family comparison of two checkpoints (tolerance from the FIRST, as the frozen checker)"""
    import torch
    fa, fb = families(ck_a), families(ck_b)
    out = {}
    for fam in FAMILIES:
        A, B = fa[fam], fb[fam]
        if set(A) != set(B):
            out[fam] = {"error": "name sets differ"}; continue
        n_fail = n_bit = n_nonfinite = 0; worst = []
        for k in A:
            x, y = A[k].float(), B[k].float()
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                n_nonfinite += 1
            d = (x - y).abs().max().item() if x.numel() else 0.0
            tol = rel * _inf(x) + abs_
            n_bit += int(d == 0.0)
            n_fail += int(not d <= tol)
            worst.append((d / tol, k))
        worst.sort(reverse=True)
        out[fam] = {"tensors": len(A), "failing": n_fail, "bitwise": n_bit, "nonfinite": n_nonfinite,
                    "worst": [(round(r, 4), k) for r, k in worst[:10]]}
    return out


def distance(ck_i, ck_j):
    """Astra's signed d(i, j): max over named weights and both Adam moments of ||x_i - x_j||_inf / (1e-6 + 1e-3 min(||x_i||, ||x_j||));
    non-finite -> inf"""
    fi, fj = families(ck_i), families(ck_j)
    best = 0.0
    for fam in FAMILIES:
        for k in fi[fam]:
            x, y = fi[fam][k].float(), fj[fam][k].float()
            d = (x - y).abs().max().item() if x.numel() else 0.0
            if not math.isfinite(d):
                return float("inf")
            best = max(best, d / (D_ABS + D_REL * min(_inf(x), _inf(y))))
    return best


def five_way(dist, names, focus="A1"):
    """dist: {(i, j): d} for every unordered pair of `names`; score = mean of each endpoint's distances to the others (unrounded);
    focus_unique_farthest only for a strict unique maximum (a tie is NOT an outlier)"""
    d = lambda i, j: dist[(i, j)] if (i, j) in dist else dist[(j, i)]
    scores = {n: sum(d(n, m) for m in names if m != n) / (len(names) - 1) for n in names}
    top = max(scores.values())
    leaders = [n for n, v in scores.items() if v == top]
    return {"scores": scores, "leaders": leaders, "focus": focus, "focus_unique_farthest": leaders == [focus], "tie_for_top": len(leaders) > 1}


def structural_ok(chk):
    """the frozen checker's non-tolerance conditions (steps, chain, init, Adam step counts, gate key)"""
    s = chk.get("step") or [None, None]
    gk = chk.get("gate_key") or [None, None]
    return bool(s[0] == s[1] == chk.get("expect_step") and chk.get("chain_equal") and chk.get("init_equal") and chk.get("adam_per_param_equal")
                and chk.get("adam_max_is_expected") and gk[0] and gk[0] == gk[1])


def verdict(restore_ok, update9_ok, fork_checks, nonfinite, five):
    """-> (verdict, reasons). fork_checks: frozen-checker JSONs of F1..F4 vs A1 (four, all preserved)"""
    why = []
    if not restore_ok:
        why.append("restore not bitwise")
    if not update9_ok:
        why.append("update-9 inputs / lr differ")
    if len(fork_checks) != 4:
        why.append(f"{len(fork_checks)} fork results (need all four)")
    if any(not structural_ok(c) for c in fork_checks):
        why.append("a structural checker condition failed (steps / chain / init / Adam steps / gate key)")
    if nonfinite:
        why.append("non-finite tensor")
    if why:
        return "FAIL_RESTORE", why
    if all(c.get("PASS") for c in fork_checks):
        return "PASS_ELIGIBLE", ["restore bitwise, update-9 inputs equal, all four forks pass the frozen checker vs A1"]
    if five and five.get("focus_unique_farthest"):
        return "DIAGNOSE", ["a fork misses the tolerance and A1's continuation is uniquely the farthest of the five: diagnose update 9"]
    return "INCONCLUSIVE", ["a fork misses the tolerance; A1's continuation is not uniquely the farthest" + (" (tie for top)" if five and five.get("tie_for_top") else "")]


# ------------------------------------------------------------------------------------------------------------- restore
def restore_report(ck, cur_trainable, opt_state_loaded, rng_now):
    """bitwise comparison of a freshly built + loaded model / AdamW with the checkpoint, by NAME.
    cur_trainable: [(name, tensor)] = model.trainable() of the restoring process AFTER load_trainable; opt_state_loaded =
    opt.state_dict() after opt.load_state_dict; rng_now = {"torch", "cuda", "python", "numpy"} after the four set_*_state calls."""
    import numpy as np
    import torch
    why = []
    names_cur = [n for n, _ in cur_trainable]
    names_saved = saved_names(ck)
    if names_cur != names_saved:  # the ONLY protection against a same-shape (to_k / to_q) swap of Adam slots
        why.append(f"trainable order differs from the saved order (first difference at {next((i for i, (x, y) in enumerate(zip(names_cur, names_saved)) if x != y), min(len(names_cur), len(names_saved)))})")
    cur = dict(cur_trainable)
    bad_w = [n for n in names_saved if n not in cur or cur[n].dtype != torch.float32 or ck["trainable"][n].dtype != torch.float32
             or not torch.equal(cur[n].detach().cpu(), ck["trainable"][n])]
    if bad_w:
        why.append(f"{len(bad_w)} trainable tensors not bitwise / fp32 after load, e.g. {bad_w[:3]}")
    saved_ad = adam_by_name(ck)
    loaded = {"trainable": dict(ck["trainable"]), "opt": opt_state_loaded}
    try:
        cur_ad = adam_by_name(loaded)
    except ValueError as e:
        cur_ad = {}; why.append(f"loaded optimizer state malformed: {e}")
    bad_m = [n for n in saved_ad if n not in cur_ad or any(not torch.equal(cur_ad[n][k].detach().cpu(), saved_ad[n][k].detach().cpu())
                                                           or cur_ad[n][k].dtype != saved_ad[n][k].dtype for k in ("exp_avg", "exp_avg_sq"))
             or cur_ad[n]["step"] != saved_ad[n]["step"]]
    if bad_m:
        why.append(f"{len(bad_m)} Adam slots / steps differ by name, e.g. {bad_m[:3]}")
    gs = [{k: v for k, v in g.items()} for g in ck["opt"]["param_groups"]]
    gl = [{k: v for k, v in g.items()} for g in opt_state_loaded["param_groups"]]
    if gs != gl:
        why.append("optimizer param groups differ")
    r = ck["rng"]
    rng_ok = {"torch": torch.equal(rng_now["torch"], r["torch"]), "cuda": torch.equal(rng_now["cuda"], r["cuda"]) if r.get("cuda") is not None else rng_now.get("cuda") is None,
              "python": rng_now["python"] == r["python"],
              "numpy": (rng_now["numpy"][0] == r["numpy"][0] and np.array_equal(rng_now["numpy"][1], r["numpy"][1]) and tuple(rng_now["numpy"][2:]) == tuple(r["numpy"][2:]))}
    if not all(rng_ok.values()):
        why.append(f"RNG states differ: {[k for k, v in rng_ok.items() if not v]}")
    groups = same_shape_groups([(n, tuple(t.shape)) for n, t in cur_trainable])
    return {"ok": not why, "why": why, "tensors": len(names_saved), "step": ck.get("step"), "rng_equal": rng_ok,
            "order_equal": names_cur == names_saved, "same_shape_groups": len(groups),
            "same_shape_tensors": sum(len(ns) for _, ns in groups),
            "swap_risk_note": "same-shape tensors (e.g. attn1 to_k / to_q LoRA) are told apart ONLY by the name order check above",
            "to_k_to_q_pairs": sum(1 for _, ns in groups if any(".to_k." in x for x in ns) and any(".to_q." in x for x in ns))}


def log_record(log_path, update):
    """first log.jsonl training record of `update` (dict) or None"""
    if not os.path.exists(log_path):
        return None
    for line in open(log_path):
        line = line.strip()
        if line.startswith("{"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("update") == update and "batch_sha" in r:
                return r
    return None


def update9_report(fork_logs, ref_log, lr_expected, update=9):
    """the forks' first update (9) after the restore: batch_sha and lr equal across forks, equal to the reference resumed leg's
    update 9 (old leg B) and lr == the warm-up formula. (A straight leg logs only updates 1 and 16, so A1's update-9 batch is
    covered by the frozen checker's chained batch hash at 16.)"""
    recs = {k: log_record(v, update) for k, v in fork_logs.items()}
    ref = log_record(ref_log, update) if ref_log else None
    why = []
    if any(r is None for r in recs.values()):
        why.append(f"missing update-{update} records: {[k for k, r in recs.items() if r is None]}")
    shas = {r["batch_sha"] for r in recs.values() if r}
    lrs = {r["lr"] for r in recs.values() if r}
    if len(shas) > 1:
        why.append(f"forks disagree on the update-{update} batch hash: {sorted(shas)}")
    if len(lrs) > 1:
        why.append(f"forks disagree on the update-{update} lr: {sorted(lrs)}")
    if ref is None:
        why.append("reference update-9 record missing")
    elif shas and ref["batch_sha"] not in shas:
        why.append(f"update-{update} batch hash {sorted(shas)} != reference {ref['batch_sha']}")
    if lrs and any(abs(x - lr_expected) > 1e-12 * max(1.0, abs(lr_expected)) for x in lrs):
        why.append(f"update-{update} lr {sorted(lrs)} != warm-up value {lr_expected}")
    return {"ok": not why, "why": why, "batch_sha": sorted(shas), "lr": sorted(lrs), "lr_expected": lr_expected,
            "reference_batch_sha": ref["batch_sha"] if ref else None,
            "loss": {k: r.get("loss") for k, r in recs.items() if r}, "grad_norm": {k: r.get("gn") for k, r in recs.items() if r}}


def pinned(freeze_path, sha, relpath):
    return os.path.exists(freeze_path) and f"{sha}  {relpath}" in open(freeze_path).read()


def python_rng_state():
    return random.getstate()
