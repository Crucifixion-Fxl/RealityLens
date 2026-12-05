"""S1 resume control (council/s1-resume-r1-swap-astra.md / -swap-fable.md, signed council/s1-resume-r1-sign-astra.md): restore check R,
VERSION 2 (job 3757463: v1 crashed loading Wan and its non-zero exit was read as a mismatch). v1 (scripts/wan_restore_check.py)
stays pinned and unchanged; this is a NEW file. The frozen trainer is not edited and not imported (it is a script).
Changes from v1: the model path is resolved defensively (below); every failure BEFORE the comparison is reported as
COULD_NOT_RUN (exit 3, "ran": false) instead of exit 1; a mismatch exits 5.

  restore : in a FRESH process build the model and AdamW exactly as scripts/train_wan_teacher.py does (WC.build with the
            checkpoint's own args, parity diagnostics, model.train(), AdamW(trainable params in model.trainable() order, betas
            0.9 / 0.999, weight decay 0)), then the trainer's resume lines VERBATIM (model.load_trainable(s_["trainable"]);
            opt.load_state_dict(s_["opt"]); torch / cuda / python / numpy RNG set_state), and require BITWISE equality BY NAME
            (mrv.wan_resume_ctl.restore_report): every trainable value and dtype (fp32), the current trainable() name order ==
            the saved order (the only guard against a same-shape to_k / to_q Adam-slot swap: the file has no name -> index map),
            Adam exp_avg / exp_avg_sq / step mapped to names, param groups, the four RNG states, step.
  update9 : after the forks: each fork's first logged update (9) has the same batch hash and lr as the others, as the
            reference resumed leg (old leg B) and as the warm-up formula.
Model path: the trainer builds from its staged folder <stage>/wan and records the repo id in args["wan"]. --wan is used only if it
holds transformer/config.json and vae/config.json; otherwise the recipe's repo id is loaded from the offline HF cache (the staged
folder is a hashed copy of that snapshot; base weights do not enter the trainable / optimizer / RNG comparison). The source used
and a listing of the candidate folder are recorded.
Exit 0 = ran, equal; 5 = ran, a mismatch (FAIL_RESTORE); 3 = COULD NOT RUN (tooling: checkpoint / model not loadable, any
exception before the comparison, update9: a fork's or the reference leg's update-9 record missing (guard F3)) -> "ran": false, callers read INVALID, never FAIL_RESTORE. The JSON record goes to --out.
  python scripts/wan_restore_check2.py restore --ckpt runs/wan_ctest_ctlA1_<job>/ckpt_8.pt --out runs/wan_resume_control_<job>/restore.json
  python scripts/wan_restore_check2.py update9 --forks F1=<dir> F2=<dir> F3=<dir> F4=<dir> --ref_log runs/wan_ctest_resB_3757188/log.jsonl \
         --ckpt <A1 ckpt_8.pt> --out runs/wan_resume_control_<job>/update9.json
"""
import argparse, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_resume_ctl as RC

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["restore", "update9"])
p.add_argument("--ckpt", required=True, help="A1's numbered step-8 checkpoint")
p.add_argument("--wan", default="", help="model folder (default: the checkpoint's recipe wan id, offline HF cache)")
p.add_argument("--forks", nargs="*", default=[], help="update9: NAME=run_dir for F1..F4")
p.add_argument("--ref_log", default="", help="update9: log.jsonl of the reference resumed leg (old leg B)")
p.add_argument("--out", required=True)
a = p.parse_args()
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


EXIT_OK, EXIT_MISMATCH, EXIT_COULD_NOT_RUN = 0, 5, 3


class _Finished(SystemExit):
    """the ONLY way this script exits after argument parsing (a record has been written)"""


def finish(rec):
    rec["restore_check_sha256"] = SELF_SHA
    rec.setdefault("ran", True)
    rec["status"] = "PASS" if rec["ok"] else ("MISMATCH" if rec["ran"] else "COULD_NOT_RUN")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print("RESTORE_CHECK" if a.cmd == "restore" else "UPDATE9_CHECK", rec["status"], json.dumps(rec, default=str)[:3000])
    raise _Finished(EXIT_OK if rec["ok"] else (EXIT_MISMATCH if rec["ran"] else EXIT_COULD_NOT_RUN))


def could_not_run(stage, e, extra=None):
    import traceback
    finish({"ok": False, "ran": False, "stage": stage, "error": f"{type(e).__name__}: {e}"[:2000], "traceback": traceback.format_exc()[-3000:],
            **(extra or {})})


def records_missing(rep):
    """guard F3: mrv.wan_resume_ctl.update9_report (frozen) lists a missing fork / reference update-9 record in `why` as if it
    were a disagreement; a missing record means the comparison could NOT run"""
    return any(str(w).startswith("missing update-") or (str(w).startswith("reference update-") and "missing" in str(w)) for w in rep.get("why") or [])


def loadable(p):
    return bool(p) and os.path.isfile(os.path.join(p, "transformer", "config.json")) and os.path.isfile(os.path.join(p, "vae", "config.json"))


def resolve_wan(cand, recipe_id):
    """-> (path, source, diagnostics): the staged folder if it is a loadable Wan folder, else the recipe's repo id (offline cache)"""
    diag = {"candidate": cand or None, "candidate_exists": bool(cand) and os.path.isdir(cand)}
    if cand and os.path.isdir(cand):
        try:
            diag["candidate_listing"] = sorted(os.listdir(cand))[:20]
            t_ = os.path.join(cand, "transformer")
            diag["candidate_transformer"] = sorted(os.listdir(t_))[:20] if os.path.isdir(t_) else None
        except OSError as e:
            diag["candidate_listing_error"] = str(e)
    if loadable(cand):
        return cand, "staged folder", diag
    if loadable(recipe_id):
        return recipe_id, "recipe path", diag
    return recipe_id, "recipe repo id (offline HF cache)", diag


def _main():
    try:
        import torch
        s_ = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        A = s_["args"]
    except Exception as e:  # noqa: BLE001
        could_not_run("load checkpoint", e)
    if a.cmd == "update9":
        lr9 = float(A["lr"]) * min(1.0, 9 / float(A["warmup"]))   # the trainer's update(): lr x min(1, (step + 1) / warmup), step 8
        forks = dict(x.split("=", 1) for x in a.forks)
        if len(forks) != 4:
            finish({"ok": False, "ran": False, "why": [f"{len(forks)} forks given (need F1..F4): invocation error"]})
        try:
            rep = RC.update9_report({k: os.path.join(v, "log.jsonl") for k, v in forks.items()}, a.ref_log, lr9)
        except Exception as e:  # noqa: BLE001
            could_not_run("update-9 report", e)
        if records_missing(rep):  # guard F3: the frozen report calls a MISSING record a failure; nothing was compared -> could not run
            rep.update(ran=False, stage="update-9 record missing (a fork or the reference leg logged no update 9)")
        finish(rep)

    import numpy as np
    if int(s_["step"]) != 8:
        finish({"ok": False, "ran": False, "why": [f"checkpoint step {s_['step']} != 8: wrong input file"]})
    WAN_PATH, WAN_SOURCE, WAN_DIAG = resolve_wan(a.wan, A["wan"])
    try:
        from mrv import wan_cond as WC
        # ---- build exactly as the trainer (scripts/train_wan_teacher.py:423-448)
        dev, AMP = "cuda", torch.bfloat16
        prompt = torch.load(A["prompt_embed"], map_location="cpu") if A.get("prompt_embed") else None
        model, DIAG = WC.build(WAN_PATH, rank=A["rank"], tok_ticks=A["tok_ticks"], use_tokens=bool(A["use_tokens"]), dtype=AMP, device=dev,
                               prompt=prompt, grad_ckpt=bool(A["grad_ckpt"]), parity=True, seed=A["seed"])
        WC.check_parity(DIAG)
        model.train()
        TR = model.trainable(); params = [q for _, q in TR]
        opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.999), weight_decay=0.0)
        # ---- the trainer's resume lines (scripts/train_wan_teacher.py:487 and :492), verbatim
        model.load_trainable(s_["trainable"]); opt.load_state_dict(s_["opt"])
        torch.set_rng_state(s_["rng"]["torch"]); torch.cuda.set_rng_state(s_["rng"]["cuda"]); random.setstate(s_["rng"]["python"]); np.random.set_state(s_["rng"]["numpy"])
    except _Finished:
        raise
    except BaseException as e:  # noqa: BLE001  (incl. a SystemExit from WC.build / check_parity / load_trainable: tooling, not a result)
        could_not_run(f"build model from {WAN_PATH} ({WAN_SOURCE})", e, {"wan_path": WAN_PATH, "wan_source": WAN_SOURCE, "wan_diag": WAN_DIAG})
    # ---- compare (nothing consumes RNG between the set_state calls and these reads)
    rng_now = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    rep = RC.restore_report(s_, model.trainable(), opt.state_dict(), rng_now)
    rep.update(ckpt=a.ckpt, ckpt_sha256=hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest(), gate_key=s_.get("gate_key"),
               pick_chain=s_.get("pick_chain"), device=torch.cuda.get_device_name(), wan_path=WAN_PATH, wan_source=WAN_SOURCE, wan_diag=WAN_DIAG)
    finish(rep)


# Neon 18:41 F2: EVERY failure before the comparison (any exception, a stray SystemExit, a KeyboardInterrupt) writes the record with
# "ran": false and exits 3; only finish() ends the script otherwise
try:
    _main()
except _Finished:
    raise
except BaseException as e:  # noqa: BLE001
    could_not_run("unexpected failure", e)
