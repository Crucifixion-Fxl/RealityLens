"""S1 resume control (council/s1-resume-r1-swap-astra.md / -swap-fable.md, signed council/s1-resume-r1-sign-astra.md): restore check R.
NEW file; the frozen trainer is not edited and not imported (it is a script).

  restore : in a FRESH process build the model and AdamW exactly as scripts/train_wan_teacher.py does (WC.build with the
            checkpoint's own args, parity diagnostics, model.train(), AdamW(trainable params in model.trainable() order, betas
            0.9 / 0.999, weight decay 0)), then the trainer's resume lines VERBATIM (model.load_trainable(s_["trainable"]);
            opt.load_state_dict(s_["opt"]); torch / cuda / python / numpy RNG set_state), and require BITWISE equality BY NAME
            (mrv.wan_resume_ctl.restore_report): every trainable value and dtype (fp32), the current trainable() name order ==
            the saved order (the only guard against a same-shape to_k / to_q Adam-slot swap: the file has no name -> index map),
            Adam exp_avg / exp_avg_sq / step mapped to names, param groups, the four RNG states, step.
  update9 : after the forks: each fork's first logged update (9) has the same batch hash and lr as the others, as the
            reference resumed leg (old leg B) and as the warm-up formula.
Exit 0 = equal; 1 = a mismatch (FAIL_RESTORE); the JSON record goes to --out (with this file's sha256).
  python scripts/wan_restore_check.py restore --ckpt runs/wan_ctest_ctlA1_<job>/ckpt_8.pt --out runs/wan_resume_control_<job>/restore.json
  python scripts/wan_restore_check.py update9 --forks F1=<dir> F2=<dir> F3=<dir> F4=<dir> --ref_log runs/wan_ctest_resB_3757188/log.jsonl \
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


def finish(rec):
    rec["restore_check_sha256"] = SELF_SHA
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print("RESTORE_CHECK" if a.cmd == "restore" else "UPDATE9_CHECK", "PASS" if rec["ok"] else "FAIL", json.dumps(rec, default=str)[:3000])
    sys.exit(0 if rec["ok"] else 1)


import torch
s_ = torch.load(a.ckpt, map_location="cpu", weights_only=False)
A = s_["args"]
if a.cmd == "update9":
    lr9 = float(A["lr"]) * min(1.0, 9 / float(A["warmup"]))   # the trainer's update(): lr x min(1, (step + 1) / warmup), step 8
    forks = dict(x.split("=", 1) for x in a.forks)
    if len(forks) != 4:
        finish({"ok": False, "why": [f"{len(forks)} forks given (need F1..F4)"]})
    rep = RC.update9_report({k: os.path.join(v, "log.jsonl") for k, v in forks.items()}, a.ref_log, lr9)
    finish(rep)

import numpy as np
from mrv import wan_cond as WC
if int(s_["step"]) != 8:
    finish({"ok": False, "why": [f"checkpoint step {s_['step']} != 8"]})
# ---- build exactly as the trainer (scripts/train_wan_teacher.py:423-448)
dev, AMP = "cuda", torch.bfloat16
prompt = torch.load(A["prompt_embed"], map_location="cpu") if A.get("prompt_embed") else None
model, DIAG = WC.build(a.wan or A["wan"], rank=A["rank"], tok_ticks=A["tok_ticks"], use_tokens=bool(A["use_tokens"]), dtype=AMP, device=dev,
                       prompt=prompt, grad_ckpt=bool(A["grad_ckpt"]), parity=True, seed=A["seed"])
WC.check_parity(DIAG)
model.train()
TR = model.trainable(); params = [q for _, q in TR]
opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.999), weight_decay=0.0)
# ---- the trainer's resume lines (scripts/train_wan_teacher.py:487 and :492), verbatim
model.load_trainable(s_["trainable"]); opt.load_state_dict(s_["opt"])
torch.set_rng_state(s_["rng"]["torch"]); torch.cuda.set_rng_state(s_["rng"]["cuda"]); random.setstate(s_["rng"]["python"]); np.random.set_state(s_["rng"]["numpy"])
# ---- compare (nothing consumes RNG between the set_state calls and these reads)
rng_now = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
rep = RC.restore_report(s_, model.trainable(), opt.state_dict(), rng_now)
rep.update(ckpt=a.ckpt, ckpt_sha256=hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest(), gate_key=s_.get("gate_key"),
           pick_chain=s_.get("pick_chain"), device=torch.cuda.get_device_name())
finish(rep)
