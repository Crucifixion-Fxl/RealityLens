"""Off-ledger rehearsal target for the deterministic replay (Fable 18:30 signed dry-run rule; council/resume-fix-verify-neon.md).
Run UNDER scripts/wan_det_launch.py (strict deterministic algorithms, cuBLAS workspace, cudnn deterministic, --smoke 1 profiler) on a
non-slice GPU. The frozen trainer cannot be rehearsed there: at the signed MICRO=1 GRAD_CKPT=0 it needs ~28 GB and in resume-test
mode it refuses any other setting (re-time gate). This target exercises the SAME model code and kernels instead: the real Wan
transformer + mrv.wan_cond.WanCond (LoRA r32, guide channels, camera-token cross-attention), bf16 autocast, gradient checkpointing
on (fits 18 GB), production shapes (one 5-latent clip, 512x256, 6 views x 777 tokens), --steps forward / backward / AdamW updates
on fixed random inputs. A non-deterministic op raises (the launcher exits 11 and names it); the profiler records the attention
dispatch. Writes --out (losses, grad norms, peak memory, device). Nothing is charged to any ledger.
  python scripts/wan_det_launch.py --smoke 1 --target scripts/wan_det_smoke_model.py --sidecar runs/dryrun/smoke.json -- --out runs/dryrun/smoke_model.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from mrv import wan_cond as WC

p = argparse.ArgumentParser()
p.add_argument("--wan", default=WC.WAN_ID); p.add_argument("--steps", type=int, default=2); p.add_argument("--grad_ckpt", type=int, default=1)
p.add_argument("--out", required=True)
a = p.parse_args()
dev, AMP = "cuda", torch.bfloat16
t0 = time.time()
model = WC.build(a.wan, rank=32, tok_ticks="last", use_tokens=True, dtype=AMP, device=dev, prompt=None, grad_ckpt=bool(a.grad_ckpt), parity=False, seed=0)
model.train()
params = [q for _, q in model.trainable()]
opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
g = torch.Generator().manual_seed(0)
NL, S = 5, WC.SLOTS["last"]
x0 = torch.randn(1, 16, NL, 32, 64, generator=g).to(dev); eps = torch.randn(1, 16, NL, 32, 64, generator=g).to(dev)
extra = torch.randn(1, WC.N_EXTRA, NL, 32, 64, generator=g).to(dev)
tok = torch.randn(1, NL, S, WC.N_VIEWS, WC.TOK_P, WC.TOK_DIM, generator=g).half().to(dev)
ray = torch.randn(1, NL, S, WC.N_VIEWS, WC.TOK_P, 6, generator=g).to(dev)
keep = torch.ones(1, dtype=torch.bool, device=dev)
torch.cuda.reset_peak_memory_stats()
rows = []
for step in range(a.steps):
    s = torch.tensor([0.6], device=dev)
    xt = (1 - s.view(-1, 1, 1, 1, 1)) * x0 + s.view(-1, 1, 1, 1, 1) * eps
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=AMP):
        v = model(xt, extra, s * 1000.0, tok, ray, keep)
    loss = ((v.float() - (eps - x0)) ** 2).mean()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); torch.cuda.synchronize()
    rows.append({"step": step + 1, "loss": loss.item(), "grad_norm": float(gn)})
rec = {"ok": True, "rows": rows, "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
       "device": torch.cuda.get_device_name(), "grad_ckpt": a.grad_ckpt, "wan": a.wan, "wall_s": round(time.time() - t0, 1),
       "deterministic": torch.are_deterministic_algorithms_enabled(), "warn_only": torch.is_deterministic_algorithms_warn_only_enabled()}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(rec, open(a.out, "w"), indent=1)
print("DET_SMOKE_MODEL", json.dumps(rec), flush=True)
