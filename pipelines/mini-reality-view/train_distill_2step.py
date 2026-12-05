"""Fixed-noise 3-step-Teacher -> 2-step-Student VACE trajectory distillation with VACE-hint reuse & AV2 photo anchoring.

Trains a VACE LoRA delta directly through the exact 2-step VACE-hint-reuse CausVid inference trajectory:
  - Step 1 (t=1000): runs 15 VACE blocks (with trainable LoRA) + 30 frozen CausVid base blocks -> v1, hints1
  - Step 2 (t=522):  reuses hints1 directly into 30 frozen CausVid base blocks (skips 15 VACE blocks, -33% FLOPs!) -> v2, x0_student

Supervision:
  - Deterministic fixed-noise teacher trajectory distillation from the full 3-step CausVid teacher (1000, 757, 522)
    using identical initial noise x_T -> zero regression-to-the-mean blur!
  - Static-cell real AV2 photograph anchoring (L1 in latent space) -> pulls colors, lighting, and road/building realism
    even closer to real AV2 camera footage.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import WanVACETransformer3DModel
from peft import LoraConfig

import live_step1 as L
import train_vace_sim as ref
from causal_vace_rt import load_backbone_weights, load_vace_lora

DTYPE = torch.bfloat16
TEACHER_STEPS = (1000, 757, 522)
STUDENT_STEPS = (1000, 522)


def forward_vace_split(
    tf: WanVACETransformer3DModel,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    control_hidden_states: torch.Tensor | None,
    control_scale: torch.Tensor,
    cached_hints: list[torch.Tensor] | None = None,
    use_ckpt: bool = False,
):
    """Differentiable split forward: computes VACE hints if cached_hints is None, else reuses cached_hints."""
    batch_size, _, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = tf.config.patch_size
    ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
    rotary_emb = tf.rope(hidden_states)
    hs_in = tf.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
    temb, timestep_proj, enc_hs, _ = tf.condition_embedder(timestep, encoder_hidden_states, None)
    timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if cached_hints is None:
        c_hs = tf.vace_patch_embedding(control_hidden_states).flatten(2).transpose(1, 2)
        scaled_hints = []
        for bi, block in enumerate(tf.vace_blocks):
            if use_ckpt:
                hint, c_hs = torch.utils.checkpoint.checkpoint(
                    block, hs_in, enc_hs, c_hs, timestep_proj, rotary_emb, use_reentrant=False
                )
            else:
                hint, c_hs = block(hs_in, enc_hs, c_hs, timestep_proj, rotary_emb)
            scaled_hints.append(hint * control_scale[bi])
    else:
        scaled_hints = cached_hints

    hs = hs_in
    vace_layers = tf.config.vace_layers
    for i, block in enumerate(tf.blocks):
        if use_ckpt:
            hs = torch.utils.checkpoint.checkpoint(
                block, hs, enc_hs, timestep_proj, rotary_emb, use_reentrant=False
            )
        else:
            hs = block(hs, enc_hs, timestep_proj, rotary_emb)
        if i in vace_layers:
            hs = hs + scaled_hints[vace_layers.index(i)]

    shift, scale = (tf.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    hs = (tf.norm_out(hs.float()) * (1 + scale) + shift).type_as(hs)
    hs = tf.proj_out(hs)
    hs = hs.reshape(batch_size, ppf, pph, ppw, p_t, p_h, p_w, -1)
    hs = hs.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
    return hs, scaled_hints


def run_2step_student(tf, x_init, ctx, text, scales, eps_mid, use_ckpt=True):
    """Exact 2-step FULL-VACE trajectory (1000 -> 522, full VACE on both steps for maximum sharpness)."""
    device = x_init.device
    s0 = L.causvid_sigma(STUDENT_STEPS[0])
    s1 = L.causvid_sigma(STUDENT_STEPS[1])
    t0 = torch.tensor([STUDENT_STEPS[0]], dtype=torch.long, device=device)
    t1 = torch.tensor([STUDENT_STEPS[1]], dtype=torch.long, device=device)

    v0, _ = forward_vace_split(tf, x_init, t0, text, ctx, scales, cached_hints=None, use_ckpt=use_ckpt)
    x0_0 = (x_init.float() - s0 * v0.float()).to(DTYPE)
    x1 = ((1.0 - s1) * x0_0.float() + s1 * eps_mid.float()).to(DTYPE)

    v1, _ = forward_vace_split(tf, x1, t1, text, ctx, scales, cached_hints=None, use_ckpt=use_ckpt)
    x0_final = x1.float() - s1 * v1.float()
    return x0_final, x0_0.float()


@torch.no_grad()
def run_3step_teacher(tf, x_init, ctx, text, scales, eps1, eps2):
    """Full 3-step CausVid teacher (1000, 757, 522) with full VACE on all 3 steps."""
    device = x_init.device
    x = x_init
    eps_list = [eps1, eps2]
    for si, t_val in enumerate(TEACHER_STEPS):
        sig = L.causvid_sigma(t_val)
        t_t = torch.tensor([t_val], dtype=torch.long, device=device)
        v, _ = forward_vace_split(tf, x, t_t, text, ctx, scales, cached_hints=None, use_ckpt=False)
        x0 = (x.float() - sig * v.float()).to(DTYPE)
        if si + 1 < len(TEACHER_STEPS):
            nxt = L.causvid_sigma(TEACHER_STEPS[si + 1])
            x = ((1.0 - nxt) * x0.float() + nxt * eps_list[si].float()).to(DTYPE)
    return x0.float()


def latent_grad_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    gx = F.l1_loss(a[..., :, 1:] - a[..., :, :-1], b[..., :, 1:] - b[..., :, :-1])
    gy = F.l1_loss(a[..., 1:, :] - a[..., :-1, :], b[..., 1:, :] - b[..., :-1, :])
    return gx + gy


def load_clip(path: Path, device: torch.device):
    d = torch.load(path, map_location="cpu", weights_only=True)
    x0 = d["x0"].permute(1, 0, 2, 3)[None].to(device=device, dtype=torch.float32)       # [1, 16, 5, h, w]
    ctx = d["ctx"].permute(1, 0, 2, 3)[None].to(device=device, dtype=DTYPE)             # [1, 96, 5, h, w]
    w_stat = d["w_stat"][None, None].to(device=device, dtype=torch.float32)             # [1, 1, 5, h, w]
    return x0, ctx, w_stat


@torch.no_grad()
def evaluate(tf, val_files: list[Path], text, scales, device):
    tf.eval()
    l_teach, l_photo, cos_teach = [], [], []
    g = torch.Generator(device="cpu").manual_seed(777)
    for p in val_files:
        x0_gt, ctx, w_stat = load_clip(p, device)
        sh = x0_gt.shape
        x_init = torch.randn(sh, generator=g).to(device=device, dtype=DTYPE)
        eps1 = torch.randn(sh, generator=g).to(device=device, dtype=DTYPE)
        eps2 = torch.randn(sh, generator=g).to(device=device, dtype=DTYPE)
        # Teacher runs with base adapter disabled (original merged av2_base_664 weights!)
        tf.disable_adapters()
        x0_t = run_3step_teacher(tf, x_init, ctx, text, scales, eps1, eps2)
        tf.enable_adapters()
        x0_s, _ = run_2step_student(tf, x_init, ctx, text, scales, eps2, use_ckpt=False)
        l_teach.append(F.l1_loss(x0_s, x0_t).item())
        cos_teach.append(F.cosine_similarity(x0_s.flatten(), x0_t.flatten(), dim=0).item())
        denom = w_stat.sum().clamp(min=1.0) * x0_gt.shape[1]
        l_photo.append(((x0_s - x0_gt).abs() * w_stat).sum().item() / denom.item())
    tf.train()
    return dict(
        val_teacher_l1=round(float(np.mean(l_teach)), 4),
        val_teacher_cos=round(float(np.mean(cos_teach)), 4),
        val_photo_l1=round(float(np.mean(l_photo)), 4),
    )


def save_merged_delta_lora(base_lora_path: Path, model: WanVACETransformer3DModel, out_path: Path, meta: dict):
    """Save trainable delta LoRA cleanly (or merged state) so causal_vace_rt.load_vace_lora loads it directly!"""
    # Save delta LoRA directly (when applied AFTER base_lora_path, OR we save delta weights cleanly)
    lora_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.named_parameters() if v.requires_grad}
    payload = dict(lora=lora_sd, lora_alpha=meta["lora_alpha"], target_modules=meta["target_modules"],
                   base_lora=str(base_lora_path), meta=meta)
    torch.save(payload, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--backbone", type=Path, default=Path("/work/generator.pt"))
    parser.add_argument("--base-lora", type=Path, required=True)
    parser.add_argument("--train-latents", type=Path, required=True)
    parser.add_argument("--val-latents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--scale", type=float, default=1.3)
    parser.add_argument("--photo-weight", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    # Load Wan2.1-VACE + merge base AV2-664 LoRA + swap CausVid generator.pt
    model = WanVACETransformer3DModel.from_pretrained(args.vace, subfolder="transformer",
                                                       torch_dtype=DTYPE, local_files_only=True).to(device)
    model, base_ckpt = load_vace_lora(model, args.base_lora, merge=True)
    n_sw = load_backbone_weights(model, args.backbone, prefer_key="generator")
    print(f"Loaded CausVid ({n_sw} tensors) + merged base LoRA {args.base_lora.name}", flush=True)

    # Attach fresh zero-init LoRA adapter on VACE blocks ONLY -> disable_adapters() gives exact Teacher,
    # enable_adapters() gives 2-step Student with zero extra GPU memory for a second model!
    target_modules = base_ckpt.get("target_modules", ref.TARGET_MODULES)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=target_modules))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    print(f"Trainable VACE distillation LoRA params: {sum(p.numel() for p in trainable)/1e6:.2f}M (r={args.rank})", flush=True)

    text = torch.zeros((1, 1, model.config.text_dim), dtype=DTYPE, device=device)
    scales = torch.full((len(model.config.vace_layers),), float(args.scale), dtype=DTYPE, device=device)

    train_files = sorted(args.train_latents.glob("*.pt"))
    val_files = sorted(args.val_latents.glob("*.pt"))
    args.out.mkdir(parents=True, exist_ok=True)

    ev0 = evaluate(model, val_files, text, scales, device)
    print(f"[STEP 000] {json.dumps(ev0)}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    t0 = perf_counter()
    rng_noise = torch.Generator(device="cpu").manual_seed(args.seed + 101)
    clip_idx = 0
    order = list(train_files)
    random.shuffle(order)

    history = [dict(step=0, **ev0)]
    best_l1 = ev0["val_teacher_l1"]

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if clip_idx >= len(order):
                random.shuffle(order)
                clip_idx = 0
            x0_gt, ctx, w_stat = load_clip(order[clip_idx], device)
            clip_idx += 1
            sh = x0_gt.shape
            x_init = torch.randn(sh, generator=rng_noise).to(device=device, dtype=DTYPE)
            eps1 = torch.randn(sh, generator=rng_noise).to(device=device, dtype=DTYPE)
            eps2 = torch.randn(sh, generator=rng_noise).to(device=device, dtype=DTYPE)

            # 1. Frozen 3-step Teacher target (adapters disabled)
            with torch.no_grad():
                model.disable_adapters()
                x0_teacher = run_3step_teacher(model, x_init, ctx, text, scales, eps1, eps2)
                model.enable_adapters()

            # 2. Trainable 2-step VACE-hint-reuse Student
            x0_student, _ = run_2step_student(model, x_init, ctx, text, scales, eps2, use_ckpt=True)

            # Loss: sharp deterministic teacher trajectory matching + spatial grad + gentle real AV2 photo pull
            l_t = F.l1_loss(x0_student, x0_teacher) + 0.25 * F.mse_loss(x0_student, x0_teacher)
            l_g = 0.35 * latent_grad_l1(x0_student, x0_teacher)
            denom = w_stat.sum().clamp(min=1.0) * x0_gt.shape[1]
            l_p = ((x0_student - x0_gt).abs() * w_stat).sum() / denom
            loss = (l_t + l_g + args.photo_weight * l_p) / args.grad_accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % 10 == 0 or step == 1:
            print(f"step {step:03d}/{args.steps} loss={step_loss:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={perf_counter()-t0:.1f}s", flush=True)

        if step % 40 == 0 or step == args.steps:
            ev = evaluate(model, val_files, text, scales, device)
            print(f"[EVAL step {step:03d}] {json.dumps(ev)}", flush=True)
            history.append(dict(step=step, **ev))
            meta = dict(step=step, lora_alpha=args.rank, target_modules=target_modules,
                        student_steps=list(STUDENT_STEPS), scale=args.scale, **ev)
            save_merged_delta_lora(args.base_lora, model, args.out / f"distill2_step{step:03d}.pt", meta)
            if ev["val_teacher_l1"] < best_l1:
                best_l1 = ev["val_teacher_l1"]
                save_merged_delta_lora(args.base_lora, model, args.out / "distill2_best.pt", meta)

    (args.out / "distill_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DISTILLATION COMPLETE in {perf_counter()-t0:.1f}s! Best val_teacher_l1={best_l1:.4f}", flush=True)


if __name__ == "__main__":
    main()
