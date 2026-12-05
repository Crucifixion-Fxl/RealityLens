"""End-to-end 45-block (Base + VACE) Rank-32 LoRA photorealism distillation through the differentiable
StreamLightTAE v2 decoder with Driving-Domain ResNet-18 Perceptual Loss + Multi-Scale PatchGAN Discriminator.

Key breakthroughs (ZERO extra inference latency — all 45 LoRA blocks merge into FP8 weights!):
  1. Unlocks BOTH all 30 base DiT blocks AND all 15 VACE blocks (rank 32) so the 2-step generator can
     actively refine vehicle/building/road realism instead of being limited to VACE control residuals.
  2. Trains on EXACT LightTAE v2 encoded VACE context latents (eliminates encoder train-test mismatch 100%).
  3. Backpropagates directly through the frozen sharp StreamLightTAE v2 decoder into FINAL RGB PIXELS:
       - Static AV2 real-camera pixels: L1 + DrivingResNetPerceptual + Sobel edge loss (true-to-life colors & crispness)
       - Full generated frames (including holes & moving cars): Multi-Scale Spectral-Norm PatchGAN adversarial
         loss + discriminator feature matching (kills watercolor blur & melted cars everywhere!)
       - Latent trajectory anchor to frozen 3-step CausVid teacher (preserves layout & temporal stability).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
from peft import LoraConfig
from PIL import Image, ImageDraw

import live_step1 as L
from causal_vace_rt import StreamLightTAE, load_backbone_weights, load_vace_lora, fold_mask, chunk_ticks
from mrv.wan_cond import vae_stats
from train_fast_codec import encode_clip_differentiable, decode_clip_differentiable, sobel_grad
from train_sharp_gan_decoder import DrivingResNetPerceptual, MultiScalePatchD
from train_distill_2step import forward_vace_split, run_3step_teacher, STUDENT_STEPS
from train_causal_av2 import clean_coverage_mask, resize_clip

DTYPE = torch.bfloat16
WH = (640, 368)
TARGET_REGEX_45BLK = r".*(blocks|vace_blocks)\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))$"


class AV2EndToEndDataset(Dataset):
    """Loads AV2 driving pairs (masked control + real photo GT + static pixel mask) + precomputed official latents."""

    def __init__(self, lat_files: list[Path], pairs_dir: Path, wh: tuple[int, int] = WH):
        self.files = lat_files
        self.pairs_dir = pairs_dir
        self.wh = wh

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        item = torch.load(p, map_location="cpu", weights_only=True)
        with np.load(self.pairs_dir / f"{p.stem}.npz", allow_pickle=False) as d:
            rgb = resize_clip(d["rgb"], self.wh, is_mask=False)
            target = resize_clip(d["target"], self.wh, is_mask=False)
            alpha = resize_clip(d["alpha"], self.wh, is_mask=False)
            chase_alpha = resize_clip(d["chase_alpha"], self.wh, is_mask=False) if "chase_alpha" in d else None
            moving = resize_clip(d["moving"].astype(bool), self.wh, is_mask=True)
        cov = clean_coverage_mask(alpha, chase_alpha, augment_holes=bool(item.get("augment", False)))

        # Masked keep video in [-1, 1] [3, 17, H, W]
        x_keep = torch.from_numpy(rgb).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0)
        hole = torch.from_numpy(~cov)[None]  # [1, 17, H, W]
        x_keep.masked_fill_(hole, 0.0)

        # Folded per-plane mask matching ControlPackerRT [5, 64, h, w]
        masks = []
        for k in range(5):
            last_t = chunk_ticks(k)[-1]
            masks.append(fold_mask(hole[0, last_t].float())[:, 0])  # [64, h, w]
        mask_folded = torch.stack(masks, dim=0)  # [5, 64, h, w]

        gt01 = torch.from_numpy(target).permute(0, 3, 1, 2).float().div_(255.0)  # [17, 3, H, W]
        static_px = torch.from_numpy(~moving)[:, None].float()                   # [17, 1, H, W]
        ctx_off = item["ctx"].permute(1, 0, 2, 3)                                # [96, 5, h, w]
        w_stat = item["w_stat"][None].float()                                    # [1, 5, h, w]
        return x_keep, mask_folded, gt01, static_px, ctx_off, w_stat


@torch.no_grad()
def build_tae_ctx(tae: StreamLightTAE, x_keep: torch.Tensor, mask_folded: torch.Tensor, zero_lat: torch.Tensor) -> torch.Tensor:
    """Build exact LightTAE v2 VACE context [1, 96, 5, h, w] matching inference ControlPackerRT bit-for-bit."""
    with torch.autocast("cuda", dtype=DTYPE):
        z_keep = encode_clip_differentiable(tae, x_keep[None])  # [5, 16, h, w]
    keep = z_keep.permute(1, 0, 2, 3)[None].to(DTYPE)           # [1, 16, 5, h, w]
    edit = zero_lat.to(DTYPE)                                   # [1, 16, 5, h, w]
    mask = mask_folded.permute(1, 0, 2, 3)[None].to(DTYPE)      # [1, 64, 5, h, w]
    return torch.cat([keep, edit, mask], dim=1)                 # [1, 96, 5, h, w]


def run_2step_student_45blk(tf, x_init, ctx, text, scales, eps_mid, use_ckpt=True):
    device = x_init.device
    s0 = L.causvid_sigma(STUDENT_STEPS[0])
    s1 = L.causvid_sigma(STUDENT_STEPS[1])
    t0 = torch.tensor([STUDENT_STEPS[0]], dtype=torch.long, device=device)
    t1 = torch.tensor([STUDENT_STEPS[1]], dtype=torch.long, device=device)
    v0, _ = forward_vace_split(tf, x_init, t0, text, ctx, scales, cached_hints=None, use_ckpt=use_ckpt)
    x0_0 = (x_init.float() - s0 * v0.float()).to(DTYPE)
    x1 = ((1.0 - s1) * x0_0.float() + s1 * eps_mid.float()).to(DTYPE)
    v1, _ = forward_vace_split(tf, x1, t1, text, ctx, scales, cached_hints=None, use_ckpt=use_ckpt)
    return (x1.float() - s1 * v1.float())  # [1, 16, 5, h, w] fp32


@torch.no_grad()
def evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid: Path | None = None):
    model.eval()
    psnrs, perceps, sharps = [], [], []
    g = torch.Generator(device="cpu").manual_seed(777)
    vis_rows = []
    for i, (x_keep, mask_f, gt01, static_px, _, _) in enumerate(val_loader):
        x_keep, mask_f = x_keep[0].to(device), mask_f[0].to(device)
        gt01, static_px = gt01[0].to(device), static_px[0].to(device)
        ctx = build_tae_ctx(tae, x_keep, mask_f, zero_lat)
        sh = (1, 16, 5, ctx.shape[3], ctx.shape[4])
        x_init = torch.randn(sh, generator=g).to(device=device, dtype=DTYPE)
        eps_mid = torch.randn(sh, generator=g).to(device=device, dtype=DTYPE)

        x0_s = run_2step_student_45blk(model, x_init, ctx, text, scales, eps_mid, use_ckpt=False)
        with torch.autocast("cuda", dtype=DTYPE):
            pred = decode_clip_differentiable(tae, x0_s[0].permute(1, 0, 2, 3)).clamp(0.0, 1.0)
            # Static-masked perceptual & PSNR
            pl = percep(pred * static_px, gt01 * static_px).item()
        denom = static_px.sum().clamp(min=1.0) * 3.0
        mse = ((pred - gt01).square() * static_px).sum().item() / denom.item()
        psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-8)))
        perceps.append(pl)

        pr_u8 = (pred.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        gt_u8 = (gt01.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        sp = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in pr_u8])
        sg = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in gt_u8])
        sharps.append(sp / max(sg, 1e-6))
        if i < 4:
            ctrl_u8 = (x_keep[:, 8].permute(1, 2, 0).add(1.0).mul(127.5).clamp(0, 255)).byte().cpu().numpy()
            vis_rows.append((gt_u8[8], ctrl_u8, pr_u8[8]))

    if save_grid is not None and vis_rows:
        W, H = WH
        canvas = Image.new("RGB", (W * 3, (H + 24) * len(vis_rows)), "#14171c")
        draw = ImageDraw.Draw(canvas)
        for r, (gt, ct, pr) in enumerate(vis_rows):
            y = r * (H + 24)
            for c, (lbl, im) in enumerate((("AV2 Real GT", gt), ("Control Input", ct), ("45-Blk E2E 2-Step Pred", pr))):
                draw.text((c * W + 8, y + 5), lbl, fill="white")
                canvas.paste(Image.fromarray(im), (c * W, y + 24))
        canvas.save(save_grid, quality=93)

    model.train()
    return dict(
        val_static_psnr_db=round(float(np.mean(psnrs)), 3),
        val_static_percep=round(float(np.mean(perceps)), 4),
        val_sharp_ratio=round(float(np.mean(sharps)), 4),
    )


def save_lora(model, out_path: Path, meta: dict):
    lora_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.named_parameters() if v.requires_grad}
    payload = dict(lora=lora_sd, lora_alpha=meta["lora_alpha"], target_modules=meta["target_modules"], meta=meta)
    torch.save(payload, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--backbone", type=Path, default=Path("/work/generator.pt"))
    parser.add_argument("--base-lora", type=Path, required=True)
    parser.add_argument("--tae-path", type=Path, required=True)
    parser.add_argument("--depth-net", type=Path, default=Path("/work/models/df/depth_net.pth"))
    parser.add_argument("--train-latents", type=Path, required=True)
    parser.add_argument("--val-latents", type=Path, required=True)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--val-pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-g", type=float, default=1.5e-5)
    parser.add_argument("--lr-d", type=float, default=1.0e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--scale", type=float, default=1.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    # 1. Load frozen LightTAE v2 (distilled encoder + PatchGAN sharp decoder)
    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=DTYPE,
                                               local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    tae = StreamLightTAE(args.tae_path, mean, std, device=device, dtype=DTYPE).eval()
    for p in tae.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        zero_in = torch.zeros((1, 3, 17, WH[1], WH[0]), device=device, dtype=DTYPE)
        zero_lat = encode_clip_differentiable(tae, zero_in).permute(1, 0, 2, 3)[None].to(DTYPE)

    # 2. Load CausVid + merged AV2-664 LoRA, then attach Rank-32 LoRA across ALL 45 blocks (Base + VACE!)
    model = WanVACETransformer3DModel.from_pretrained(args.vace, subfolder="transformer",
                                                       torch_dtype=DTYPE, local_files_only=True).to(device)
    model, _ = load_vace_lora(model, args.base_lora, merge=True)
    load_backbone_weights(model, args.backbone, prefer_key="generator")
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=TARGET_REGEX_45BLK))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    print(f"Trainable 45-block Base+VACE LoRA params: {sum(p.numel() for p in trainable)/1e6:.2f}M (r={args.rank})", flush=True)

    # 3. Frozen driving-domain ResNet-18 perceptual extractor + trainable Multi-Scale PatchGAN Discriminator
    percep = DrivingResNetPerceptual(args.depth_net, device)
    disc = MultiScalePatchD().to(device)

    text = torch.zeros((1, 1, model.config.text_dim), dtype=DTYPE, device=device)
    scales = torch.full((len(model.config.vace_layers),), float(args.scale), dtype=DTYPE, device=device)

    train_ds = AV2EndToEndDataset(sorted(args.train_latents.glob("*.pt")), args.train_pairs)
    val_ds = AV2EndToEndDataset(sorted(args.val_latents.glob("*.pt")), args.val_pairs)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ev0 = evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid=args.out / "eval_step000.jpg")
    print(f"[STEP 000] {json.dumps(ev0)}", flush=True)

    opt_g = torch.optim.AdamW(trainable, lr=args.lr_g, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.lr_g * 0.1)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.lr_d * 0.1)

    t0 = perf_counter()
    rng_noise = torch.Generator(device="cpu").manual_seed(args.seed + 303)
    data_iter = iter(train_loader)
    history = [dict(step=0, **ev0)]
    best_percep = ev0["val_static_percep"]
    gan_warmup = 20

    for step in range(1, args.steps + 1):
        model.train()
        disc.train()
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        lg_sum = ld_sum = 0.0

        for _ in range(args.grad_accum):
            try:
                x_keep, mask_f, gt01, static_px, ctx_off, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x_keep, mask_f, gt01, static_px, ctx_off, _ = next(data_iter)

            x_keep = x_keep[0].to(device, non_blocking=True)
            mask_f = mask_f[0].to(device, non_blocking=True)
            gt01 = gt01[0].to(device, non_blocking=True)
            static_px = static_px[0].to(device, non_blocking=True)
            ctx_off = ctx_off.to(device=device, dtype=DTYPE, non_blocking=True)

            # Build exact LightTAE v2 context (what student actually sees at 31.95 FPS inference!)
            ctx_tae = build_tae_ctx(tae, x_keep, mask_f, zero_lat)
            sh = (1, 16, 5, ctx_tae.shape[3], ctx_tae.shape[4])
            x_init = torch.randn(sh, generator=rng_noise).to(device=device, dtype=DTYPE)
            eps1 = torch.randn(sh, generator=rng_noise).to(device=device, dtype=DTYPE)
            eps2 = torch.randn(sh, generator=rng_noise).to(device=device, dtype=DTYPE)

            # 1. Frozen 3-step CausVid teacher latent anchor (using clean official ctx_off!)
            with torch.no_grad():
                model.disable_adapters()
                x0_teacher = run_3step_teacher(model, x_init, ctx_off, text, scales, eps1, eps2)
                model.enable_adapters()

            # Subsample 8 frames for pixel perceptual + PatchGAN losses (lowers VRAM & speeds up backward!)
            sub_idx = torch.linspace(0, 16, 8, device=device).long()

            # 2. Forward 45-block 2-step student -> differentiable StreamLightTAE decoder -> RGB pixels
            x0_student = run_2step_student_45blk(model, x_init, ctx_tae, text, scales, eps2, use_ckpt=True)
            with torch.autocast("cuda", dtype=DTYPE):
                pred_rgb = decode_clip_differentiable(tae, x0_student[0].permute(1, 0, 2, 3))
                pred_c = pred_rgb.clamp(0.0, 1.0)

                # (a) Static pixel realism: L1 + DrivingResNetPerceptual + Sobel Edge against REAL AV2 camera photo!
                stat_sub = static_px[sub_idx]
                gt_sub = gt01[sub_idx]
                pr_sub = pred_c[sub_idx]
                denom_px = stat_sub.sum().clamp(min=1.0) * 3.0
                l_px_l1 = ((pred_rgb[sub_idx] - gt_sub).abs() * stat_sub).sum() / denom_px
                l_percep = percep(pr_sub * stat_sub, gt_sub * stat_sub)
                gx_p, gy_p = sobel_grad(pr_sub * stat_sub)
                gx_g, gy_g = sobel_grad(gt_sub * stat_sub)
                l_edge = F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g)

                # (b) Latent teacher trajectory anchor (keeps motion & 3D geometry rock-solid)
                l_lat = F.l1_loss(x0_student, x0_teacher) + 0.20 * F.mse_loss(x0_student, x0_teacher)

                loss_g = 0.55 * l_lat + 1.0 * l_px_l1 + 0.85 * l_percep + 0.25 * l_edge

                # (c) Multi-Scale PatchGAN adversarial loss on FULL generated RGB frames (sharpens holes & moving cars!)
                if step > gan_warmup:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    ramp = min(1.0, (step - gan_warmup) / 25.0)
                    (f1, f2), (ff1, ff2) = disc(pr_sub * 2.0 - 1.0)
                    with torch.no_grad():
                        _, (rf1, rf2) = disc(gt_sub * 2.0 - 1.0)
                    l_adv = -0.5 * (f1.mean() + f2.mean())
                    l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff1, rf1)) / len(ff1) + \
                           sum(F.l1_loss(a, b) for a, b in zip(ff2, rf2)) / len(ff2)
                    loss_g = loss_g + ramp * (0.03 * l_adv + 0.20 * l_fm)

            (loss_g / args.grad_accum).backward()
            if step > gan_warmup:
                for p in disc.parameters():
                    p.requires_grad_(True)
            lg_sum += loss_g.item() / args.grad_accum

            # 3. Update PatchGAN Discriminator (real AV2 camera frames vs detached generated frames)
            with torch.autocast("cuda", dtype=DTYPE):
                (r1, r2), _ = disc(gt_sub * 2.0 - 1.0)
                (f1, f2), _ = disc(pr_sub.detach() * 2.0 - 1.0)
                loss_d = 0.5 * (
                    F.relu(1.0 - r1).mean() + F.relu(1.0 + f1).mean() +
                    F.relu(1.0 - r2).mean() + F.relu(1.0 + f2).mean()
                )
            (loss_d / args.grad_accum).backward()
            ld_sum += loss_d.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_g.step()
        sched_g.step()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        sched_d.step()

        if step % 10 == 0 or step == 1:
            print(f"step {step:03d}/{args.steps} lg={lg_sum:.4f} ld={ld_sum:.4f} lr={sched_g.get_last_lr()[0]:.2e} "
                  f"elapsed={perf_counter()-t0:.1f}s", flush=True)

        if step % 40 == 0 or step == args.steps:
            ev = evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device,
                          save_grid=args.out / f"eval_step{step:03d}.jpg")
            print(f"[EVAL step {step:03d}] {json.dumps(ev)}", flush=True)
            history.append(dict(step=step, **ev))
            meta = dict(step=step, lora_alpha=args.rank, target_modules=TARGET_REGEX_45BLK,
                        student_steps=list(STUDENT_STEPS), scale=args.scale, **ev)
            save_lora(model, args.out / f"photoreal45_step{step:03d}.pt", meta)
            if ev["val_static_percep"] < best_percep:
                best_percep = ev["val_static_percep"]
                save_lora(model, args.out / "photoreal45_best.pt", meta)

    (args.out / "photoreal45_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DONE in {perf_counter()-t0:.1f}s! Best val_static_percep={best_percep:.4f}", flush=True)


if __name__ == "__main__":
    main()
