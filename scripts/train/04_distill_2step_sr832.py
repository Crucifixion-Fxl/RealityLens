"""Stage 3: End-to-End 2-Step (1000 -> 522) 45-Block Rank-64 Distillation through SR-832 Decoder."""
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
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
from peft import LoraConfig
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from mrv.wan_cond import vae_stats
from realitylens.engine import StreamLightTAE, TARGET_REGEX_45BLK, load_backbone_weights, load_vace_lora, save_lora
from realitylens.training import (
    DrivingResNetPerceptual,
    HD832SR2StepDataset,
    MultiScalePatchD,
    decode_clip_sr_differentiable,
    encode_clip_differentiable,
    laplacian_highfreq_loss,
    run_2step_student,
    sobel_grad,
)

DTYPE = torch.bfloat16
LAT_WH = (640, 368)
OUT_WH = (832, 480)


def make_noise(seed_id: int, lh: int, lw: int, device: torch.device):
    planes = [
        torch.randn((1, 16, 1, lh, lw), generator=torch.Generator().manual_seed(seed_id * 1_000_003 + p_idx))
        for p_idx in range(5)
    ]
    x0 = torch.cat(planes, dim=2).to(device=device, dtype=DTYPE)
    g1 = torch.Generator().manual_seed(2**31 + seed_id * 1_000_003 + 1)
    eps1 = torch.randn((1, 16, 5, lh, lw), generator=g1).to(device=device, dtype=DTYPE)
    return x0, eps1


@torch.no_grad()
def build_tae_ctx(tae: StreamLightTAE, ctrl_rgb: torch.Tensor, mask_f: torch.Tensor, zero_lat: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=DTYPE):
        z_keep = encode_clip_differentiable(tae, ctrl_rgb)
    keep = z_keep.permute(1, 0, 2, 3)[None].to(DTYPE)
    mask = mask_f.permute(1, 0, 2, 3)[None].to(DTYPE)
    return torch.cat([keep, zero_lat.to(DTYPE), mask], dim=1)


@torch.no_grad()
def evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid: Path | None = None):
    model.eval()
    lat_l1s, lat_coss, psnrs, perceps, sh_p, sh_t, vis_rows = [], [], [], [], [], [], []
    lh, lw = LAT_WH[1] // 8, LAT_WH[0] // 8
    for i, (ctrl_rgb, mask_f, z_teach, rgb_teach, _, seed_id) in enumerate(val_loader):
        ctrl_rgb, mask_f = ctrl_rgb.to(device), mask_f[0].to(device)
        z_teach, rgb_teach = z_teach.to(device), rgb_teach[0].to(device)
        ctx = build_tae_ctx(tae, ctrl_rgb, mask_f, zero_lat)
        x_init, eps1 = make_noise(int(seed_id.item()), lh, lw, device)

        x0_s = run_2step_student(model, x_init, eps1, ctx, text, scales, prev_clean=None, use_ckpt=False)
        lat_l1s.append(F.l1_loss(x0_s, z_teach).item())
        lat_coss.append(F.cosine_similarity(x0_s.flatten(), z_teach.flatten(), dim=0).item())
        with torch.autocast("cuda", dtype=DTYPE):
            pred = decode_clip_sr_differentiable(tae, x0_s[0].permute(1, 0, 2, 3), out_hw=(OUT_WH[1], OUT_WH[0])).clamp(0.0, 1.0)
            pl = percep(pred[::2], rgb_teach[::2]).item()
        psnrs.append(10.0 * math.log10(1.0 / max((pred - rgb_teach).square().mean().item(), 1e-8)))
        perceps.append(pl)

        pr_u8 = (pred.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        gt_u8 = (rgb_teach.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        sh_p.append(np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in pr_u8]))
        sh_t.append(np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in gt_u8]))
        if i < 3:
            vis_rows.append((gt_u8[8], pr_u8[8]))

    if save_grid is not None and vis_rows:
        pw, ph = 640, 368
        canvas = Image.new("RGB", (pw * 2, (ph + 24) * len(vis_rows)), "#14171c")
        draw = ImageDraw.Draw(canvas)
        for r, (gt, pr) in enumerate(vis_rows):
            y = r * (ph + 24)
            for c, (lbl, im) in enumerate((("Offline 832x480 3-Step Teacher", gt), ("RealityLens 2-Step + SR-832 (33 FPS)", pr))):
                draw.text((c * pw + 8, y + 5), lbl, fill="white")
                canvas.paste(Image.fromarray(cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)), (c * pw, y + 24))
        canvas.save(save_grid, quality=94)

    model.train()
    return dict(
        val_lat_l1=round(float(np.mean(lat_l1s)), 4),
        val_lat_cos=round(float(np.mean(lat_coss)), 4),
        val_psnr_vs_teacher=round(float(np.mean(psnrs)), 3),
        val_percep_vs_teacher=round(float(np.mean(perceps)), 4),
        val_lap_pred=round(float(np.mean(sh_p)), 1),
        val_lap_teacher=round(float(np.mean(sh_t)), 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--backbone", type=Path, default=Path("/work/generator.pt"))
    parser.add_argument("--base-lora", type=Path, required=True)
    parser.add_argument("--tae-path", type=Path, required=True)
    parser.add_argument("--depth-net", type=Path, default=Path("/work/models/df/depth_net.pth"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache640", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-g", type=float, default=3.5e-5)
    parser.add_argument("--lr-d", type=float, default=1.5e-4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--scale", type=float, default=1.3)
    parser.add_argument("--eval-every", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=DTYPE, local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    tae = StreamLightTAE(args.tae_path, mean, std, device=device, dtype=DTYPE, out_wh=OUT_WH).eval()
    assert tae.sr_head is not None, "Expected SR-832 LightTAE checkpoint with sr_head"
    for p in tae.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        zero_lat = encode_clip_differentiable(tae, torch.zeros((1, 3, 17, LAT_WH[1], LAT_WH[0]), device=device, dtype=DTYPE)).permute(1, 0, 2, 3)[None].to(DTYPE)

    model = WanVACETransformer3DModel.from_pretrained(args.vace, subfolder="transformer", torch_dtype=DTYPE, local_files_only=True).to(device)
    model, _ = load_vace_lora(model, args.base_lora, merge=True)
    load_backbone_weights(model, args.backbone, prefer_key="generator")
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=TARGET_REGEX_45BLK))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()

    percep = DrivingResNetPerceptual(args.depth_net, device)
    disc = MultiScalePatchD().to(device)
    text = torch.zeros((1, 1, model.config.text_dim), dtype=DTYPE, device=device)
    scales = torch.full((len(model.config.vace_layers),), float(args.scale), dtype=DTYPE, device=device)

    train_loader = DataLoader(HD832SR2StepDataset(sorted((args.data / "train").glob("*.pt")), args.cache640), batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(HD832SR2StepDataset(sorted((args.data / "val").glob("*.pt")), args.cache640), batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ev0 = evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid=args.out / "eval_step000.jpg")
    print(f"[STEP 000] {json.dumps(ev0)}", flush=True)

    opt_g = torch.optim.AdamW(trainable, lr=args.lr_g, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.lr_g * 0.1)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.lr_d * 0.1)

    t0, data_iter, history = perf_counter(), iter(train_loader), [dict(step=0, **ev0)]
    best_score = ev0["val_percep_vs_teacher"] - 0.03 * min(ev0["val_lap_pred"] / max(ev0["val_lap_teacher"], 1.0), 1.0)
    gan_warmup, lh, lw = 16, LAT_WH[1] // 8, LAT_WH[0] // 8

    for step in range(1, args.steps + 1):
        model.train()
        disc.train()
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        lg_s = ld_s = 0.0

        for acc_i in range(args.grad_accum):
            try:
                ctrl_rgb, mask_f, z_teach, rgb_teach, rgb_real, seed_id = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                ctrl_rgb, mask_f, z_teach, rgb_teach, rgb_real, seed_id = next(data_iter)

            ctrl_rgb, mask_f = ctrl_rgb.to(device, non_blocking=True), mask_f[0].to(device, non_blocking=True)
            z_teach = z_teach.to(device, non_blocking=True)
            rgb_teach, rgb_real = rgb_teach[0].to(device, non_blocking=True), rgb_real[0].to(device, non_blocking=True)

            ctx_tae = build_tae_ctx(tae, ctrl_rgb, mask_f, zero_lat)
            x_init, eps1 = make_noise(int(seed_id.item()), lh, lw, device)
            prev_clean = z_teach[:, :, :1] if ((step + acc_i) % 2 == 1) else None
            sub = torch.linspace(0, 16, 6, device=device).long()

            x0_s = run_2step_student(model, x_init, eps1, ctx_tae, text, scales, prev_clean=prev_clean, use_ckpt=True)
            with torch.autocast("cuda", dtype=DTYPE):
                pred_rgb = torch.utils.checkpoint.checkpoint(
                    lambda z: decode_clip_sr_differentiable(tae, z, out_hw=(OUT_WH[1], OUT_WH[0])),
                    x0_s[0].permute(1, 0, 2, 3),
                    use_reentrant=False,
                )
                pred_c = pred_rgb.clamp(0.0, 1.0)
                gx_p, gy_p = sobel_grad(pred_c[sub])
                gx_g, gy_g = sobel_grad(rgb_teach[sub])
                loss_g = (
                    0.45 * (F.l1_loss(x0_s, z_teach) + 0.20 * F.mse_loss(x0_s, z_teach))
                    + 0.75 * F.l1_loss(pred_rgb[sub], rgb_teach[sub])
                    + 1.25 * percep(pred_c[sub], rgb_teach[sub])
                    + 0.35 * (F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g))
                    + 0.50 * laplacian_highfreq_loss(pred_c[sub], rgb_teach[sub])
                )
                if step > gan_warmup:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    ramp = min(1.0, (step - gan_warmup) / 24.0)
                    (f1, f2), (ff1, ff2) = disc(pred_c[sub] * 2.0 - 1.0)
                    with torch.no_grad():
                        _, (rf1, rf2) = disc(rgb_teach[sub] * 2.0 - 1.0)
                    l_adv = -0.5 * (f1.mean() + f2.mean())
                    l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff1, rf1)) / len(ff1) + sum(F.l1_loss(a, b) for a, b in zip(ff2, rf2)) / len(ff2)
                    loss_g = loss_g + ramp * (0.06 * l_adv + 0.30 * l_fm)

            (loss_g / args.grad_accum).backward()
            if step > gan_warmup:
                for p in disc.parameters():
                    p.requires_grad_(True)
            lg_s += loss_g.item() / args.grad_accum

            real_ref = rgb_real[sub] if ((step + acc_i) % 2 == 0) else rgb_teach[sub]
            with torch.autocast("cuda", dtype=DTYPE):
                (r1, r2), _ = disc(real_ref * 2.0 - 1.0)
                (f1, f2), _ = disc(pred_c[sub].detach() * 2.0 - 1.0)
                loss_d = 0.5 * (F.relu(1.0 - r1).mean() + F.relu(1.0 + f1).mean() + F.relu(1.0 - r2).mean() + F.relu(1.0 + f2).mean())
            (loss_d / args.grad_accum).backward()
            ld_s += loss_d.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_g.step()
        sched_g.step()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        sched_d.step()

        if step % 10 == 0 or step == 1:
            print(f"step {step:03d}/{args.steps} lg={lg_s:.4f} ld={ld_s:.4f} elapsed={perf_counter()-t0:.1f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid=args.out / f"eval_step{step:03d}.jpg")
            print(f"[EVAL step {step:03d}] {json.dumps(ev)}", flush=True)
            history.append(dict(step=step, **ev))
            meta = dict(step=step, lora_alpha=args.rank, target_modules=TARGET_REGEX_45BLK, student_steps=[1000, 522], scale=args.scale, wh=list(LAT_WH), out_wh=list(OUT_WH), **ev)
            save_lora(model, args.out / f"hd832_2step_sr_s{step:03d}.pt", meta)
            sc = ev["val_percep_vs_teacher"] - 0.03 * min(ev["val_lap_pred"] / max(ev["val_lap_teacher"], 1.0), 1.0)
            if sc < best_score:
                best_score = sc
                save_lora(model, args.out / "hd832_2step_sr_best.pt", meta)

    (args.out / "hd832_2step_sr_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DONE HD-832 2-STEP SR DISTILLATION in {perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
