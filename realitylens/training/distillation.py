"""Shared two-step distillation inputs and teacher-based validation for stages 04 and 05."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from realitylens.engine.codec import StreamLightTAE
from realitylens.evaluation.metrics import lap_sharpness
from realitylens.training.diff_codec import (
    decode_clip_sr_differentiable,
    encode_clip_differentiable,
    run_2step_student,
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
        sh_p.append(lap_sharpness(pr_u8))
        sh_t.append(lap_sharpness(gt_u8))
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
