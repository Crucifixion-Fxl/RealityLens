"""Stage 2a: Train True-HD 832x480 LightTAE v2 encoder (cos=0.9933) and PatchGAN perceptual decoder."""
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
from diffusers import AutoencoderKLWan
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from mrv.wan_cond import vae_stats
from realitylens.engine import StreamLightTAE
from realitylens.training import (
    DrivingResNetPerceptual,
    HD832CodecDataset,
    MultiScalePatchD,
    decode_clip_differentiable,
    encode_clip_differentiable,
    laplacian_highfreq_loss,
    sobel_grad,
    ssim_loss,
)

WH = (832, 480)


@torch.no_grad()
def eval_codec(tae: StreamLightTAE, percep: DrivingResNetPerceptual, val_loader: DataLoader, device: torch.device):
    tae.eval()
    cos_k, mae_k, psnrs, perceps, sh_pred, sh_ref = [], [], [], [], [], []
    vis_gt, vis_pr = [], []
    for i, (ctrl_rgb, z_keep, _, z_teach, rgb_teach, z_real, rgb_real) in enumerate(val_loader):
        ctrl_rgb, z_keep = ctrl_rgb.to(device), z_keep[0].to(device)
        z_teach, rgb_teach = z_teach[0].to(device), rgb_teach[0].to(device)
        z_real, rgb_real = z_real[0].to(device), rgb_real[0].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pk = encode_clip_differentiable(tae, ctrl_rgb)
            pr_t = decode_clip_differentiable(tae, z_teach).clamp(0.0, 1.0)
            pr_r = decode_clip_differentiable(tae, z_real).clamp(0.0, 1.0)
            pl = 0.5 * (percep(pr_t[::2], rgb_teach[::2]).item() + percep(pr_r[::2], rgb_real[::2]).item())
        cos_k.append(F.cosine_similarity(pk.flatten(), z_keep.flatten(), dim=0).item())
        mae_k.append((pk - z_keep).abs().mean().item())
        mse = 0.5 * ((pr_t - rgb_teach).square().mean().item() + (pr_r - rgb_real).square().mean().item())
        psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-8)))
        perceps.append(pl)

        pt_u8 = (pr_t.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        gt_u8 = (rgb_teach.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        sh_pred.append(np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in pt_u8]))
        sh_ref.append(np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in gt_u8]))
        if i < 3:
            vis_gt.append(gt_u8[8])
            vis_pr.append(pt_u8[8])

    return dict(
        val_cos_keep=round(float(np.mean(cos_k)), 4),
        val_mae_keep=round(float(np.mean(mae_k)), 4),
        val_psnr_db=round(float(np.mean(psnrs)), 3),
        val_percep=round(float(np.mean(perceps)), 4),
        val_lap_pred=round(float(np.mean(sh_pred)), 1),
        val_lap_ref=round(float(np.mean(sh_ref)), 1),
        val_sharp_ratio=round(float(np.mean(sh_pred) / max(np.mean(sh_ref), 1e-6)), 4),
    ), vis_gt, vis_pr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--init-tae", type=Path, default=Path("/work/models/lightvae/lighttaew2_1_v2.safetensors"))
    parser.add_argument("--depth-net", type=Path, default=Path("/work/models/df/depth_net.pth"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--enc-epochs", type=int, default=6)
    parser.add_argument("--dec-epochs", type=int, default=12)
    parser.add_argument("--lr-enc", type=float, default=1.5e-4)
    parser.add_argument("--lr-g", type=float, default=1.5e-4)
    parser.add_argument("--lr-d", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    tae = StreamLightTAE(args.init_tae, mean, std, device=device, dtype=torch.float32)
    percep = DrivingResNetPerceptual(args.depth_net, device)
    disc = MultiScalePatchD().to(device)

    train_files = sorted((args.data / "train").glob("*.pt"))
    val_files = sorted((args.data / "val").glob("*.pt"))
    train_loader = DataLoader(HD832CodecDataset(train_files), batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(HD832CodecDataset(val_files), batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ev0, vis_gt, vis_bef = eval_codec(tae, percep, val_loader, device)
    print(f"[BEFORE] {json.dumps(ev0)}", flush=True)
    history = [dict(stage="before", **ev0)]

    # Stage 1: Encoder alignment
    for p in tae.decoder.parameters():
        p.requires_grad_(False)
    for p in tae.encoder.parameters():
        p.requires_grad_(True)
    opt_e = torch.optim.AdamW(tae.encoder.parameters(), lr=args.lr_enc, weight_decay=1e-4)
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=args.enc_epochs * len(train_files), eta_min=1e-5)
    zero_in = torch.zeros((1, 3, 17, WH[1], WH[0]), device=device)

    t0 = perf_counter()
    for ep in range(1, args.enc_epochs + 1):
        tae.encoder.train()
        ls = []
        for si, (ctrl_rgb, z_keep, z_zero, _, _, z_real, rgb_real) in enumerate(train_loader):
            ctrl_rgb = ctrl_rgb.to(device, non_blocking=True)
            z_keep, z_zero, z_real = z_keep[0].to(device, non_blocking=True), z_zero[0].to(device, non_blocking=True), z_real[0].to(device, non_blocking=True)
            x_real = rgb_real[0].permute(1, 0, 2, 3)[None].to(device, non_blocking=True).mul(2.0).sub(1.0)
            opt_e.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pk = encode_clip_differentiable(tae, ctrl_rgb)
                pr = encode_clip_differentiable(tae, x_real)
                l_k = F.l1_loss(pk, z_keep) + 0.5 * F.mse_loss(pk, z_keep) + 0.25 * (1.0 - F.cosine_similarity(pk, z_keep, dim=1).mean())
                l_r = F.l1_loss(pr, z_real) + 0.5 * F.mse_loss(pr, z_real) + 0.25 * (1.0 - F.cosine_similarity(pr, z_real, dim=1).mean())
                loss = 1.3 * l_k + 0.7 * l_r
                if si % 8 == 0:
                    pz = encode_clip_differentiable(tae, zero_in)
                    loss = loss + 0.5 * (F.l1_loss(pz, z_zero) + F.mse_loss(pz, z_zero))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tae.encoder.parameters(), 1.0)
            opt_e.step()
            sched_e.step()
            ls.append(loss.item())
        if ep in (2, 4, args.enc_epochs):
            ev, _, _ = eval_codec(tae, percep, val_loader, device)
            print(f"[ENC ep {ep}/{args.enc_epochs}] loss={np.mean(ls):.4f} elapsed={perf_counter()-t0:.1f}s | {json.dumps(ev)}", flush=True)
            history.append(dict(stage=f"enc_ep{ep}", **ev))

    # Stage 2: PatchGAN + Perceptual Decoder
    for p in tae.encoder.parameters():
        p.requires_grad_(False)
    for p in tae.decoder.parameters():
        p.requires_grad_(True)
    opt_g = torch.optim.AdamW(tae.decoder.parameters(), lr=args.lr_g, betas=(0.5, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)
    total_steps = args.dec_epochs * len(train_files) * 2
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=total_steps, eta_min=2e-5)

    gan_warmup, best_score, gstep, t1 = len(train_files), 1e9, 0, perf_counter()
    for ep in range(1, args.dec_epochs + 1):
        tae.decoder.train()
        disc.train()
        lg_s = ld_s = 0.0
        n_it = 0
        for _, _, _, z_teach, rgb_teach, z_real, rgb_real in train_loader:
            for z_in, gt01 in (
                (z_teach[0].to(device, non_blocking=True), rgb_teach[0].to(device, non_blocking=True)),
                (z_real[0].to(device, non_blocking=True), rgb_real[0].to(device, non_blocking=True)),
            ):
                sub = torch.linspace(0, 16, 6, device=device).long()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        pr_det = decode_clip_differentiable(tae, z_in).clamp(0.0, 1.0)
                    gt_m, pr_m = gt01[sub] * 2.0 - 1.0, pr_det[sub] * 2.0 - 1.0
                    (r1, r2), _ = disc(gt_m)
                    (f1, f2), _ = disc(pr_m)
                    loss_d = 0.5 * (F.relu(1.0 - r1).mean() + F.relu(1.0 + f1).mean() + F.relu(1.0 - r2).mean() + F.relu(1.0 + f2).mean())
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()
                sched_d.step()

                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = decode_clip_differentiable(tae, z_in)
                    pred_c = pred.clamp(0.0, 1.0)
                    gx_p, gy_p = sobel_grad(pred)
                    gx_g, gy_g = sobel_grad(gt01)
                    loss_g = (
                        1.0 * F.l1_loss(pred, gt01)
                        + 0.85 * percep(pred_c[sub], gt01[sub])
                        + 0.25 * (F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g))
                        + 0.35 * laplacian_highfreq_loss(pred_c[sub], gt01[sub])
                        + 0.10 * ssim_loss(pred_c[sub], gt01[sub])
                    )
                    if gstep >= gan_warmup:
                        ramp = min(1.0, (gstep - gan_warmup) / 160.0)
                        (f1, f2), (ff1, ff2) = disc(pred_c[sub] * 2.0 - 1.0)
                        with torch.no_grad():
                            _, (rf1, rf2) = disc(gt_m)
                        l_adv = -0.5 * (f1.mean() + f2.mean())
                        l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff1, rf1)) / len(ff1) + sum(F.l1_loss(a, b) for a, b in zip(ff2, rf2)) / len(ff2)
                        loss_g = loss_g + ramp * (0.04 * l_adv + 0.25 * l_fm)

                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(tae.decoder.parameters(), 1.0)
                opt_g.step()
                sched_g.step()
                for p in disc.parameters():
                    p.requires_grad_(True)
                lg_s += loss_g.item()
                ld_s += loss_d.item()
                n_it += 1
                gstep += 1

        if ep % 2 == 0 or ep == args.dec_epochs:
            ev, _, vis_aft = eval_codec(tae, percep, val_loader, device)
            print(f"[DEC ep {ep:02d}/{args.dec_epochs}] lg={lg_s/n_it:.4f} ld={ld_s/n_it:.4f} elapsed={perf_counter()-t1:.1f}s | {json.dumps(ev)}", flush=True)
            history.append(dict(stage=f"dec_ep{ep}", **ev))
            score = ev["val_percep"] - 0.03 * min(ev["val_sharp_ratio"], 1.0)
            if score < best_score:
                best_score = score
                sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in tae.state_dict().items()}
                save_file(sd, str(args.out / "lighttaew2_1_v2_hd832_rt.safetensors"))

    pw, ph = 640, 368
    canvas = Image.new("RGB", (pw * 3, (ph + 24) * len(vis_gt)), "#14171c")
    draw = ImageDraw.Draw(canvas)
    for r, (gt, bef, aft) in enumerate(zip(vis_gt, vis_bef, vis_aft)):
        y = r * (ph + 24)
        for c, (lbl, im) in enumerate((("Official Wan2.1 VAE (832x480)", gt), ("Before FastTAE", bef), ("After True-HD PatchGAN FastTAE", aft))):
            draw.text((c * pw + 8, y + 5), lbl, fill="white")
            canvas.paste(Image.fromarray(cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)), (c * pw, y + 24))
    canvas.save(args.out / "hd832_dec_compare.jpg", quality=94)
    (args.out / "hd832_codec_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DONE HD-832 CODEC! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
