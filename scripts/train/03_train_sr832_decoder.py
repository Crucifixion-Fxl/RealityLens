"""Stage 2b: Train 640x368 -> Native 832x480 ResidualSRHead PatchGAN LightTAE v2 Decoder."""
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
from realitylens.engine import StreamLightTAE, StreamWanVAE, chunk_ticks
from realitylens.training import (
    DrivingResNetPerceptual,
    MultiScalePatchD,
    SR832Dataset,
    decode_clip_sr_differentiable,
    laplacian_highfreq_loss,
    sobel_grad,
    ssim_loss,
)

LAT_WH = (640, 368)
OUT_WH = (832, 480)


@torch.inference_mode()
def ensure_640_latents(vace_dir: Path, data_dir: Path, cache_dir: Path, device: torch.device):
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_files = sorted((data_dir / "train").glob("*.pt")) + sorted((data_dir / "val").glob("*.pt"))
    missing = [f for f in all_files if not (cache_dir / f.parent.name / f.name).exists()]
    if not missing:
        print(f"All {len(all_files)} 640x368 teacher latents already cached in {cache_dir}", flush=True)
        return
    print(f"Caching {len(missing)}/{len(all_files)} 640x368 Official-VAE latents...", flush=True)
    vae_off = AutoencoderKLWan.from_pretrained(vace_dir, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    vs = StreamWanVAE(vae_off, device)
    t0 = perf_counter()
    for i, f in enumerate(missing):
        d = torch.load(f, map_location="cpu", weights_only=False)
        out_f = cache_dir / f.parent.name / f.name
        out_f.parent.mkdir(parents=True, exist_ok=True)
        res = {}
        for key, out_key in (("rgb_teacher", "z_teach_640"), ("rgb_real_hd", "z_real_640")):
            arr640 = np.stack([cv2.resize(im, LAT_WH, interpolation=cv2.INTER_AREA) for im in d[key]], axis=0)
            vs.reset()
            lats = []
            for k in range(5):
                vid = torch.from_numpy(np.ascontiguousarray(arr640[chunk_ticks(k)])).to(device)
                vid = vid.permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0)
                lats.append(vs.encode("s", vid))
            res[out_key] = torch.cat(lats, dim=2).to(torch.bfloat16).cpu()
        torch.save(res, out_f)
        if (i + 1) % 20 == 0 or i + 1 == len(missing):
            print(f"  cached {i + 1}/{len(missing)} in {perf_counter() - t0:.1f}s", flush=True)
    del vae_off, vs
    torch.cuda.empty_cache()


@torch.no_grad()
def eval_sr(tae: StreamLightTAE, percep: DrivingResNetPerceptual, val_loader: DataLoader, device: torch.device):
    tae.eval()
    psnrs, perceps, sh_pred, sh_ref = [], [], [], []
    vis_gt, vis_pr = [], []
    for i, (z_t, rgb_t, z_r, rgb_r) in enumerate(val_loader):
        z_t, rgb_t = z_t[0].to(device), rgb_t[0].to(device)
        z_r, rgb_r = z_r[0].to(device), rgb_r[0].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr_t = decode_clip_sr_differentiable(tae, z_t).clamp(0.0, 1.0)
            pr_r = decode_clip_sr_differentiable(tae, z_r).clamp(0.0, 1.0)
            pl = 0.5 * (percep(pr_t[::2], rgb_t[::2]).item() + percep(pr_r[::2], rgb_r[::2]).item())
        mse = 0.5 * ((pr_t - rgb_t).square().mean().item() + (pr_r - rgb_r).square().mean().item())
        psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-8)))
        perceps.append(pl)

        pt_u8 = (pr_t.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        gt_u8 = (rgb_t.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        sh_pred.append(np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in pt_u8]))
        sh_ref.append(np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in gt_u8]))
        if i < 3:
            vis_gt.append(gt_u8[8])
            vis_pr.append(pt_u8[8])

    return dict(
        val_psnr_db=round(float(np.mean(psnrs)), 3),
        val_percep=round(float(np.mean(perceps)), 4),
        val_lap_pred=round(float(np.mean(sh_pred)), 1),
        val_lap_ref=round(float(np.mean(sh_ref)), 1),
        val_sharp_ratio=round(float(np.mean(sh_pred) / max(np.mean(sh_ref), 1e-6)), 4),
    ), vis_gt, vis_pr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--init-tae", type=Path, default=Path("/work/models/lightvae/lighttaew2_1_v2_av2_rt.safetensors"))
    parser.add_argument("--depth-net", type=Path, default=Path("/work/models/df/depth_net.pth"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache640", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    ensure_640_latents(args.vace, args.data, args.cache640, device)

    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    tae = StreamLightTAE(args.init_tae, mean, std, device=device, dtype=torch.float32, out_wh=OUT_WH, enable_sr=True)
    for p in tae.encoder.parameters():
        p.requires_grad_(False)
    for p in list(tae.decoder.parameters()) + list(tae.sr_head.parameters()):
        p.requires_grad_(True)

    percep = DrivingResNetPerceptual(args.depth_net, device)
    disc = MultiScalePatchD().to(device)

    train_files = sorted((args.data / "train").glob("*.pt"))
    val_files = sorted((args.data / "val").glob("*.pt"))
    train_loader = DataLoader(SR832Dataset(train_files, args.cache640), batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(SR832Dataset(val_files, args.cache640), batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ev0, vis_gt, vis_bef = eval_sr(tae, percep, val_loader, device)
    print(f"[BEFORE Bilinear 640->832] {json.dumps(ev0)}", flush=True)
    history = [dict(epoch=0, **ev0)]

    opt_g = torch.optim.AdamW([
        {"params": tae.decoder.parameters(), "lr": 1.2e-4},
        {"params": tae.sr_head.parameters(), "lr": 4.0e-4},
    ], betas=(0.5, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2.0e-4, betas=(0.5, 0.99), weight_decay=1e-4)
    total_steps = args.epochs * len(train_files) * 2
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_steps, eta_min=1.5e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=total_steps, eta_min=2.0e-5)

    gan_warmup, best_score, gstep, t0 = len(train_files), 1e9, 0, perf_counter()
    for ep in range(1, args.epochs + 1):
        tae.decoder.train()
        tae.sr_head.train()
        disc.train()
        lg_s = ld_s = 0.0
        n_it = 0
        for z_t, rgb_t, z_r, rgb_r in train_loader:
            for z_in, gt01 in (
                (z_t[0].to(device, non_blocking=True), rgb_t[0].to(device, non_blocking=True)),
                (z_r[0].to(device, non_blocking=True), rgb_r[0].to(device, non_blocking=True)),
            ):
                sub = torch.linspace(0, 16, 6, device=device).long()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        pr_det = decode_clip_sr_differentiable(tae, z_in).clamp(0.0, 1.0)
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
                    pred = decode_clip_sr_differentiable(tae, z_in)
                    pred_c = pred.clamp(0.0, 1.0)
                    gx_p, gy_p = sobel_grad(pred)
                    gx_g, gy_g = sobel_grad(gt01)
                    loss_g = (
                        1.0 * F.l1_loss(pred, gt01)
                        + 0.95 * percep(pred_c[sub], gt01[sub])
                        + 0.30 * (F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g))
                        + 0.45 * laplacian_highfreq_loss(pred_c[sub], gt01[sub])
                        + 0.10 * ssim_loss(pred_c[sub], gt01[sub])
                    )
                    if gstep >= gan_warmup:
                        ramp = min(1.0, (gstep - gan_warmup) / 160.0)
                        (f1, f2), (ff1, ff2) = disc(pred_c[sub] * 2.0 - 1.0)
                        with torch.no_grad():
                            _, (rf1, rf2) = disc(gt_m)
                        l_adv = -0.5 * (f1.mean() + f2.mean())
                        l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff1, rf1)) / len(ff1) + sum(F.l1_loss(a, b) for a, b in zip(ff2, rf2)) / len(ff2)
                        loss_g = loss_g + ramp * (0.055 * l_adv + 0.30 * l_fm)

                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(list(tae.decoder.parameters()) + list(tae.sr_head.parameters()), 1.0)
                opt_g.step()
                sched_g.step()
                for p in disc.parameters():
                    p.requires_grad_(True)
                lg_s += loss_g.item()
                ld_s += loss_d.item()
                n_it += 1
                gstep += 1

        if ep % 2 == 0 or ep == args.epochs:
            ev, _, vis_aft = eval_sr(tae, percep, val_loader, device)
            print(f"[SR ep {ep:02d}/{args.epochs}] lg={lg_s/n_it:.4f} ld={ld_s/n_it:.4f} elapsed={perf_counter()-t0:.1f}s | {json.dumps(ev)}", flush=True)
            history.append(dict(epoch=ep, **ev))
            score = ev["val_percep"] - 0.04 * min(ev["val_sharp_ratio"], 1.0)
            if score < best_score:
                best_score = score
                sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in tae.state_dict().items()}
                save_file(sd, str(args.out / "lighttaew2_1_v2_hd832_sr.safetensors"))

    pw, ph = 640, 368
    canvas = Image.new("RGB", (pw * 3, (ph + 24) * len(vis_gt)), "#14171c")
    draw = ImageDraw.Draw(canvas)
    for r, (gt, bef, aft) in enumerate(zip(vis_gt, vis_bef, vis_aft)):
        y = r * (ph + 24)
        for c, (lbl, im) in enumerate((("Official Wan2.1 VAE (Native 832x480)", gt), ("Bilinear 640x368 -> 832x480", bef), ("Ours: StreamLightTAE + SR-832 PatchGAN", aft))):
            draw.text((c * pw + 8, y + 5), lbl, fill="white")
            canvas.paste(Image.fromarray(cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)), (c * pw, y + 24))
    canvas.save(args.out / "sr832_dec_compare.jpg", quality=94)
    (args.out / "sr832_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DONE SR-832 DECODER! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
