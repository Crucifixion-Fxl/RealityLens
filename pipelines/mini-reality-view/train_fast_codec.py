"""Distill LightTAE v2 encoder to match Wan2.1 StreamWanVAE (21x faster encode) and fine-tune LightTAE v2 decoder
for AV2 photorealism (true-to-life colors, crisp edges, natural micro-texture) with zero extra runtime overhead.

Produces a drop-in safetensors checkpoint compatible with StreamLightTAE (same architecture & keys).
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
from diffusers import AutoencoderKLWan
from safetensors.torch import save_file

from causal_vace_rt import StreamLightTAE, _MemBlock, _TPool, _TGrow, chunk_ticks
from mrv.wan_cond import vae_stats
from train_causal_av2 import clean_coverage_mask, resize_clip

WH = (640, 368)


def encode_clip_differentiable(tae: StreamLightTAE, x_m11: torch.Tensor) -> torch.Tensor:
    """Differentiable causal 5-chunk encoding matching StreamLightTAE.encode bit-for-bit.
    x_m11: [1, 3, 17, H, W] in [-1, 1] -> [5, 16, h, w] normalized Wan2.1 latents.
    """
    x01_all = x_m11[0].permute(1, 0, 2, 3).add(1.0).mul(0.5).clamp(0.0, 1.0)  # [17, 3, H, W]
    mem = {}
    outs = []
    for k in range(5):
        ticks = chunk_ticks(k)
        x01 = x01_all[ticks]
        if k == 0:
            x01 = x01.repeat(4, 1, 1, 1)
        work = x01
        cur_T = work.shape[0]
        for idx, b in enumerate(tae.encoder):
            if isinstance(b, _MemBlock):
                prev = mem.get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    mem[idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    mem[idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TPool):
                work = b(work)
                cur_T //= b.stride
            else:
                work = b(work)
        outs.append(work)  # [1, 16, h, w]
    z = torch.cat(outs, dim=0)  # [5, 16, h, w]
    mean = tae.mean[0, :, 0]  # [16, 1, 1]
    inv_std = tae.inv_std[0, :, 0]
    return (z.float() - mean) * inv_std


def decode_clip_differentiable(tae: StreamLightTAE, z_norm: torch.Tensor) -> torch.Tensor:
    """Differentiable causal 5-chunk decoding matching StreamLightTAE.decode bit-for-bit.
    z_norm: [5, 16, h, w] -> [17, 3, H, W] in [0, 1].
    """
    mean = tae.mean[0, :, 0]
    std = tae.std[0, :, 0]
    z_raw_all = (z_norm.float() * std + mean).to(tae.decoder[1].weight.dtype)
    mem = {}
    outs = []
    for k in range(5):
        work = z_raw_all[k:k + 1]  # [1, 16, h, w]
        cur_T = 1
        for idx, b in enumerate(tae.decoder):
            if isinstance(b, _MemBlock):
                prev = mem.get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    mem[idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    mem[idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TGrow):
                work = b(work)
                cur_T *= b.stride
            else:
                work = b(work)
        if k == 0:
            work = work[-1:]
        outs.append(work.float())
    return torch.cat(outs, dim=0)  # [17, 3, H, W]


def sobel_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = x[..., :, 1:] - x[..., :, :-1]
    gy = x[..., 1:, :] - x[..., :-1, :]
    return gx, gy


def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((a - b).square() + eps * eps).mean()


def ssim_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool2d(pred, 7, stride=1, padding=3)
    mu_g = F.avg_pool2d(gt, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(pred * pred, 7, stride=1, padding=3) - mu_p * mu_p
    sig_g = F.avg_pool2d(gt * gt, 7, stride=1, padding=3) - mu_g * mu_g
    sig_pg = F.avg_pool2d(pred * gt, 7, stride=1, padding=3) - mu_p * mu_g
    ssim = ((2 * mu_p * mu_g + c1) * (2 * sig_pg + c2)) / ((mu_p * mu_p + mu_g * mu_g + c1) * (sig_p + sig_g + c2) + 1e-6)
    return (1.0 - ssim).clamp(min=0.0).mean()


def fft_amp_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    fp = torch.fft.rfft2(pred.float(), norm="ortho").abs()
    fg = torch.fft.rfft2(gt.float(), norm="ortho").abs()
    return F.l1_loss(fp, fg)


def load_clip_sample(pt_path: Path, pairs_dir: Path, wh: tuple[int, int] = WH):
    item = torch.load(pt_path, map_location="cpu", weights_only=True)
    npz_path = pairs_dir / f"{pt_path.stem}.npz"
    with np.load(npz_path, allow_pickle=False) as d:
        rgb = resize_clip(d["rgb"], wh, is_mask=False)
        target = resize_clip(d["target"], wh, is_mask=False)
        alpha = resize_clip(d["alpha"], wh, is_mask=False)
        chase_alpha = resize_clip(d["chase_alpha"], wh, is_mask=False) if "chase_alpha" in d else None
    cov = clean_coverage_mask(alpha, chase_alpha, augment_holes=bool(item.get("augment", False)))
    rgb_masked = np.where(cov[..., None], rgb, 0)
    # Also prepare raw [-1, 1] tensors: [1, 3, 17, H, W]
    x_keep = torch.from_numpy(rgb_masked).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0)
    hole = torch.from_numpy(~cov)[None, None]
    x_keep.masked_fill_(hole, 0.0)
    x_target = torch.from_numpy(target).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0)
    z_keep = item["ctx"][:, :16].float()      # [5, 16, h, w]
    z_zero = item["ctx"][:, 16:32].float()    # [5, 16, h, w]
    z_target = item["x0"].float()             # [5, 16, h, w]
    return x_keep, x_target, z_keep, z_zero, z_target


@torch.no_grad()
def eval_encoder(tae: StreamLightTAE, val_files: list[Path], val_pairs: Path, device: torch.device) -> dict:
    tae.eval()
    cos_keep, mae_keep, cos_tgt, mae_tgt, cos_zero = [], [], [], [], []
    zero_in = torch.zeros((1, 3, 17, WH[1], WH[0]), device=device, dtype=torch.bfloat16)
    for p in val_files:
        x_k, x_t, z_k, z_z, z_t = load_clip_sample(p, val_pairs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pk = encode_clip_differentiable(tae, x_k.to(device))
            pt = encode_clip_differentiable(tae, x_t.to(device))
            pz = encode_clip_differentiable(tae, zero_in)
        zk, zt, zz = z_k.to(device), z_t.to(device), z_z.to(device)
        cos_keep.append(F.cosine_similarity(pk.flatten(), zk.flatten(), dim=0).item())
        mae_keep.append((pk - zk).abs().mean().item())
        cos_tgt.append(F.cosine_similarity(pt.flatten(), zt.flatten(), dim=0).item())
        mae_tgt.append((pt - zt).abs().mean().item())
        cos_zero.append(F.cosine_similarity(pz.flatten(), zz.flatten(), dim=0).item())
    return dict(
        val_cos_keep=round(float(np.mean(cos_keep)), 4),
        val_mae_keep=round(float(np.mean(mae_keep)), 4),
        val_cos_target=round(float(np.mean(cos_tgt)), 4),
        val_mae_target=round(float(np.mean(mae_tgt)), 4),
        val_cos_zero=round(float(np.mean(cos_zero)), 4),
    )


@torch.no_grad()
def eval_decoder(tae: StreamLightTAE, val_files: list[Path], val_pairs: Path, device: torch.device) -> dict:
    tae.eval()
    psnrs, maes, ssims, sharp_ratios = [], [], [], []
    for p in val_files:
        _, x_t, _, _, z_t = load_clip_sample(p, val_pairs)
        gt01 = x_t[0].permute(1, 0, 2, 3).add(1.0).mul(0.5).clamp(0.0, 1.0).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = decode_clip_differentiable(tae, z_t.to(device)).clamp(0.0, 1.0)
        mse = (pred - gt01).square().mean().item()
        psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-8)))
        maes.append((pred - gt01).abs().mean().item() * 255.0)
        ssims.append(1.0 - ssim_loss(pred, gt01).item())
        # Laplacian sharpness ratio vs GT
        pr_u8 = (pred.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        gt_u8 = (gt01.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        sp = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in pr_u8])
        sg = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in gt_u8])
        sharp_ratios.append(sp / max(sg, 1e-6))
    return dict(
        val_psnr_db=round(float(np.mean(psnrs)), 3),
        val_mae_255=round(float(np.mean(maes)), 3),
        val_ssim=round(float(np.mean(ssims)), 4),
        val_sharp_ratio=round(float(np.mean(sharp_ratios)), 4),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--init-tae", type=Path, default=Path("/work/models/lightvae/lighttaew2_1_v2.safetensors"))
    parser.add_argument("--train-latents", type=Path, required=True)
    parser.add_argument("--val-latents", type=Path, required=True)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--val-pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--enc-epochs", type=int, default=4)
    parser.add_argument("--dec-epochs", type=int, default=3)
    parser.add_argument("--enc-lr", type=float, default=3e-4)
    parser.add_argument("--dec-lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    # Load Wan2.1 VAE stats only (free VAE immediately)
    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=torch.bfloat16,
                                               local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    # Load StreamLightTAE in fp32 master weights for clean AdamW training (bf16 autocast during forward)
    tae = StreamLightTAE(args.init_tae, mean, std, device=device, dtype=torch.float32)

    train_files = sorted(args.train_latents.glob("*.pt"))
    val_files = sorted(args.val_latents.glob("*.pt"))
    print(f"Loaded {len(train_files)} train clips, {len(val_files)} val clips", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {}

    # ------------------------------------------------------------------ Stage 1: Distill Encoder
    enc_before = eval_encoder(tae, val_files, args.val_pairs, device)
    print("ENCODER BEFORE:", json.dumps(enc_before), flush=True)
    metrics["encoder_before"] = enc_before

    if args.enc_epochs > 0:
        for p in tae.decoder.parameters():
            p.requires_grad_(False)
        for p in tae.encoder.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(tae.encoder.parameters(), lr=args.enc_lr, weight_decay=1e-4)
        total_steps = args.enc_epochs * len(train_files)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
        zero_in = torch.zeros((1, 3, 17, WH[1], WH[0]), device=device)

        t0 = perf_counter()
        step = 0
        for ep in range(args.enc_epochs):
            tae.train()
            order = list(train_files)
            random.shuffle(order)
            losses = []
            for path in order:
                x_k, x_t, z_k, z_z, z_t = load_clip_sample(path, args.train_pairs)
                x_k, x_t = x_k.to(device), x_t.to(device)
                z_k, z_z, z_t = z_k.to(device), z_z.to(device), z_t.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pk = encode_clip_differentiable(tae, x_k)
                    pt = encode_clip_differentiable(tae, x_t)
                    # Supervise both masked VACE keep stream (weight 1.2) and clean target stream (weight 0.8)
                    l_k = F.l1_loss(pk, z_k) + 0.5 * F.mse_loss(pk, z_k) + 0.25 * (1.0 - F.cosine_similarity(pk, z_k, dim=1).mean())
                    gx_p, gy_p = sobel_grad(pk)
                    gx_g, gy_g = sobel_grad(z_k)
                    l_k = l_k + 0.25 * (F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g))
                    l_t = F.l1_loss(pt, z_t) + 0.5 * F.mse_loss(pt, z_t) + 0.25 * (1.0 - F.cosine_similarity(pt, z_t, dim=1).mean())
                    loss = 1.2 * l_k + 0.8 * l_t
                    if step % 8 == 0:
                        pz = encode_clip_differentiable(tae, zero_in)
                        loss = loss + 0.5 * (F.l1_loss(pz, z_z) + F.mse_loss(pz, z_z))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tae.encoder.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
                step += 1
            ev = eval_encoder(tae, val_files, args.val_pairs, device)
            print(f"[ENC ep {ep+1}/{args.enc_epochs}] loss={np.mean(losses):.4f} elapsed={perf_counter()-t0:.1f}s | {json.dumps(ev)}", flush=True)
            metrics[f"encoder_ep{ep+1}"] = ev

    # ------------------------------------------------------------------ Stage 2: Photorealistic Decoder Fine-tune
    dec_before = eval_decoder(tae, val_files, args.val_pairs, device)
    print("DECODER BEFORE:", json.dumps(dec_before), flush=True)
    metrics["decoder_before"] = dec_before

    if args.dec_epochs > 0:
        for p in tae.encoder.parameters():
            p.requires_grad_(False)
        for p in tae.decoder.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(tae.decoder.parameters(), lr=args.dec_lr, weight_decay=1e-4)
        total_steps = args.dec_epochs * len(train_files)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-6)

        t0 = perf_counter()
        for ep in range(args.dec_epochs):
            tae.train()
            order = list(train_files)
            random.shuffle(order)
            losses = []
            for idx_i, path in enumerate(order):
                _, x_t, _, _, z_t = load_clip_sample(path, args.train_pairs)
                gt01 = x_t[0].permute(1, 0, 2, 3).add(1.0).mul(0.5).clamp(0.0, 1.0).to(device)
                z_in = z_t.to(device)
                # Gentle latent noise augmentation on 50% of clips so decoder sharpens & denoises FP8/2-step latents
                if idx_i % 2 == 0:
                    z_in = z_in + 0.02 * torch.randn_like(z_in)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = decode_clip_differentiable(tae, z_in)
                    l_pix = charbonnier(pred, gt01)
                    gx_p, gy_p = sobel_grad(pred)
                    gx_g, gy_g = sobel_grad(gt01)
                    l_edge = charbonnier(gx_p, gx_g) + charbonnier(gy_p, gy_g)
                    # Multi-scale edge (2x downsampled) for crisp medium-scale vehicle & lane structure
                    p2 = F.avg_pool2d(pred, 2)
                    g2 = F.avg_pool2d(gt01, 2)
                    gx2_p, gy2_p = sobel_grad(p2)
                    gx2_g, gy2_g = sobel_grad(g2)
                    l_edge2 = charbonnier(gx2_p, gx2_g) + charbonnier(gy2_p, gy2_g)
                    l_ssim = ssim_loss(pred.clamp(0.0, 1.0), gt01)
                    l_fft = fft_amp_loss(pred.clamp(0.0, 1.0), gt01)
                    loss = l_pix + 0.18 * l_edge + 0.10 * l_edge2 + 0.15 * l_ssim + 0.04 * l_fft
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tae.decoder.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            ev = eval_decoder(tae, val_files, args.val_pairs, device)
            print(f"[DEC ep {ep+1}/{args.dec_epochs}] loss={np.mean(losses):.4f} elapsed={perf_counter()-t0:.1f}s | {json.dumps(ev)}", flush=True)
            metrics[f"decoder_ep{ep+1}"] = ev

    # Save drop-in safetensors (bf16, exact same keys as lighttaew2_1_v2.safetensors!)
    sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in tae.state_dict().items()}
    ckpt_path = args.out / "lighttaew2_1_v2_av2_rt.safetensors"
    save_file(sd, str(ckpt_path))
    (args.out / "codec_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"SAVED DROP-IN FAST CODEC: {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
