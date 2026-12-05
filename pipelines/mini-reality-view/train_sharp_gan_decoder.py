"""Perceptual (Driving-Domain ResNet-18) + Multi-Scale PatchGAN adversarial fine-tuning of StreamLightTAE v2 decoder
for true-to-life AV2 photorealism & crisp texture recovery with ZERO extra inference latency.

Keeps the distilled 0.9865-cos LightTAE v2 encoder frozen and saves a drop-in safetensors checkpoint.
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
from torch.nn.utils import spectral_norm
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from diffusers import AutoencoderKLWan
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from causal_vace_rt import StreamLightTAE
from mrv.wan_cond import vae_stats
from train_fast_codec import decode_clip_differentiable, sobel_grad, ssim_loss
from train_causal_av2 import resize_clip

WH = (640, 368)


class DrivingResNetPerceptual(nn.Module):
    """Frozen driving-domain multi-scale perceptual feature extractor loaded from DrivingForward depth_net.pth."""

    def __init__(self, depth_net_pth: Path, device: torch.device):
        super().__init__()
        net = resnet18(weights=None)
        sd = torch.load(depth_net_pth, map_location="cpu", weights_only=True)
        enc_sd = {k[len("encoder.encoder."):]: v for k, v in sd.items() if k.startswith("encoder.encoder.")}
        missing, unexpected = net.load_state_dict(enc_sd, strict=False)
        assert len(enc_sd) >= 100 and not unexpected, f"Unexpected keys: {unexpected}"
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.l1 = net.layer1
        self.l2 = net.layer2
        self.l3 = net.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _feats(self, x01: torch.Tensor):
        x = (x01 - self.mean) / self.std
        f0 = self.stem(x)
        f1 = self.l1(self.pool(f0))
        f2 = self.l2(f1)
        f3 = self.l3(f2)
        return (f0, f1, f2, f3)

    def forward(self, pred01: torch.Tensor, gt01: torch.Tensor) -> torch.Tensor:
        fp = self._feats(pred01)
        with torch.no_grad():
            fg = self._feats(gt01)
        weights = (0.20, 0.30, 0.30, 0.20)
        loss = 0.0
        for w, a, b in zip(weights, fp, fg):
            # Channel-normalized L1 feature loss (LPIPS-style scale invariance)
            an = a / (a.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
            bn = b / (b.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
            loss = loss + w * F.l1_loss(an, bn)
        return loss


class PatchDiscriminator(nn.Module):
    """Lightweight Spectral-Norm PatchGAN discriminator returning logits + intermediate feature maps."""

    def __init__(self, base_ch: int = 48):
        super().__init__()
        def block(c_in, c_out, stride=2):
            return nn.Sequential(
                spectral_norm(nn.Conv2d(c_in, c_out, 4, stride=stride, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
        self.b1 = block(3, base_ch, 2)
        self.b2 = block(base_ch, base_ch * 2, 2)
        self.b3 = block(base_ch * 2, base_ch * 4, 2)
        self.b4 = block(base_ch * 4, base_ch * 4, 1)
        self.head = spectral_norm(nn.Conv2d(base_ch * 4, 1, 4, stride=1, padding=1))

    def forward(self, x: torch.Tensor):
        f1 = self.b1(x)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        f4 = self.b4(f3)
        return self.head(f4), (f1, f2, f3, f4)


class MultiScalePatchD(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_full = PatchDiscriminator(48)
        self.d_half = PatchDiscriminator(48)

    def forward(self, x: torch.Tensor):
        l1, f1 = self.d_full(x)
        x_half = F.avg_pool2d(x, 2)
        l2, f2 = self.d_half(x_half)
        return (l1, l2), (f1, f2)


class AV2DecodeDataset(Dataset):
    def __init__(self, lat_files: list[Path], pairs_dir: Path, wh: tuple[int, int] = WH):
        self.files = lat_files
        self.pairs_dir = pairs_dir
        self.wh = wh

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        item = torch.load(p, map_location="cpu", weights_only=True)
        z = item["x0"].float()  # [5, 16, 46, 80]
        with np.load(self.pairs_dir / f"{p.stem}.npz", allow_pickle=False) as d:
            tgt = resize_clip(d["target"], self.wh, is_mask=False)
        gt01 = torch.from_numpy(tgt).permute(0, 3, 1, 2).float().div_(255.0)  # [17, 3, H, W]
        return z, gt01


@torch.no_grad()
def evaluate(tae: StreamLightTAE, percep: DrivingResNetPerceptual, val_loader: DataLoader, device: torch.device):
    tae.eval()
    psnrs, ssims, perceps, sharps = [], [], [], []
    sample_preds, sample_gts = [], []
    for i, (z, gt01) in enumerate(val_loader):
        z, gt01 = z[0].to(device), gt01[0].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = decode_clip_differentiable(tae, z).clamp(0.0, 1.0)
            pl = percep(pred, gt01).item()
        mse = (pred - gt01).square().mean().item()
        psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-8)))
        ssims.append(1.0 - ssim_loss(pred, gt01).item())
        perceps.append(pl)
        pr_u8 = (pred.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        gt_u8 = (gt01.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        sp = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in pr_u8])
        sg = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in gt_u8])
        sharps.append(sp / max(sg, 1e-6))
        if i < 4:
            sample_preds.append(pr_u8[8])
            sample_gts.append(gt_u8[8])
    return dict(
        val_psnr_db=round(float(np.mean(psnrs)), 3),
        val_ssim=round(float(np.mean(ssims)), 4),
        val_percep=round(float(np.mean(perceps)), 4),
        val_sharp_ratio=round(float(np.mean(sharps)), 4),
    ), sample_preds, sample_gts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--init-tae", type=Path, default=Path("/work/models/lightvae/lighttaew2_1_v2_av2_rt.safetensors"))
    parser.add_argument("--depth-net", type=Path, default=Path("/work/models/df/depth_net.pth"))
    parser.add_argument("--train-latents", type=Path, required=True)
    parser.add_argument("--val-latents", type=Path, required=True)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--val-pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr-g", type=float, default=1.2e-4)
    parser.add_argument("--lr-d", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=torch.bfloat16,
                                               local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    tae = StreamLightTAE(args.init_tae, mean, std, device=device, dtype=torch.float32)
    for p in tae.encoder.parameters():
        p.requires_grad_(False)
    for p in tae.decoder.parameters():
        p.requires_grad_(True)

    percep = DrivingResNetPerceptual(args.depth_net, device)
    disc = MultiScalePatchD().to(device)

    train_ds = AV2DecodeDataset(sorted(args.train_latents.glob("*.pt")), args.train_pairs)
    val_ds = AV2DecodeDataset(sorted(args.val_latents.glob("*.pt")), args.val_pairs)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ev0, before_preds, gts = evaluate(tae, percep, val_loader, device)
    print(f"[BEFORE] {json.dumps(ev0)}", flush=True)

    opt_g = torch.optim.AdamW(tae.decoder.parameters(), lr=args.lr_g, betas=(0.5, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)
    total_steps = args.epochs * len(train_ds)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=total_steps, eta_min=2e-5)

    gan_warmup = len(train_ds) // 2
    history = [dict(epoch=0, **ev0)]
    best_percep = ev0["val_percep"]
    t0 = perf_counter()
    gstep = 0

    for ep in range(1, args.epochs + 1):
        tae.decoder.train()
        disc.train()
        lg_sum = ld_sum = 0.0
        for z, gt01 in train_loader:
            z = z[0].to(device, non_blocking=True)
            gt01 = gt01[0].to(device, non_blocking=True)  # [17, 3, H, W]
            # 40% latent jitter so decoder learns to sharpen minor 2-step DiT latent imperfections
            z_in = z + 0.025 * torch.randn_like(z) if (gstep % 5 < 2) else z

            # Subsample 8 frames per clip for D & perceptual (full 17 frames through causal decoder!) -> 2x faster!
            sub_idx = torch.linspace(0, 16, 8, device=device).long()

            # 1. Update Discriminator (Hinge GAN loss on real vs fake patches)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    pred_det = decode_clip_differentiable(tae, z_in).clamp(0.0, 1.0)
                gt_m11 = gt01[sub_idx] * 2.0 - 1.0
                pr_m11 = pred_det[sub_idx] * 2.0 - 1.0
                (r1, r2), _ = disc(gt_m11)
                (f1, f2), _ = disc(pr_m11)
                loss_d = 0.5 * (
                    F.relu(1.0 - r1).mean() + F.relu(1.0 + f1).mean() +
                    F.relu(1.0 - r2).mean() + F.relu(1.0 + f2).mean()
                )
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            sched_d.step()
            ld_sum += loss_d.item()

            # 2. Update Generator (LightTAE v2 decoder)
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = decode_clip_differentiable(tae, z_in)
                pred_c = pred.clamp(0.0, 1.0)
                l_pix = F.l1_loss(pred, gt01)
                l_per = percep(pred_c[sub_idx], gt01[sub_idx])
                gx_p, gy_p = sobel_grad(pred)
                gx_g, gy_g = sobel_grad(gt01)
                l_edge = F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g)
                l_ssim = ssim_loss(pred_c[sub_idx], gt01[sub_idx])
                loss_g = 1.0 * l_pix + 0.65 * l_per + 0.15 * l_edge + 0.12 * l_ssim

                if gstep >= gan_warmup:
                    ramp = min(1.0, (gstep - gan_warmup) / 200.0)
                    (f1, f2), (ff1, ff2) = disc(pred_c[sub_idx] * 2.0 - 1.0)
                    with torch.no_grad():
                        _, (rf1, rf2) = disc(gt_m11)
                    l_adv = -0.5 * (f1.mean() + f2.mean())
                    l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff1, rf1)) / len(ff1) + \
                           sum(F.l1_loss(a, b) for a, b in zip(ff2, rf2)) / len(ff2)
                    loss_g = loss_g + ramp * (0.025 * l_adv + 0.18 * l_fm)

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(tae.decoder.parameters(), 1.0)
            opt_g.step()
            sched_g.step()
            for p in disc.parameters():
                p.requires_grad_(True)
            lg_sum += loss_g.item()
            gstep += 1

        ev, after_preds, _ = evaluate(tae, percep, val_loader, device)
        print(f"[EP {ep}/{args.epochs}] lg={lg_sum/len(train_ds):.4f} ld={ld_sum/len(train_ds):.4f} "
              f"elapsed={perf_counter()-t0:.1f}s | {json.dumps(ev)}", flush=True)
        history.append(dict(epoch=ep, **ev))

        if ev["val_percep"] < best_percep:
            best_percep = ev["val_percep"]
            sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in tae.state_dict().items()}
            save_file(sd, str(args.out / "lighttaew2_1_v2_av2_gan.safetensors"))

    # Save visual before/after comparison on 4 held-out AV2 validation frames
    W, H = WH
    canvas = Image.new("RGB", (W * 3, (H + 24) * len(gts)), "#14171c")
    draw = ImageDraw.Draw(canvas)
    for r, (gt, bef, aft) in enumerate(zip(gts, before_preds, after_preds)):
        y = r * (H + 24)
        for c, (lbl, im) in enumerate((("AV2 Real GT", gt), ("Before Decoder", bef), ("After PatchGAN+Perceptual Decoder", aft))):
            draw.text((c * W + 8, y + 5), lbl, fill="white")
            canvas.paste(Image.fromarray(im), (c * W, y + 24))
    canvas.save(args.out / "val_dec_compare.jpg", quality=94)
    (args.out / "gan_dec_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DONE! Best val_percep={best_percep:.4f}, saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
