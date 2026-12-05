"""Shared perceptual, edge, high-frequency, and Multi-Scale PatchGAN losses for RealityLens."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import resnet18


def sobel_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def ssim_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool2d(pred, 7, stride=1, padding=3)
    mu_g = F.avg_pool2d(gt, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(pred * pred, 7, stride=1, padding=3) - mu_p * mu_p
    sig_g = F.avg_pool2d(gt * gt, 7, stride=1, padding=3) - mu_g * mu_g
    sig_pg = F.avg_pool2d(pred * gt, 7, stride=1, padding=3) - mu_p * mu_g
    num = (2 * mu_p * mu_g + c1) * (2 * sig_pg + c2)
    den = (mu_p * mu_p + mu_g * mu_g + c1) * (sig_p + sig_g + c2)
    return (1.0 - (num / den.clamp(min=1e-6)).clamp(-1.0, 1.0)).mean() * 0.5


def laplacian_highfreq_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Explicit 3x3 high-frequency Laplacian matching against native 832x480 teacher details."""
    k = torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        device=pred.device,
        dtype=pred.dtype,
    ).view(1, 1, 3, 3).expand(3, 1, 3, 3)
    lp = F.conv2d(F.pad(pred, (1, 1, 1, 1), mode="reflect"), k, groups=3)
    lg = F.conv2d(F.pad(gt, (1, 1, 1, 1), mode="reflect"), k, groups=3)
    return F.l1_loss(lp, lg)


def local_sharpness_matching_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Match local 16x16 high-frequency Laplacian energy (std) without ringing or luminance shift."""
    k = torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        device=pred.device,
        dtype=pred.dtype,
    ).view(1, 1, 3, 3)
    lp = F.conv2d(F.pad(pred.mean(dim=1, keepdim=True), (1, 1, 1, 1), mode="reflect"), k)
    lg = F.conv2d(F.pad(gt.mean(dim=1, keepdim=True), (1, 1, 1, 1), mode="reflect"), k)
    ep = F.avg_pool2d(lp.square(), kernel_size=16, stride=8).clamp(min=1e-6).sqrt()
    eg = F.avg_pool2d(lg.square(), kernel_size=16, stride=8).clamp(min=1e-6).sqrt()
    return F.l1_loss(ep, eg)


class DrivingResNetPerceptual(nn.Module):
    """Frozen driving-domain multi-scale perceptual feature extractor loaded from DrivingForward depth_net.pth."""

    def __init__(self, depth_net_pth: Path, device: torch.device):
        super().__init__()
        net = resnet18(weights=None)
        sd = torch.load(depth_net_pth, map_location="cpu", weights_only=True)
        enc_sd = {k[len("encoder.encoder."):]: v for k, v in sd.items() if k.startswith("encoder.encoder.")}
        _, unexpected = net.load_state_dict(enc_sd, strict=False)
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
            an = a / (a.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
            bn = b / (b.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
            loss = loss + w * F.l1_loss(an, bn)
        return loss


class PatchDiscriminator(nn.Module):
    """Lightweight Spectral-Norm PatchGAN discriminator returning logits + intermediate feature maps."""

    def __init__(self, base_ch: int = 48):
        super().__init__()

        def block(c_in: int, c_out: int, stride: int = 2):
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
    """Dual-scale Spectral-Norm PatchGAN discriminator (full + 1/2 resolution)."""

    def __init__(self, base_ch: int = 48):
        super().__init__()
        self.d_full = PatchDiscriminator(base_ch)
        self.d_half = PatchDiscriminator(base_ch)

    def forward(self, x: torch.Tensor):
        l1, f1 = self.d_full(x)
        l2, f2 = self.d_half(F.avg_pool2d(x, 2))
        return (l1, l2), (f1, f2)
