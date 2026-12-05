"""Streaming causal video codecs: StreamLightTAE v2 (+ ResidualSRHead), StreamWanVAE, HybridStreamVAE, ControlPackerRT."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from safetensors import safe_open

from mrv.wan_cond import vae_stats


def _conv(n_in: int, n_out: int, **kw) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kw)


class _Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3.0) * 3.0


class _MemBlock(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(n_in * 2, n_out), nn.ReLU(inplace=True),
            _conv(n_out, n_out), nn.ReLU(inplace=True),
            _conv(n_out, n_out),
        )
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(torch.cat([x, past], dim=1)) + self.skip(x))


class _TPool(nn.Module):
    def __init__(self, n_f: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f * stride, n_f, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.reshape(-1, self.stride * x.shape[1], *x.shape[2:]))


class _TGrow(nn.Module):
    def __init__(self, n_f: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).reshape(-1, x.shape[1], *x.shape[2:])


class ResidualSRHead(nn.Module):
    """Ultra-fast (~0.6 ms/f) 64-ch feature-space residual super-resolution head (e.g. 640x368 -> 832x480)."""

    def __init__(self, in_ch: int = 64, mid_ch: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, base_rgb: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        up_rgb = F.interpolate(base_rgb, size=out_hw, mode="bilinear", align_corners=False)
        up_feat = F.interpolate(feat, size=out_hw, mode="bilinear", align_corners=False)
        return up_rgb + self.net(up_feat)


class StreamLightTAE(nn.Module):
    """Streaming causal LightTAE v2 (TAEHV) compatible with Wan2.1 latent space (optional 832x480 SR head)."""

    def __init__(
        self,
        ckpt_path: Path,
        mean: torch.Tensor,
        std: torch.Tensor,
        device: torch.device,
        dtype=torch.bfloat16,
        out_wh: tuple[int, int] | None = None,
        enable_sr: bool = False,
    ):
        super().__init__()
        n_f = (256, 128, 64, 64)
        self.encoder = nn.Sequential(
            _conv(3, 64), nn.ReLU(inplace=True),
            _TPool(64, 2), _conv(64, 64, stride=2, bias=False), _MemBlock(64, 64), _MemBlock(64, 64), _MemBlock(64, 64),
            _TPool(64, 2), _conv(64, 64, stride=2, bias=False), _MemBlock(64, 64), _MemBlock(64, 64), _MemBlock(64, 64),
            _TPool(64, 1), _conv(64, 64, stride=2, bias=False), _MemBlock(64, 64), _MemBlock(64, 64), _MemBlock(64, 64),
            _conv(64, 16),
        )
        self.decoder = nn.Sequential(
            _Clamp(), _conv(16, n_f[0]), nn.ReLU(inplace=True),
            _MemBlock(n_f[0], n_f[0]), _MemBlock(n_f[0], n_f[0]), _MemBlock(n_f[0], n_f[0]),
            nn.Upsample(scale_factor=2), _TGrow(n_f[0], 1), _conv(n_f[0], n_f[1], bias=False),
            _MemBlock(n_f[1], n_f[1]), _MemBlock(n_f[1], n_f[1]), _MemBlock(n_f[1], n_f[1]),
            nn.Upsample(scale_factor=2), _TGrow(n_f[1], 2), _conv(n_f[1], n_f[2], bias=False),
            _MemBlock(n_f[2], n_f[2]), _MemBlock(n_f[2], n_f[2]), _MemBlock(n_f[2], n_f[2]),
            nn.Upsample(scale_factor=2), _TGrow(n_f[2], 2), _conv(n_f[2], n_f[3], bias=False),
            nn.ReLU(inplace=True), _conv(n_f[3], 3),
        )
        with safe_open(str(ckpt_path), framework="pt") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
        has_sr = any(k.startswith("sr_head.") for k in sd)
        self.sr_head = ResidualSRHead(n_f[3], 24) if (has_sr or enable_sr) else None
        missing, unexpected = self.load_state_dict(sd, strict=not (enable_sr and not has_sr))
        assert not unexpected and (not missing or all(k.startswith("sr_head.") for k in missing)), (missing, unexpected)
        self.to(device=device, dtype=dtype).eval()
        self.device = device
        self.dtype = dtype
        self.out_wh = tuple(out_wh) if out_wh is not None else None
        self.mean = mean.to(device=device, dtype=torch.float32)
        self.std = std.to(device=device, dtype=torch.float32)
        self.inv_std = 1.0 / self.std
        self.reset()

    def reset(self):
        self.dec_state = {}
        self.dec_chunks = 0
        self.enc_state = {}

    @torch.no_grad()
    def decode(self, z_norm: torch.Tensor) -> torch.Tensor:
        z_raw = (z_norm.float() * self.std + self.mean).to(self.dtype)
        work = z_raw[:, :, 0]
        cur_T = 1
        feat_pre_rgb = None
        last_idx = len(self.decoder) - 1
        for idx, b in enumerate(self.decoder):
            if idx == last_idx:
                feat_pre_rgb = work
            if isinstance(b, _MemBlock):
                prev = self.dec_state.get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    self.dec_state[idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    self.dec_state[idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TGrow):
                work = b(work)
                cur_T *= b.stride
            else:
                work = b(work)
        if self.dec_chunks == 0:
            work = work[-1:]
            if feat_pre_rgb is not None:
                feat_pre_rgb = feat_pre_rgb[-1:]
        self.dec_chunks += 1
        if self.sr_head is not None and self.out_wh is not None and (work.shape[-1], work.shape[-2]) != self.out_wh:
            work = self.sr_head(feat_pre_rgb, work, (self.out_wh[1], self.out_wh[0]))
        out = work.float().clamp(0.0, 1.0).mul_(2.0).sub_(1.0)
        return out.permute(1, 0, 2, 3)[None]

    @torch.no_grad()
    def encode(self, stream: str, x_m11: torch.Tensor, caches=None) -> torch.Tensor:
        caches = self.enc_state if caches is None else caches
        st = caches.setdefault(stream, {"mem": {}, "n": 0})
        x01 = x_m11[0].permute(1, 0, 2, 3).float().add(1.0).mul(0.5).clamp(0.0, 1.0).to(self.dtype)
        if st["n"] == 0 and x01.shape[0] == 1:
            x01 = x01.repeat(4, 1, 1, 1)
        work = x01
        cur_T = work.shape[0]
        for idx, b in enumerate(self.encoder):
            if isinstance(b, _MemBlock):
                prev = st["mem"].get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    st["mem"][idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    st["mem"][idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TPool):
                work = b(work)
                cur_T //= b.stride
            else:
                work = b(work)
        st["n"] += 1
        z = work[:, :, None].float()
        return ((z - self.mean) * self.inv_std).to(self.dtype)


class StreamWanVAE:
    """Official Wan2.1 causal streaming VAE wrapper (`diffusers.AutoencoderKLWan`)."""

    def __init__(self, vae: AutoencoderKLWan, device: torch.device):
        self.vae = vae
        self.device = device
        self.dtype = vae.post_quant_conv.weight.dtype
        self.mean, self.std = vae_stats(vae, device)
        self.inv_std = 1.0 / self.std
        self.reset()

    def reset(self):
        self.enc = {}
        self.dec = [None] * self.vae._cached_conv_counts["decoder"]
        self.dec_n = 0

    @torch.no_grad()
    def encode(self, stream: str, x: torch.Tensor, caches=None) -> torch.Tensor:
        caches = self.enc if caches is None else caches
        cache, n = caches.get(stream, ([None] * self.vae._cached_conv_counts["encoder"], 0))
        if x.shape[2] != (1 if n == 0 else 4):
            raise ValueError(f"stream {stream}: chunk {n} needs {1 if n == 0 else 4} frames, got {x.shape[2]}")
        out = self.vae.encoder(x.to(self.dtype), feat_cache=cache, feat_idx=[0])
        caches[stream] = (cache, n + 1)
        mu = self.vae.quant_conv(out)[:, :16]
        return ((mu.float() - self.mean) * self.inv_std).to(self.dtype)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.vae.post_quant_conv((z.float() * self.std + self.mean).to(self.dtype))
        out = self.vae.decoder(x, feat_cache=self.dec, feat_idx=[0], first_chunk=self.dec_n == 0)
        self.dec_n += 1
        return out.clamp(-1.0, 1.0).float()


class HybridStreamVAE:
    """Official Wan2.1 VAE encoder (exact conditioning) + StreamLightTAE decoder."""

    def __init__(self, official: StreamWanVAE, tae: StreamLightTAE):
        self.official = official
        self.tae = tae
        self.device = official.device
        self.dtype = official.dtype
        self.mean, self.std, self.inv_std = official.mean, official.std, official.inv_std
        self.out_wh = tae.out_wh
        self.sr_head = tae.sr_head

    def reset(self):
        self.official.reset()
        self.tae.reset()

    def encode(self, stream: str, x: torch.Tensor, caches=None) -> torch.Tensor:
        return self.official.encode(stream, x, caches=caches)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.tae.decode(z)


def fold_mask(hole: torch.Tensor) -> torch.Tensor:
    h, w = hole.shape[0] // 8, hole.shape[1] // 8
    return hole.view(h, 8, w, 8).permute(1, 3, 0, 2).reshape(64, 1, h, w)


class ControlPackerRT:
    """GPU-native VACE per-chunk context packer with precomputed zero edit stream."""

    def __init__(self, stream_vae, wh: tuple[int, int]):
        self.vs = stream_vae
        self.wh = tuple(wh)
        self.zero: list[torch.Tensor] = []
        self.zero_caches = {}
        self.zero_fixed_point: int | None = None

    def zero_latent(self, k: int) -> torch.Tensor:
        if self.zero_fixed_point is not None and k >= self.zero_fixed_point:
            return self.zero[self.zero_fixed_point]
        w, h = self.wh
        while len(self.zero) <= k:
            frames = 1 if len(self.zero) == 0 else 4
            z = self.vs.encode(
                "zero",
                torch.zeros((1, 3, frames, h, w), device=self.vs.device, dtype=self.vs.dtype),
                self.zero_caches,
            )
            self.zero.append(z)
            if len(self.zero) >= 3 and torch.allclose(self.zero[-1], self.zero[-2], atol=1e-5, rtol=0):
                self.zero_fixed_point = len(self.zero) - 2
        return self.zero[min(k, len(self.zero) - 1)]

    def precompute_zero(self, chunks: int = 16):
        self.zero_latent(chunks - 1)

    @torch.no_grad()
    def pack_gpu(self, k: int, rgb_u8: torch.Tensor, coverage: torch.Tensor) -> torch.Tensor:
        video = rgb_u8.permute(3, 0, 1, 2)[None].float().mul_(1.0 / 127.5).sub_(1.0)
        hole = (~coverage)[None, None]
        video.masked_fill_(hole, 0.0)
        keep = self.vs.encode("keep", video.to(self.vs.dtype))
        edit = self.zero_latent(k)
        mask = fold_mask(hole[0, 0, -1].float()).to(keep)[None]
        return torch.cat((keep, edit, mask), dim=1)

    @torch.no_grad()
    def pack_numpy(self, k: int, rgb: np.ndarray, coverage: np.ndarray) -> torch.Tensor:
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.vs.device)
        cov_t = torch.from_numpy(np.ascontiguousarray(coverage)).to(self.vs.device)
        return self.pack_gpu(k, rgb_t, cov_t)


def build_vae(
    vace_dir: Path,
    vae_mode: str = "hybrid",
    tae_path: Path | None = None,
    device: torch.device = torch.device("cuda"),
    dtype=torch.bfloat16,
    out_wh: tuple[int, int] | None = None,
):
    vae_off = AutoencoderKLWan.from_pretrained(
        vace_dir, subfolder="vae", torch_dtype=dtype, local_files_only=True
    ).to(device).eval()
    vs_off = StreamWanVAE(vae_off, device)
    if vae_mode == "official":
        return vs_off
    if tae_path is None:
        distilled = vace_dir.parent / "lightvae/lighttaew2_1_v2_av2_rt.safetensors"
        tae_path = distilled if distilled.exists() else (vace_dir.parent / "lightvae/lighttaew2_1_v2.safetensors")
    tae = StreamLightTAE(tae_path, vs_off.mean, vs_off.std, device=device, dtype=dtype, out_wh=out_wh)
    if vae_mode == "tae":
        del vae_off, vs_off
        torch.cuda.empty_cache()
        return tae
    if vae_mode == "hybrid":
        return HybridStreamVAE(vs_off, tae)
    raise ValueError(f"Unknown vae_mode: {vae_mode}")
