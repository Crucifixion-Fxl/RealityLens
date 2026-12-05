"""Fast DrivingForward-SF splat front end (live track): the per-tick path of ffgs_chase.py --clean --full-alpha, made
fast without changing what it computes.

What changes vs SingleFrame (ffgs_chase.py). --self-test checks each one against the original on real ticks:
  1. Image input. Pillow decodes the JPEGs on a thread pool (the same decoder, which releases the GIL), and Pillow's
     LANCZOS resize runs on the GPU in Pillow's own fixed-point arithmetic (bit-exact, GpuLanczos). Tick t+1 can
     decode while tick t runs (FrameLoader.submit). 'memory' input: decoded frames already in host memory (live car).
     'nvjpeg' (torchvision GPU decode) is measured as an option; it is not bit-exact.
  2. One GPU path. The six cameras go through the Gaussian heads as one batch. The voxel-fusion geometry (voxel
     projections, self-occlusion masks, sampling grids) depends only on the fixed rig, so it is computed once per rig
     for each new set of extrinsics. For one view, all culls form one mask and one gather. For multiple views,
     gather the common fields once and apply each view's own culls outside the CUDA graph. There is one coverage
     render per view (the reference export rendered it twice).
  3. SH. The rasterizer runs at SH degree 3 and reads only the first 16 of the 25 coefficients per colour
     (computeColorFromSH: shs + idx * M, M = shs.size(1)). The head's last 1x1 conv is cut to those 48 outputs, and
     the per-camera SH rotation (Wigner D from e3nn, as upstream) and sh_mask are folded into its weights, so the
     per-pixel rotate_sh pass disappears.
  4. Optional fp16 autocast for the depth net and the Gaussian heads. Geometry, depth, culls and the head
     post-processing stay fp32.
  5. Optional cudnn.benchmark, channels_last, and CUDA-graph capture of the whole network part (sync-free by
     construction).

Run with ext/DrivingForward/.venv/bin/python (torch 1.12 / CUDA 11.3; python 3.8):
  python ffgs_fast.py --self-test-cpu                        Lanczos vs Pillow (CPU only, login node)
  python ffgs_fast.py --self-test --scene scene-0468         GPU equivalence vs SingleFrame on real ticks
  python ffgs_fast.py --out runs/realook/ffgs-fast --chase-wh 832x480    fast export (= ffgs_chase --clean --full-alpha)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))  # the ffgs_chase.py deployed next to this file wins
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

PRECISION_BITS = 32 - 8 - 2  # Pillow Resample.c, 8 bits per channel
SH_COEFFS = 16  # SH degree 3: the rasterizer reads (3 + 1) ** 2 coefficients per colour


# ----------------------------------------------------------------------------------------------- image input
def _sinc(x):
    if x == 0.0:
        return 1.0
    x = x * math.pi
    return math.sin(x) / x


def _lanczos(x):
    if -3.0 <= x < 3.0:
        return _sinc(x) * _sinc(x / 3)
    return 0.0


def pil_lanczos_coeffs(in_size, out_size):
    """Pillow 9.5 precompute_coeffs + normalize_coeffs_8bpc for LANCZOS over the box (0, in_size), as written in C:
    first input index per output pixel and fixed-point weights [out, ksize] (taps past xmax are 0)."""
    scale = filterscale = float(in_size) / out_size
    if filterscale < 1.0:
        filterscale = 1.0
    support = 3.0 * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    first = np.zeros(out_size, np.int64)
    weights = np.zeros((out_size, ksize), np.int64)
    ss = 1.0 / filterscale
    for xx in range(out_size):
        center = 0.0 + (xx + 0.5) * scale
        xmin = int(center - support + 0.5)  # C cast truncates toward zero, as int() does
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        k = [_lanczos((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = 0.0
        for w in k:
            ww += w
        if ww != 0.0:
            k = [w / ww for w in k]
        for x, w in enumerate(k):
            weights[xx, x] = int(-0.5 + w * (1 << PRECISION_BITS)) if w < 0 else int(0.5 + w * (1 << PRECISION_BITS))
        first[xx] = xmin
    return first, weights


class GpuLanczos:
    """Image.resize(out_wh, Image.LANCZOS) of 8-bit images, on the GPU, bit for bit (Pillow 9.5 two-pass fixed point:
    horizontal pass rounded to uint8, then vertical). Input uint8 [..., H, W] (channels first, any strides), output
    uint8 [..., h, w].

    Each pass is a banded matrix product done as fp32 batched GEMMs over chunks of CHUNK outputs (each chunk reads
    one window of the input). It stays exact: every fixed-point weight is split as w = hi * 2^11 + lo with |lo| <= 2^10,
    so every product (8-bit pixel x <= 12-bit weight part) and every partial sum is an integer below 2^24, which fp32
    holds exactly (and TF32 too: both weight parts fit in 11 significant bits). The integer sum hi * 2^11 + lo is then
    Pillow's accumulator, rounded and clipped as in clip8."""

    CHUNK = 32
    SPLIT = 11

    def __init__(self, in_wh, out_wh, device="cuda"):
        self.in_wh, self.out_wh = tuple(in_wh), tuple(out_wh)
        self.horizontal = self._table(in_wh[0], out_wh[0], device)
        self.vertical = self._table(in_wh[1], out_wh[1], device)

    @classmethod
    def _table(cls, n_in, n_out, device):
        if n_in == n_out:
            return None  # Pillow skips that pass (need_horizontal / need_vertical)
        first, weights = pil_lanczos_coeffs(n_in, n_out)
        b = cls.CHUNK
        n_chunks = -(-n_out // b)
        starts = [int(first[c * b]) for c in range(n_chunks)]
        span = max(int(first[x]) + weights.shape[1] - starts[x // b] for x in range(n_out))
        hi = np.zeros((n_chunks, span, b))
        lo = np.zeros((n_chunks, span, b))
        for x in range(n_out):
            c = x // b
            for t in range(weights.shape[1]):
                w = int(weights[x, t])
                if w:
                    h = int(round(w / 2 ** cls.SPLIT))
                    hi[c, int(first[x]) - starts[c] + t, x % b] = h
                    lo[c, int(first[x]) - starts[c] + t, x % b] = w - h * 2 ** cls.SPLIT
        assert np.abs(lo).max() <= 2 ** (cls.SPLIT - 1) and np.abs(hi).sum(1).max() * 255 < 2 ** 24
        assert (np.abs(lo).sum(1).max() + 1) * 255 < 2 ** 24
        index = np.minimum(np.asarray(starts)[:, None] + np.arange(span)[None], n_in - 1)  # past the end: weight 0
        as_t = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
        return as_t(index, torch.long), as_t(hi), as_t(lo), n_out

    @staticmethod
    def _pass(x, table):
        """x: float [..., L] (exact 0..255 integers), contiguous last axis = the resampled axis -> uint8 values."""
        index, hi, lo, n_out = table
        lead = x.shape[:-1]
        windows = x.reshape(-1, x.shape[-1])[:, index].transpose(0, 1)  # [chunks, N, span]
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # exact either way (see class doc); keep the plain fp32 path
        try:
            acc = torch.bmm(windows, hi).long() * (1 << GpuLanczos.SPLIT) + torch.bmm(windows, lo).long()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        acc += 1 << (PRECISION_BITS - 1)
        out = acc.clamp_(0, (1 << (PRECISION_BITS + 8)) - 1) >> PRECISION_BITS  # clip8
        out = out.transpose(0, 1).reshape(*lead, -1)[..., :n_out]
        return out.float()

    def __call__(self, x):
        x = x.float()
        if self.horizontal is not None:
            x = self._pass(x.contiguous(), self.horizontal)
        if self.vertical is not None:
            x = self._pass(x.transpose(-1, -2).contiguous(), self.vertical).transpose(-1, -2)
        return x.to(torch.uint8).contiguous()


class PendingFrames:
    def __init__(self, futures, buffer, upload=None):
        self.futures, self.buffer, self.upload = futures, buffer, upload

    def result(self):
        """(frames, sizes): pinned host uint8 [6, H, W, 3], or with upload the GPU copy as a [6, 3, H, W] view (the
        current stream waits for the copy)."""
        sizes = [future.result() for future in self.futures]
        if self.upload is None:
            return self.buffer, sizes
        frames, event = self.upload.result()
        stream = torch.cuda.current_stream()
        stream.wait_event(event)
        frames.record_stream(stream)
        return frames.permute(0, 3, 1, 2), sizes


class FrameLoader:
    """Six JPEGs -> one pinned uint8 [6, H, W, 3] host tensor, decoded by Pillow on a thread pool. submit() returns
    at once, so tick t+1 decodes while tick t runs on the GPU. A ring of pinned buffers: a buffer is reused only
    `ring` submissions later, by which time its tick has synchronised (every tick ends in a host sync)."""

    def __init__(self, dataroot, workers=6, ring=3, decoder="pil"):
        self.dataroot = Path(dataroot)
        self.decoder = decoder  # "pil" (the reference decoder) or "cv2" (libjpeg-turbo, releases the GIL; checked)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.ring = ring
        self.buffers = {}
        self.slot = 0
        self.copier = None  # one thread + one CUDA stream: host-to-device copies overlap the previous tick

    def _buffer(self, wh):
        if wh not in self.buffers:
            self.buffers[wh] = [torch.empty(6, wh[1], wh[0], 3, dtype=torch.uint8).pin_memory()
                                for _ in range(self.ring)]
        buffer = self.buffers[wh][self.slot % self.ring]
        self.slot += 1
        return buffer

    def _decode(self, path, out):
        if self.decoder == "cv2":
            import cv2

            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != out.shape:
                raise ValueError(f"{path}: cv2 decode gave {None if bgr is None else bgr.shape}, expected {out.shape}")
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=out)
            return (out.shape[1], out.shape[0])
        with Image.open(path) as image:
            if image.size != (out.shape[1], out.shape[0]):
                raise ValueError(f"{path}: {image.size}, expected {(out.shape[1], out.shape[0])}")
            out[...] = np.asarray(image.convert("RGB"))
            return image.size

    def submit(self, files, upload=False):
        """files: the six camera files in the model's camera order. upload: also copy to the GPU on a side stream as
        soon as the six are decoded."""
        paths = [self.dataroot / name for name in files]
        with Image.open(paths[0]) as image:  # header only
            wh = image.size
        buffer = self._buffer(wh)
        view = buffer.numpy()
        futures = [self.pool.submit(self._decode, path, view[i]) for i, path in enumerate(paths)]
        copy = None
        if upload:
            if self.copier is None:
                self.copier = (ThreadPoolExecutor(max_workers=1), torch.cuda.Stream())
            pool, stream = self.copier

            def to_gpu():
                for future in futures:
                    future.result()
                with torch.cuda.stream(stream):
                    frames = buffer.to("cuda", non_blocking=True)
                    event = torch.cuda.Event()
                    event.record(stream)
                return frames, event

            copy = pool.submit(to_gpu)
        return PendingFrames(futures, buffer, copy)

    def close(self):
        self.pool.shutdown(wait=True)
        if self.copier is not None:
            self.copier[0].shutdown(wait=True)


def nvjpeg_decode(dataroot, files):
    """torchvision GPU JPEG decode (nvjpeg), one image per call on torchvision 0.13: uint8 [6, 3, H, W] on the GPU."""
    from torchvision.io import decode_jpeg, read_file

    return torch.stack([decode_jpeg(read_file(str(Path(dataroot) / name)), device="cuda") for name in files])


def load_masks(repo, order, wh):
    """SingleFrame.__init__'s mask recipe at another network size."""
    masks = []
    for name in order:
        with Image.open(Path(repo) / "dataset/nuscenes_mask" / f"{name}_mask.png") as image:
            masks.append(np.array(image.convert("L").resize(tuple(wh), Image.LANCZOS)))
    return torch.from_numpy(np.stack(masks))[None, :, None].cuda().float() / 255


# ----------------------------------------------------------------------------------------------- network
class Heads(torch.nn.Module):
    """GaussianNetwork.forward for all cameras at once, with the four heads' 3x3 convs fused into one, the three small
    1x1 convs fused into one, and the SH 1x1 conv per camera (rotation + sh_mask folded in, degree <= 3 only)."""

    def __init__(self, gs):
        super().__init__()
        self.gs = gs
        heads = (gs.rot_head, gs.scale_head, gs.opacity_head, gs.sh_head)
        dim = gs.head_dim
        self.register_buffer("w3", torch.cat([h[0].weight for h in heads]).detach().clone())
        self.register_buffer("b3", torch.cat([h[0].bias for h in heads]).detach().clone())
        w1 = torch.zeros(8, 4 * dim, 1, 1, device=self.w3.device)
        b1 = torch.zeros(8, device=self.w3.device)
        for (lo, hi), head, block in (((0, 4), gs.rot_head, 0), ((4, 7), gs.scale_head, 1), ((7, 8), gs.opacity_head, 2)):
            w1[lo:hi, block * dim:(block + 1) * dim] = head[2].weight.detach()
            b1[lo:hi] = head[2].bias.detach()
        self.register_buffer("w1", w1)
        self.register_buffer("b1", b1)
        self.register_buffer("sh_w", torch.zeros(6, 3 * SH_COEFFS, dim, device=self.w3.device))
        self.register_buffer("sh_b", torch.zeros(6, 3 * SH_COEFFS, 1, device=self.w3.device))
        self.mark = None  # stage clock hook (fast_bench.py); None when traced or graphed

    @torch.no_grad()
    def fold_sh(self, c2e_rotations):
        """Per camera: sh_rot[rgb, i] = sum_j D[i, j] * mask[j] * (W[rgb * 25 + j] f + b[rgb * 25 + j]), i, j < 16, the
        same Wigner D that upstream rotate_sh computes (e3nn, fp32, on the c2e rotation)."""
        from e3nn.o3 import matrix_to_angles, wigner_D

        gs = self.gs
        d_sh = gs.d_sh
        conv = gs.sh_head[2]
        weight = conv.weight.detach().double().reshape(3, d_sh, -1)[:, :SH_COEFFS]  # [rgb, j, dim]
        bias = conv.bias.detach().double().reshape(3, d_sh)[:, :SH_COEFFS]
        mask = gs.sh_mask.double()[:SH_COEFFS]
        for cam, rotation in enumerate(c2e_rotations):
            alpha, beta, gamma = matrix_to_angles(rotation.float())
            d = torch.zeros(SH_COEFFS, SH_COEFFS, dtype=torch.float64, device=weight.device)
            for degree in range(int(math.isqrt(SH_COEFFS))):
                lo, hi = degree ** 2, (degree + 1) ** 2
                d[lo:hi, lo:hi] = wigner_D(degree, alpha, beta, gamma).float().double()
            dm = d * mask[None, :]
            self.sh_w[cam] = torch.einsum("ij,rjc->ric", dm, weight).reshape(3 * SH_COEFFS, -1).float()
            self.sh_b[cam, :, 0] = torch.einsum("ij,rj->ri", dm, bias).reshape(-1).float()

    def forward(self, rgb, depth, f1, f2, f3):
        gs = self.gs
        d1, d2, d3 = gs.depth_encoder(depth)
        up3 = gs.up(gs.decoder3(torch.cat([f3, d3], 1)))
        up2 = gs.up(gs.decoder2(torch.cat([up3, f2, d2], 1)))
        up1 = gs.up(gs.decoder1(torch.cat([up2, f1, d1], 1)))
        if self.mark is not None:
            self.mark("heads_unet")
        out = gs.out_relu(gs.out_conv(torch.cat([up1, rgb, depth], 1)))
        y = F.relu(F.conv2d(out, self.w3, self.b3, padding=1), inplace=True)  # [n, 4 * 32, H, W]
        small = F.conv2d(y, self.w1, self.b1)  # rot 4, scale 3, opacity 1 (pre-activation)
        n, dim = y.shape[0], gs.head_dim
        sh = torch.baddbmm(self.sh_b, self.sh_w, y[:, 3 * dim:].reshape(n, dim, -1))  # [n, 48, H * W]
        return small, sh


@contextlib.contextmanager
def cudnn_tf32(enabled):
    """cuDNN TF32 for the convolutions inside (Ampere+; a no-op on a 2080 Ti). The voxel 1x1 convs see another voxel
    count than in VFNet (sparse), so cuDNN may pick a kernel that rounds to TF32 differently: calibrate_voxel_tf32."""
    saved = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = saved


def flying_pixels_batch(depth):
    """ffgs_chase.flying_pixels for [n, 1, H, W] at once: 3x3 max minus min (replicate pad) over the pixel's depth."""
    pad = F.pad(depth, (1, 1, 1, 1), mode="replicate")
    spread = F.max_pool2d(pad, 3, stride=1) + F.max_pool2d(-pad, 3, stride=1)  # max - min, exact
    from ffgs_chase import FLYING_RELATIVE_SPREAD

    return (spread / depth.clamp(min=1e-3) > FLYING_RELATIVE_SPREAD).reshape(depth.shape[0], -1)


class FastFrontEnd:
    """The fast tick: uint8 camera images on the GPU -> culled Gaussians -> view RGB + alpha, from a loaded
    SingleFrame (its weights, masks, render and coverage functions)."""

    def __init__(self, sf, fp16=False, graphs=False, benchmark=False, channels_last=False, net_wh=None, repo=None,
                 sparse=True, voxel_tf32=None, jit=False):
        from ffgs_chase import SOURCE_WH

        self.sf = sf
        self.device = sf.mask.device
        self.m = sf.model
        self.dn, self.gs = self.m.depth_net, self.m.gs_net
        self.net_wh = tuple(net_wh or SOURCE_WH)
        self.fp16, self.graphs, self.channels_last, self.sparse = fp16, graphs, channels_last, sparse
        self.voxel_tf32 = torch.backends.cudnn.allow_tf32 if voxel_tf32 is None else bool(voxel_tf32)
        torch.backends.cudnn.benchmark = bool(benchmark)
        if self.net_wh == tuple(SOURCE_WH):
            self.mask = sf.mask
        else:
            if self.net_wh[0] % 32 or self.net_wh[1] % 32:
                raise ValueError("network input sides must be multiples of 32 (ResNet stride)")
            self.mask = load_masks(repo, sf.order, self.net_wh)
        self.heads = Heads(self.gs)
        self.jit = jit
        self.traced_heads = None
        self.jit_error = None
        if channels_last:
            for module in (self.dn, self.gs, self.heads):
                module.to(memory_format=torch.channels_last)
        self.resizers = {}
        self.rig_key = None
        self.graph = None
        self.last = {}
        self.clock = None  # fast_bench.py: a synchronising stage clock (never during graph capture / replay)

    def _mark(self, stage):
        if self.clock is not None:
            self.clock.mark(stage)

    # ---- per rig: camera matrices, fusion geometry, folded SH weights
    def set_rig(self, intrinsics, camera_to_ego, image_wh):
        """Set the six camera-to-source-ego transforms in CAMS order before each tick.

        Motion-compensated transforms are supported. A changed rig rebuilds fusion
        geometry, refolds SH weights, and invalidates the trace and CUDA graph.
        """
        from ffgs_chase import CAMS

        key = hashlib.sha256(np.ascontiguousarray(intrinsics).tobytes() + np.ascontiguousarray(camera_to_ego).tobytes()
                             + repr(tuple(image_wh)).encode()).hexdigest()
        if key == self.rig_key:
            return
        self.rig_key = None
        self.graph = None
        self.traced_heads = None
        net_w, net_h = self.net_wh
        order = [CAMS.index(name) for name in self.sf.order]
        scaled = []
        for i in order:  # as SingleFrame.batch, at the network size
            k = np.eye(4)
            k[:3, :3] = intrinsics[i]
            k[0] *= net_w / image_wh[0]
            k[1] *= net_h / image_wh[1]
            scaled.append(k)
        extr = torch.from_numpy(camera_to_ego[order]).float()[None].to(self.device)
        inputs = {"mask": self.mask, "extrinsics": extr, "extrinsics_inv": torch.linalg.inv(extr)}
        for scale in range(self.m.fusion_level + 2):
            k = np.stack(scaled)
            k[:, :2] /= 2**scale
            inputs["K", scale] = torch.from_numpy(k).float()[None].to(self.device)
            inputs["inv_K", scale] = torch.from_numpy(np.linalg.inv(k)).float()[None].to(self.device)
        self.inputs = inputs
        self.k0 = inputs["K", 0][0]
        self.e2c = inputs["extrinsics_inv"][0]
        self._fusion_geometry()
        self.heads.fold_sh(inputs["extrinsics"][0, :, :3, :3])
        if self.jit:
            self._trace_heads()
        self.rig_key = key

    def _trace_heads(self):
        w, h = self.net_wh
        example = (torch.rand(6, 3, h, w, device=self.device), 5 + torch.rand(6, 1, h, w, device=self.device),
                   torch.rand(6, 64, h // 2, w // 2, device=self.device),
                   torch.rand(6, 64, h // 4, w // 4, device=self.device),
                   torch.rand(6, 128, h // 8, w // 8, device=self.device))
        self.heads.mark = None
        self.jit_error = None
        try:
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
                self.traced_heads = torch.jit.trace(self.heads, example, check_trace=False)
        except Exception as error:  # record the failed trace and run eager
            self.jit_error = f"{type(error).__name__}: {error}"[:500]

    @torch.no_grad()
    def _fusion_geometry(self):
        """VFNet.backproject_into_voxel / project_voxel_into_image, the parts that depend only on the rig, computed
        with VFNet's own methods once (they sync; that is fine here)."""
        fn = self.dn.fusion_net
        lev = self.m.fusion_level
        net_w, net_h = self.net_wh
        h, w = net_h // 2 ** (lev + 1), net_w // 2 ** (lev + 1)
        K, inv_K = self.inputs["K", lev + 1], self.inputs["inv_K", lev + 1]
        extr, extr_inv = self.inputs["extrinsics"], self.inputs["extrinsics_inv"]
        voxel_pts = fn.voxel_pts.to(device=extr.device, dtype=torch.float32)
        pix, valid, zfeat = [], [], []
        for cam in range(fn.num_cams):
            mask_img = F.interpolate(self.mask[:, cam], [h, w], mode="bilinear", align_corners=True)
            v_local = torch.matmul(extr_inv[:, cam, :3, :], voxel_pts)
            coords = fn.calculate_sample_pixel_coords(K[:, cam], v_local, w, h)
            valid.append(fn.calculate_valid_mask(mask_img, coords, v_local))
            pix.append(coords)
            zfeat.append(v_local[:, 2:3, :] / fn.voxel_size[0])
        count = torch.sum(torch.cat(valid, dim=1), dim=1, keepdim=True)
        self.f_pix = torch.cat(pix)  # [6, n_voxels, 1, 2]
        self.f_valid = torch.cat(valid).float()  # [6, 1, n_voxels]
        self.f_z = torch.cat(zfeat)  # [6, 1, n_voxels]
        self.f_non = (count == 1).float()
        self.f_ovl = (count == 2).float()
        self._sparse_voxels(torch.cat(valid)[:, 0], count[0, 0])
        if (h, w) == (fn.img_h, fn.img_w):
            pixel_grid, depth_grid, pixel_ones = (t.to(device=extr.device, dtype=torch.float32)
                                                  for t in (fn.pixel_grid, fn.depth_grid, fn.pixel_ones))
        else:
            bins = torch.linspace(fn.proj_d_str, fn.proj_d_end, fn.proj_d_bins)
            pixel_grid = fn.create_pixel_grid(fn.batch_size, h, w).to(extr.device).float()
            depth_grid = fn.create_depth_grid(fn.batch_size, h * w, fn.proj_d_bins, bins).to(extr.device).float()
            pixel_ones = torch.ones(fn.batch_size, 1, fn.proj_d_bins, h * w, device=extr.device)
        grids = []
        for cam in range(fn.num_cams):
            cam_points = torch.matmul(inv_K[:, cam, :3, :3], pixel_grid)
            cam_points = depth_grid * cam_points.view(fn.batch_size, 3, 1, h * w)
            cam_points = torch.cat([cam_points, pixel_ones], dim=1).view(fn.batch_size, 4, -1)
            grid = torch.matmul(extr[:, cam, :3, :], cam_points).permute(0, 2, 1)
            for i in range(3):
                v_length = fn.voxel_end_p[i] - fn.voxel_str_p[i]
                grid[:, :, i] = (grid[:, :, i] - fn.voxel_str_p[i]) / v_length * 2. - 1.
            grids.append(grid.reshape(fn.batch_size, fn.proj_d_bins, h, w, 3))
        self.f_grid = torch.cat(grids, 1)  # [1, 6 * d_bins, h, w, 3]: one grid_sample for all cameras
        self.f_hw = (h, w)

    def _sparse_voxels(self, valid, count):
        """Static sample lists for the sparse voxel stage. A voxel seen by one camera (count 1) takes that camera's
        sample; one seen by two (count 2) takes the group sums [cams 0+3+4, cams 1+2+5]; every other voxel ends at
        exactly 0 in VFNet (both branches are multiplied by a zero mask). So only the valid (camera, voxel) samples
        of count-1/2 voxels are needed: the rest of VFNet's 6 x 257 x n_voxels tensor is exact zeros."""
        fn = self.dn.fusion_net
        cams = fn.num_cams
        need = valid & ((count == 1) | (count == 2))[None]  # [6, n_voxels]
        per_cam = [need[c].nonzero().squeeze(1) for c in range(cams)]
        width = max(1, max(int(ids.numel()) for ids in per_cam))
        grid = torch.zeros(cams, width, 1, 2, device=valid.device)
        zfeat = torch.zeros(cams, 1, width, device=valid.device)
        sample = torch.full((cams, valid.shape[1]), -1, dtype=torch.long, device=valid.device)  # (cam, voxel) -> id
        for c, ids in enumerate(per_cam):
            grid[c, :ids.numel()] = self.f_pix[c, ids]
            zfeat[c, 0, :ids.numel()] = self.f_z[c, 0, ids]
            sample[c, ids] = c * width + torch.arange(ids.numel(), device=valid.device)
        zero = cams * width  # index of an all-zero column appended per tick
        self.v_grid, self.v_z = grid, zfeat
        self.v_non = (count == 1).nonzero().squeeze(1)
        self.v_ovl = (count == 2).nonzero().squeeze(1)
        self.v_non_sample = sample[:, self.v_non].max(0).values  # the one valid camera's sample
        groups = []
        for group in ((0, 3, 4), (1, 2, 5)):  # VFNet.preprocess_overlap, num_cams == 6
            ids = sample[list(group)][:, self.v_ovl]  # [3, n_overlap], -1 where not valid
            ids = torch.where(ids < 0, torch.full_like(ids, zero), ids)
            ids, _ = ids.sort(0)  # valid samples first (camera order), then the zero column
            groups.append(ids[:2])  # a count-2 voxel has at most two valid cameras in a group
            assert bool((ids[2] == zero).all())
        self.v_groups = groups
        self.v_stats = {"n_voxels": int(valid.shape[1]), "count1": int(self.v_non.numel()),
                        "count2": int(self.v_ovl.numel()), "samples": int(need.sum()), "dense_samples": int(valid.numel())}

    def _fusion(self, agg):
        """VFNet.forward (depth) on the packed [6, C, h, w] features, with the cached geometry. Sparse voxel stage
        (see _sparse_voxels): the same per-voxel values as VFNet, computed only where they can be non-zero."""
        if not self.sparse:
            return self._fusion_dense(agg)
        fn = self.dn.fusion_net
        warped = F.grid_sample(agg, self.v_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        feat = torch.cat([warped.squeeze(-1), self.v_z.to(warped.dtype)], dim=1)  # [6, 257, width]
        feat = feat.transpose(0, 1).reshape(feat.shape[1], -1)
        feat = torch.cat([feat, torch.zeros_like(feat[:, :1])], dim=1)  # + the zero column
        non = feat[:, self.v_non_sample][None]  # [1, 257, n_count1]
        with cudnn_tf32(self.voxel_tf32):
            for conv in fn.conv_non_overlap:
                non = conv(non)
        (a1, a2), (b1, b2) = self.v_groups
        overlap = torch.cat([feat[:, a1] + feat[:, a2], feat[:, b1] + feat[:, b2]], dim=0)[None]
        with cudnn_tf32(self.voxel_tf32):
            for conv in fn.conv_overlap:
                overlap = conv(overlap)
        voxel_feat = non.new_zeros(1, non.shape[1], self.v_stats["n_voxels"])
        voxel_feat[:, :, self.v_non] = non
        voxel_feat[:, :, self.v_ovl] = overlap.to(non.dtype)
        return self._project(voxel_feat)

    def _fusion_dense(self, agg):
        """VFNet.forward (depth) as written (all 6 x n_voxels samples), with the cached geometry."""
        fn = self.dn.fusion_net
        warped = F.grid_sample(agg, self.f_pix, mode="bilinear", padding_mode="zeros", align_corners=True)
        feat = torch.cat([warped.squeeze(-1), self.f_z.to(warped.dtype)], dim=1) * self.f_valid.to(warped.dtype)
        f = [feat[c:c + 1] for c in range(fn.num_cams)]
        voxel = f[0] + f[1] + f[2] + f[3] + f[4] + f[5]  # sum(voxel_feat_list), same order
        non = voxel * self.f_non
        with cudnn_tf32(self.voxel_tf32):
            for conv in fn.conv_non_overlap:
                non = conv(non)
        non = non * self.f_non
        overlap = torch.cat([f[0] + f[3] + f[4], f[1] + f[2] + f[5]], dim=1)
        with cudnn_tf32(self.voxel_tf32):
            for conv in fn.conv_overlap:
                overlap = conv(overlap)
        overlap = overlap * self.f_ovl
        voxel_feat = non + overlap
        return self._project(voxel_feat)

    def _project(self, voxel_feat):
        fn = self.dn.fusion_net
        self._mark("dn_fusion_voxel")
        channels = voxel_feat.shape[1]
        volume = voxel_feat.view(1, channels, fn.z_dim, fn.y_dim, fn.x_dim)
        proj = F.grid_sample(volume, self.f_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        h, w = self.f_hw
        proj = proj.view(channels, fn.num_cams, fn.proj_d_bins, h, w).transpose(0, 1)
        proj = proj.reshape(fn.num_cams, channels * fn.proj_d_bins, h, w)  # = view(b, d_bins * C, h, w) per camera
        if self.channels_last:
            proj = proj.contiguous(memory_format=torch.channels_last)
        self._mark("dn_fusion_project")
        proj = fn.reduce_dim(proj)
        self._mark("dn_reduce_dim")
        return proj

    def _network(self, rgb_u8):
        """uint8 [6, 3, h, w] -> per-pixel Gaussian fields and view-independent masks; no host sync."""
        m, dn = self.m, self.dn
        lev = m.fusion_level
        net_w, net_h = self.net_wh
        rgb = rgb_u8.float() / 255
        if self.channels_last:
            rgb = rgb.contiguous(memory_format=torch.channels_last)
        autocast = torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16, cache_enabled=not self.graphs)
        with autocast:
            feats = dn.encoder(rgb)
            up_h, up_w = feats[lev].shape[-2:]
            agg = dn.conv1x1(torch.cat([feats[lev]] + [F.interpolate(f, [up_h, up_w], mode="bilinear", align_corners=True)
                                                       for f in feats[lev + 1:]], dim=1))
            self._mark("dn_encoder")
            proj = self._fusion(agg)
            feat_in = list(feats[:lev]) + [proj]
            disp = dn.decoder(feat_in)[("disp", 0)]
        self._mark("dn_decoder")
        # DrivingForwardModel.to_depth, all cameras, fp32
        min_disp, max_disp = 1 / m.max_depth, 1 / m.min_depth
        disp = F.interpolate(disp.float(), [net_h, net_w], mode="bilinear", align_corners=False)
        depth = 1 / (min_disp + (max_disp - min_disp) * disp)
        depth = depth * self.k0[:, 0:1, 0:1].unsqueeze(2) / m.focal_length_scale
        from models.gaussian import depth2pc

        xyz = depth2pc(depth, self.e2c, self.k0)  # [6, H * W, 3]
        self._mark("depth_maps")
        self.heads.mark = self._mark if self.clock is not None else None
        heads = self.traced_heads if self.traced_heads is not None else self.heads
        with autocast:
            small, sh = heads(rgb, depth, *feat_in)
        small = small.float()
        rot = F.normalize(small[:, 0:4], dim=1)
        scale = torch.clamp_max(F.softplus(small[:, 4:7], beta=100), 0.01)
        opacity = torch.sigmoid(small[:, 7:8])
        self._mark("gaussian_heads")
        from ffgs_chase import EGO_BOX, FAINT_OPACITY

        n = depth.shape[0]
        valid = (depth != 0.0).view(n, -1) & ~flying_pixels_batch(depth)
        flat = xyz.reshape(-1, 3)
        x, y, z = flat.unbind(-1)
        ego = (x > EGO_BOX["x"][0]) & (x < EGO_BOX["x"][1]) & (y.abs() < EGO_BOX["y"]) & (z < EGO_BOX["z"])
        faint = opacity.reshape(-1) < FAINT_OPACITY
        self._mark("masks_cull")
        return {"depth": depth, "xyz": flat, "rot": rot.reshape(n, 4, -1), "scale": scale.reshape(n, 3, -1),
                "opacity": opacity.reshape(n, 1, -1), "sh": sh, "valid": valid.reshape(-1),
                "ego": ego, "faint": faint}

    def network(self, rgb_u8, *, copy=False):
        """Return per-pixel maps. With graphs, tensors are borrowed until the next
        replay. Pass copy=True to retain independent tensors across ticks.
        """
        if not self.graphs:
            return self._network(rgb_u8)
        clock, self.clock = self.clock, None
        if self.graph is None:
            self.g_in = torch.empty_like(rgb_u8)
            self.g_in.copy_(rgb_u8)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):  # warm-up: cudnn.benchmark picks, allocator settles
                    self._network(self.g_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.g_out = self._network(self.g_in)
            self.graph = graph
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # the warm-up's side-stream blocks: the main stream would never reuse them
        self.g_in.copy_(rgb_u8)
        self.graph.replay()
        self.clock = clock
        self._mark("network_graph")
        return {name: value.clone() for name, value in self.g_out.items()} if copy else self.g_out

    def _gather(self, maps, index):
        """Compact Gaussians in SingleFrame.predict's order (camera-major, pixel order)."""
        hw = maps["rot"].shape[-1]
        cam, pix = index // hw, index % hw
        xyz = maps["xyz"][index]
        rot = maps["rot"][cam, :, pix]
        scale = maps["scale"][cam, :, pix]
        opacity = maps["opacity"][cam, :, pix]
        sh = maps["sh"][cam, :, pix].float().view(-1, 3, SH_COEFFS).transpose(1, 2).contiguous()
        self._mark("gather")
        return xyz, rot, scale, opacity, sh

    def _view_keep(self, xyz, valid, ego, faint, target, chase_culls):
        from ffgs_chase import LENS_CLEARANCE_M, TAIL_CORRIDOR

        if chase_culls is None:
            chase_culls = target is self.sf.chase
        radius = LENS_CLEARANCE_M if chase_culls else 1.0  # realook_pairs.LENS_M
        lens = (xyz - target[4]).norm(dim=-1) < radius
        if chase_culls:
            x, y, z = xyz.unbind(-1)
            c = TAIL_CORRIDOR
            tail = (x > c["x"][0]) & (x < c["x"][1]) & (y.abs() < c["y"]) & (z > c["z"])
        else:
            tail = torch.zeros_like(lens)
        keep = valid & ~(ego | lens | faint | tail)
        self.last = {"culls": (valid, ego, lens, faint, tail), "keep": keep}
        return keep

    def gather(self, maps, target=None, *, chase_culls=None):
        """Single-view path: apply all culls before the one compaction."""
        if target is None:
            target = self.sf.chase
        keep = self._view_keep(maps["xyz"], maps["valid"], maps["ego"], maps["faint"], target, chase_culls)
        return self._gather(maps, keep.nonzero().squeeze(1))

    def gather_common(self, maps):
        """Gather the source fields once for multiple renders. Retain ego/faint
        masks on the valid splats so per-view counts include overlapping culls.
        """
        index = maps["valid"].nonzero().squeeze(1)
        ego, faint = maps["ego"][index], maps["faint"][index]
        return self._gather(maps, index), ego, faint

    def cull_view(self, common, target, *, chase_culls=None):
        """Apply the requested view's clearance and (for chase) tail corridor."""
        fields, ego, faint = common
        keep = self._view_keep(fields[0], torch.ones_like(ego), ego, faint, target, chase_culls)
        index = keep.nonzero().squeeze(1)
        return tuple(field[index] for field in fields)

    def cull_stats(self):
        """SingleFrame.cull_stats for the last tick (counts among valid, non-flying points); syncs."""
        culls, keep = self.last["culls"], self.last["keep"]
        valid = culls[0]
        stats = {"kept": int(keep.sum())}
        for i, name in enumerate(("ego", "lens", "faint", "tail"), 1):
            stats[name] = int((culls[i] & valid).sum())
        return stats

    def resize(self, frames_u8):
        """uint8 [6, 3, H, W] (or a channels-last view of [6, H, W, 3]) on the GPU -> network size, bit-exact Pillow."""
        wh = (frames_u8.shape[-1], frames_u8.shape[-2])
        if wh not in self.resizers:
            self.resizers[wh] = GpuLanczos(wh, self.net_wh, self.device)
        out = self.resizers[wh](frames_u8)
        self._mark("upload_resize")
        return out

    def upload(self, frames):
        """Pinned uint8 [6, H, W, 3] -> GPU [6, 3, H, W] view (no copy for the layout); GPU frames pass through."""
        if frames.is_cuda:
            return frames
        return frames.cuda(non_blocking=True).permute(0, 3, 1, 2)

    def render(self, fields, target, wh):
        from ffgs_chase import unpremultiply

        frame = self.sf.render(fields, target, wh)
        self._mark("rasterize")
        alpha = self.sf.coverage(fields, target, wh)
        self._mark("coverage")
        frame = unpremultiply(frame, alpha)  # the one coverage render, used for both
        frame = (frame.clamp(0, 1) * 255).round().byte()
        self._mark("unpremultiply")
        return frame, alpha

    def tick(self, frames_u8, target, wh, *, chase_culls=None):
        """Full-resolution uint8 [6, 3, H, W] GPU frames in the model's camera order -> (rgb u8 [3, h, w], alpha
        [h, w]), both on the GPU. The model's chase target uses chase culls; other
        targets use the training-view lens. Pass chase_culls=True for a resized chase target.
        """
        fields = self.gather(self.network(self.resize(frames_u8)), target, chase_culls=chase_culls)
        return self.render(fields, target, wh)


@torch.no_grad()
def calibrate_voxel_tf32(sf, dataroot, geometry, frames, **kwargs):
    """Pick the voxel-conv TF32 setting whose depth is closest to SingleFrame.predict on one tick. On a GPU without
    TF32 both give the same. Respect a global opt-out of TF32. Returns (setting, max errors by setting)."""
    inputs = sf.batch(dataroot, *geometry)
    _, out = sf.predict(inputs)
    ref = torch.cat([out["cam", c]["depth", 0, 0] for c in range(6)])
    errors = {}
    candidates = (True, False) if torch.backends.cudnn.allow_tf32 else (False,)
    for flag in candidates:
        fast = FastFrontEnd(sf, voxel_tf32=flag, **kwargs)
        fast.set_rig(geometry[1], geometry[2], (frames.shape[-1], frames.shape[-2]))
        depth = fast.network(fast.resize(frames))["depth"]
        errors[flag] = ((depth - ref).abs() / ref).max().item()
    return min(errors, key=errors.get), errors


def model_order_files(sf, files):
    from ffgs_chase import CAMS

    return [files[CAMS.index(name)] for name in sf.order]


def chase_target(sf, wh):
    from ffgs_chase import chase_geometry

    intrinsics, extr, eye = chase_geometry("tpv", tuple(wh))
    return sf.target(intrinsics, extr, eye, tuple(wh))


# ----------------------------------------------------------------------------------------------- self-tests
def lanczos_self_test(images=(), device="cpu"):
    """GpuLanczos == Pillow LANCZOS, bit for bit: noise, a synthetic photo-like pattern and real JPEGs."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:900, :1600]
    pattern = np.stack([xx * 255 // 1599, yy * 255 // 899, ((xx // 37 + yy // 23) % 2) * 255], -1).astype(np.uint8)
    cases = [((1600, 900), (640, 352)), ((1600, 900), (512, 288)), ((1600, 900), (448, 256)), ((97, 61), (40, 23)),
             ((50, 40), (50, 17)), ((33, 20), (70, 41))]
    checked = 0
    for in_wh, out_wh in cases:
        sources = [rng.integers(0, 256, (in_wh[1], in_wh[0], 3), np.uint8)]
        if in_wh == (1600, 900):
            sources += [pattern] + [image for image in images if image.shape[:2] == (900, 1600)]
        resize = GpuLanczos(in_wh, out_wh, device)
        for source in sources:
            want = np.asarray(Image.fromarray(source).resize(out_wh, Image.LANCZOS))
            got = resize(torch.from_numpy(source).to(device).permute(2, 0, 1)).permute(1, 2, 0).cpu().numpy()
            diff = np.abs(want.astype(int) - got.astype(int))
            if diff.max():
                raise AssertionError(f"GpuLanczos {in_wh}->{out_wh}: {int((diff > 0).sum())} values differ, max {diff.max()}")
            checked += 1
    print(f"LANCZOS_EXACT_OK {checked} images over {len(cases)} size pairs ({len(images)} real JPEGs)", flush=True)


def compare(ref_rgb, ref_alpha, rgb, alpha):
    """Control-output differences. Max errors are reported, but a single splat that flips across a cull threshold
    (float noise from other cuDNN kernels) moves a few pixels by up to its opacity, so the fractions matter too."""
    drgb = (rgb.float() - ref_rgb.float()).abs()
    dalpha = (alpha.float() - ref_alpha.float()).abs()
    return {"rgb_mae_u8": drgb.mean().item(), "rgb_max_u8": drgb.max().item(),
            "rgb_frac_gt_8": (drgb > 8).float().mean().item(),
            "alpha_max_abs": dalpha.max().item(), "alpha_mae": dalpha.mean().item(),
            "alpha_frac_gt_0p05": (dalpha > 0.05).float().mean().item()}


@torch.inference_mode()
def gpu_self_test(a):
    """Every fast stage against SingleFrame on real ticks of one drive; fp32 path must match to float noise."""
    from ffgs_chase import CameraTables, CHASE_WH, SingleFrame, manifest_rows, tick_geometry, BASE

    sf = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=CHASE_WH)
    nusc = CameraTables(a.dataroot)
    by_file = {sd["filename"]: sd for sd in nusc.sample_data}
    manifest = manifest_rows()[a.scene]
    ref = torch.load(BASE / f"{a.scene}_s0.pt", map_location="cpu")
    ticks = [t for t, ok in zip(ref["ticks"].tolist(), (ref["ok"] & ~ref["hard"]).tolist()) if ok]
    ticks = ticks[:: max(1, len(ticks) // a.test_ticks)][: a.test_ticks]
    report = {"scene": a.scene, "ticks": ticks, "device": torch.cuda.get_device_name(0)}
    loader = FrameLoader(a.dataroot)
    cv2_loader = FrameLoader(a.dataroot, decoder="cv2")
    first = tick_geometry(by_file, nusc, manifest[ticks[0]])
    host0 = loader.submit(model_order_files(sf, first[0])).result()[0]
    voxel_tf32, errors = calibrate_voxel_tf32(sf, a.dataroot, first, host0.cuda().permute(0, 3, 1, 2))
    report["voxel_tf32"] = {"chosen": voxel_tf32, "depth_error": {str(k): v for k, v in errors.items()}}
    print(f"VOXEL_TF32 {voxel_tf32} {errors}", flush=True)
    fast = FastFrontEnd(sf, voxel_tf32=voxel_tf32)
    worst = {}
    for n, tick in enumerate(ticks):
        geometry = tick_geometry(by_file, nusc, manifest[tick])
        inputs = sf.batch(a.dataroot, *geometry)
        files = model_order_files(sf, geometry[0])
        host, sizes = loader.submit(files).result()
        if not torch.equal(cv2_loader.submit(files).result()[0], host):
            raise AssertionError(f"tick {tick}: cv2 decode differs from Pillow decode")
        fast.set_rig(geometry[1], geometry[2], sizes[0])
        frames = fast.upload(host)
        rgb_u8 = fast.resize(frames)
        # 1. image input: bit-exact vs Pillow decode + LANCZOS
        resized_equal = torch.equal(rgb_u8.float() / 255, inputs[("color", 0, 0)][0])
        if not resized_equal:
            raise AssertionError(f"tick {tick}: GPU resize differs from SingleFrame.batch")
        for key in [k for k in inputs if isinstance(k, tuple) and k[0] in ("K", "inv_K")] + ["extrinsics", "extrinsics_inv"]:
            if not torch.equal(inputs[key], fast.inputs[key]):
                raise AssertionError(f"rig tensor {key} differs")
        # 2. network: depth, fields, culls
        ref_fields, out = sf.predict(inputs)
        maps = fast.network(rgb_u8)
        fields = fast.gather(maps)
        stats = fast.cull_stats()
        errs = {"n_ref": int(ref_fields[0].shape[0]), "n_fast": int(fields[0].shape[0]),
                "cull_ref": dict(sf.cull_stats), "cull_fast": stats}
        ref_depth = torch.cat([out["cam", c]["depth", 0, 0] for c in range(6)])
        ref_xyz = torch.cat([out["cam", c]["xyz", 0, 0] for c in range(6)])
        errs["depth_max_rel_all_pixels"] = ((maps["depth"] - ref_depth).abs() / ref_depth).max().item()
        errs["xyz_max_abs_all_pixels"] = (maps["xyz"].view(6, -1, 3) - ref_xyz).abs().max().item()
        errs["n_fast_minus_ref"] = errs["n_fast"] - errs["n_ref"]
        if fields[0].shape[0] == ref_fields[0].shape[0]:
            for name, x, y in zip(("xyz", "rot", "scale", "opacity", "sh"), fields, ref_fields):
                y16 = y[:, :SH_COEFFS] if name == "sh" else y
                errs[f"{name}_max_abs"] = (x - y16).abs().max().item()
        # SH truncation: rendering with 16 coefficients == rendering with 25 (rasterizer reads 16 at degree 3)
        if n == 0:
            full = sf.render(ref_fields, sf.chase, sf.wh)
            cut = sf.render(ref_fields[:4] + (ref_fields[4][:, :SH_COEFFS].contiguous(),), sf.chase, sf.wh)
            errs["sh16_vs_sh25_render_max_abs"] = (full - cut).abs().max().item()
            if errs["sh16_vs_sh25_render_max_abs"] != 0:
                raise AssertionError("the rasterizer reads more than 16 SH coefficients")
        # 3. the frame, both sizes
        for wh in ((512, 288), (832, 480)):
            target = chase_target(sf, wh)
            ref_frame = sf.render(ref_fields, target, wh)
            ref_cov = sf.coverage(ref_fields, target, wh)
            from ffgs_chase import unpremultiply, u8

            ref_rgb = u8(unpremultiply(ref_frame, ref_cov))
            rgb, alpha = fast.render(fields, target, wh)
            errs[f"frame_{wh[0]}x{wh[1]}"] = compare(ref_rgb, ref_cov.cpu(), rgb.cpu(), alpha.cpu())
        print(f"SELFTEST tick {tick}: {json.dumps(errs)}", flush=True)
        report.setdefault("per_tick", []).append(errs)
        for wh in ("512x288", "832x480"):
            for k, v in errs[f"frame_{wh}"].items():
                worst[f"{wh}_{k}"] = max(worst.get(f"{wh}_{k}", 0.0), v)
    loader.close()
    cv2_loader.close()
    report["worst"] = worst
    report["cv2_equals_pil_decode"] = True
    # Float-noise gate for the fp32 path: cuDNN picks other kernels for batch 6 than for batch 1, so a few splats can
    # flip across a cull threshold; a different pipeline would move far more than this.
    ok = all(worst[f"{wh}_rgb_mae_u8"] < 0.5 and worst[f"{wh}_alpha_mae"] < 2e-3 and
             worst[f"{wh}_alpha_frac_gt_0p05"] < 2e-3 for wh in ("512x288", "832x480"))
    report["pass"] = ok
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"FAST_SELFTEST {'OK' if ok else 'FAIL'} worst {json.dumps(worst)}", flush=True)
    if not ok:
        sys.exit(1)


@torch.inference_mode()
def tf32_study(a):
    """Ampere: how much of the fast-vs-reference difference is TF32 noise. For cudnn.allow_tf32 on and off, the
    reference (SingleFrame) and the fast fp32 path (sparse voxels, no graphs) on the same ticks, all compared."""
    from ffgs_chase import CameraTables, CHASE_WH, SingleFrame, manifest_rows, tick_geometry, BASE, u8, unpremultiply

    sf = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=CHASE_WH)
    nusc = CameraTables(a.dataroot)
    by_file = {sd["filename"]: sd for sd in nusc.sample_data}
    manifest = manifest_rows()[a.scene]
    ref = torch.load(BASE / f"{a.scene}_s0.pt", map_location="cpu")
    ticks = [t for t, ok in zip(ref["ticks"].tolist(), (ref["ok"] & ~ref["hard"]).tolist()) if ok]
    ticks = ticks[:: max(1, len(ticks) // a.test_ticks)][: a.test_ticks]
    loader = FrameLoader(a.dataroot)
    pairs = {"ref_tf32_vs_ref_fp32": [], "fast_tf32_vs_ref_tf32": [], "fast_fp32_vs_ref_fp32": [],
             "fast_tf32_vs_ref_fp32": []}
    for tick in ticks:
        geometry = tick_geometry(by_file, nusc, manifest[tick])
        inputs = sf.batch(a.dataroot, *geometry)
        host, sizes = loader.submit(model_order_files(sf, geometry[0])).result()
        out = {}
        for tf32 in (True, False):
            torch.backends.cudnn.allow_tf32 = tf32
            fields, _ = sf.predict(inputs)
            cov = sf.coverage(fields, sf.chase, sf.wh)
            out["ref", tf32] = (u8(unpremultiply(sf.render(fields, sf.chase, sf.wh), cov)), cov.cpu())
            fast = FastFrontEnd(sf, voxel_tf32=tf32)
            fast.set_rig(geometry[1], geometry[2], sizes[0])
            rgb, alpha = fast.tick(fast.upload(host), sf.chase, sf.wh)
            out["fast", tf32] = (rgb.cpu(), alpha.cpu())
        torch.backends.cudnn.allow_tf32 = True
        pairs["ref_tf32_vs_ref_fp32"].append(compare(*out["ref", False], *out["ref", True]))
        pairs["fast_tf32_vs_ref_tf32"].append(compare(*out["ref", True], *out["fast", True]))
        pairs["fast_fp32_vs_ref_fp32"].append(compare(*out["ref", False], *out["fast", False]))
        pairs["fast_tf32_vs_ref_fp32"].append(compare(*out["ref", False], *out["fast", True]))
    loader.close()
    report = {"device": torch.cuda.get_device_name(0), "ticks": ticks,
              "pairs": {name: {k: max(m[k] for m in ms) for k in ms[0]} for name, ms in pairs.items()}}
    for name, worst in report["pairs"].items():
        print(f"TF32_STUDY {name}: {json.dumps(worst)}", flush=True)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + "\n")


# ----------------------------------------------------------------------------------------------- exporter
@torch.inference_mode()
def export(a):
    """ffgs_chase.py --clean --full-alpha, through FastFrontEnd: same files (rgb/<scene>_s0.pt + timing.json)."""
    import subprocess

    from mrv.chase_wh import GEOMETRY_MODE, wh_tag
    from ffgs_chase import (BASE, CameraTables, GEOMETRY_VERSION, KEYS, PIN, SingleFrame,
                            manifest_rows, rig_sha256, tick_geometry, CLEAN_BG, LENS_CLEARANCE_M, TAIL_CORRIDOR,
                            FLYING_RELATIVE_SPREAD, FAINT_OPACITY, EGO_BOX)

    revision = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise ValueError(f"Expected DrivingForward {PIN}, found {revision}")
    sf = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=a.chase_wh)
    fast = None
    nusc = CameraTables(a.dataroot)
    by_file = {sd["filename"]: sd for sd in nusc.sample_data}
    manifest = manifest_rows()
    loader = FrameLoader(a.dataroot)
    width, height = a.chase_wh
    (a.out / "rgb").mkdir(parents=True, exist_ok=True)
    timing = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "revision": revision,
              "exporter": "ffgs_fast.py", "precision": a.precision, "graphs": a.graphs, "benchmark": a.benchmark,
              "chase": "tpv", "crop_top": 0, "drives": {}, "chase_wh": list(a.chase_wh),
              "chase_k": sf.intrinsics.tolist(), "geometry_mode": GEOMETRY_MODE, "geometry_version": GEOMETRY_VERSION,
              "clean": dict(background=CLEAN_BG, lens_clearance_m=LENS_CLEARANCE_M, tail_corridor=TAIL_CORRIDOR,
                            flying_relative_spread=FLYING_RELATIVE_SPREAD, faint_opacity=FAINT_OPACITY,
                            ego_box=EGO_BOX)}
    for scene in a.drives:
        path = BASE / f"{scene}_s0.pt"
        ref = torch.load(path, map_location="cpu")
        ref.pop("lat", None)
        ticks = ref["ticks"].tolist()
        if ref.get("swap_from", -1) != -1 or ref.get("src_ticks", ref["ticks"]).tolist() != ticks:
            raise ValueError(f"{scene}: expected the original, unswapped timeline")
        accepted = (ref["ok"] & ~ref["hard"]).tolist()
        todo = [(i, tick) for i, tick in enumerate(ticks) if accepted[i]]
        placements = [tick for _, tick in todo if tick % 5 == 0]
        if not placements:
            raise ValueError(f"{scene}: no accepted placement ticks")
        for _, tick in todo:
            key = KEYS / scene / f"t{tick:04d}.jpg"
            if not key.is_file():
                raise FileNotFoundError(f"Accepted tick has no scorer key: {key}")
        frames = torch.zeros(len(ticks), 3, height, width, dtype=torch.uint8)
        ref["alpha"] = torch.zeros(len(ticks), height, width, dtype=torch.float32)
        elapsed = []
        geometries = [tick_geometry(by_file, nusc, manifest[scene][tick]) for _, tick in todo]
        rigs = {rig_sha256(geometry) for geometry in geometries}
        if len(rigs) != 1:
            raise ValueError(f"{scene}: rig calibration changed within the drive ({len(rigs)} versions)")
        rig = rigs.pop()
        if a.decoder == "cv2":
            first = model_order_files(sf, geometries[0][0])
            same = torch.equal(FrameLoader(a.dataroot, workers=1).submit(first).result()[0].clone(),
                               FrameLoader(a.dataroot, workers=1, decoder="cv2").submit(first).result()[0])
            loader.decoder = "cv2" if same else "pil"
            print(f"DECODER {scene} {loader.decoder} (cv2 == Pillow on the first tick: {same})", flush=True)
        pending = loader.submit(model_order_files(sf, geometries[0][0]), upload=True)
        for n, (i, _) in enumerate(todo):
            start = time.perf_counter()
            geometry = geometries[n]
            host, sizes = pending.result()
            if n + 1 < len(todo):
                pending = loader.submit(model_order_files(sf, geometries[n + 1][0]), upload=True)  # t+1 during t
            if fast is None:
                calibration_frames = host if host.is_cuda else host.cuda().permute(0, 3, 1, 2)
                voxel_tf32, errors = calibrate_voxel_tf32(sf, a.dataroot, geometry, calibration_frames)
                print(f"VOXEL_TF32 {voxel_tf32} (max relative depth error vs SingleFrame: {errors})", flush=True)
                timing["voxel_tf32"] = {"chosen": voxel_tf32, "depth_error": {str(k): v for k, v in errors.items()}}
                fast = FastFrontEnd(sf, fp16=a.precision == "fp16", graphs=a.graphs, benchmark=a.benchmark,
                                    voxel_tf32=voxel_tf32)
            fast.set_rig(geometry[1], geometry[2], sizes[0])
            rgb, alpha = fast.tick(fast.upload(host), sf.chase, sf.wh)
            frames[i], ref["alpha"][i] = rgb.cpu(), alpha.cpu()
            elapsed.append(time.perf_counter() - start)
        assert len(elapsed) == sum(accepted)
        ref.update(rgb=frames, method="DrivingForward-SF tpv (ffgs_fast)", chase_wh=list(a.chase_wh), crop_top=0,
                   geometry_mode=GEOMETRY_MODE, geometry_version=GEOMETRY_VERSION, rig_sha256=rig)
        dst = a.out / "rgb" / path.name
        torch.save(ref, dst.with_suffix(".tmp"))
        os.replace(dst.with_suffix(".tmp"), dst)
        acc = torch.tensor(accepted)
        timing["drives"][scene] = {"frames": len(elapsed), "placement_ticks": placements, "rig_sha256": rig,
                                   "decoder": loader.decoder,
                                   "coverage_ge_0p10": float((ref["alpha"][acc] >= 0.10).float().mean()),
                                   "tick_median_s": statistics.median(elapsed[3:] or elapsed)}
        (a.out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(f"FAST_RENDER_OK {scene} {wh_tag(a.chase_wh)} frames={len(elapsed)} "
              f"median_tick_ms={1000 * statistics.median(elapsed[3:] or elapsed):.1f}", flush=True)
    loader.close()


def main():
    from ffgs_chase import DRIVES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=ROOT / "data/nuscenes_full")
    p.add_argument("--out", type=Path)
    p.add_argument("--chase-wh", default="512x288")
    p.add_argument("--drives", nargs="+", default=list(DRIVES), choices=DRIVES)
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                   help="fp16 autocast for the depth net + Gaussian heads (see runs/realook/fast_frontend for drift)")
    p.add_argument("--decoder", choices=("pil", "cv2"), default="cv2",
                   help="JPEG decoder: cv2 (libjpeg-turbo, ~3x faster with threads; checked identical to Pillow on the "
                        "first tick of every drive, else Pillow is used) or pil")
    p.add_argument("--no-graphs", dest="graphs", action="store_false", help="do not CUDA-graph the network part")
    p.add_argument("--no-benchmark", dest="benchmark", action="store_false", help="cudnn.benchmark off")
    p.add_argument("--self-test-cpu", action="store_true", help="GpuLanczos vs Pillow on the CPU (+ real JPEGs if found)")
    p.add_argument("--self-test", action="store_true", help="GPU equivalence vs SingleFrame on real ticks")
    p.add_argument("--tf32-study", action="store_true", help="Ampere: reference and fast path with TF32 on / off")
    p.add_argument("--scene", default="scene-0468")
    p.add_argument("--test-ticks", type=int, default=6)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    from mrv.chase_wh import parse_wh

    a.chase_wh = parse_wh(a.chase_wh)
    if a.self_test_cpu:
        images = []
        for camera in ("CAM_FRONT", "CAM_BACK_LEFT"):
            folder = a.dataroot / "samples" / camera
            if folder.is_dir():
                for name in sorted(os.listdir(folder))[:2]:
                    with Image.open(folder / name) as image:
                        images.append(np.asarray(image.convert("RGB")))
        lanczos_self_test(images)
        return
    if a.self_test:
        gpu_self_test(a)
        return
    if a.tf32_study:
        tf32_study(a)
        return
    if a.out is None:
        p.error("--out is required")
    export(a)


if __name__ == "__main__":
    main()
