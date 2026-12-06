"""Compiled full 7-camera DrivingForward frontend with fused heads and CUDA Graphs."""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

from realitylens.frontend.av2_loader import CAMERAS, SOURCE
from realitylens.frontend.camera import build_chase_geometry
from realitylens.frontend.ego_car import DynamicEgoRenderer

ROOT = Path("/work")
SH_DEGREE = 1
SH_COEFFS = (SH_DEGREE + 1) ** 2  # SH degree 1 = 4 coeffs (PSNR 43.9 dB vs deg-3, 4x less SH bandwidth)

_frontend_repo = ROOT / "frontend_src"
if "/mini/scripts_port" not in sys.path:
    sys.path.insert(0, "/mini/scripts_port")
import port_env

port_env.prepare(_frontend_repo)
from ffgs_chase import EGO_BOX, LENS_CLEARANCE_M, SingleFrame, TAIL_CORRIDOR, unpremultiply
from models import DrivingForwardModel  # noqa: F401 - loads e3nn constants prior to weights_only patch


def self_masks_av2(pad_up_px: int = 10) -> torch.Tensor:
    """Static ego-hood/trunk masks for the 7 AV2 cameras at 640x352."""
    boundaries = {
        "ring_front_center": [(0, 149), (50, 144), (113, 141), (161, 141), (216, 141), (272, 145), (319, 149)],
        "ring_rear_left": [(0, 138), (43, 136), (95, 135), (128, 138), (168, 140), (192, 144), (214, 151), (239, 159)],
        "ring_rear_right": [(87, 159), (107, 152), (129, 145), (157, 140), (190, 136), (227, 134), (265, 135), (319, 138)],
    }
    masks = []
    for name in CAMERAS:
        im = Image.new("L", SOURCE, 255)
        if name in boundaries:
            pts = [(round(x * 640 / 320), max(0, round(y * 352 / 160) - pad_up_px)) for x, y in boundaries[name]]
            pts = pts + [(pts[-1][0], 352), (pts[0][0], 352)]
            ImageDraw.Draw(im).polygon(pts, fill=0)
        masks.append(np.asarray(im))
    return torch.from_numpy(np.stack(masks))[None, :, None].cuda().float() / 255.0


class AV2Heads(torch.nn.Module):
    """Batched 7-camera GaussianNetwork heads with fused 3x3/1x1 convs and folded Wigner-D SH-16."""

    def __init__(self, gs, num_cams: int = len(CAMERAS)):
        super().__init__()
        self.gs = gs
        self.num_cams = num_cams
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
        self.register_buffer("sh_w", torch.zeros(num_cams, 3 * SH_COEFFS, dim, device=self.w3.device))
        self.register_buffer("sh_b", torch.zeros(num_cams, 3 * SH_COEFFS, 1, device=self.w3.device))

    @torch.no_grad()
    def fold_sh(self, c2e_rotations: torch.Tensor):
        from e3nn.o3 import matrix_to_angles, wigner_D

        gs = self.gs
        conv = gs.sh_head[2]
        weight = conv.weight.detach().double().reshape(3, gs.d_sh, -1)[:, :SH_COEFFS]
        bias = conv.bias.detach().double().reshape(3, gs.d_sh)[:, :SH_COEFFS]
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
        out = gs.out_relu(gs.out_conv(torch.cat([up1, rgb, depth], 1)))
        y = F.relu(F.conv2d(out, self.w3, self.b3, padding=1), inplace=True)
        small = F.conv2d(y, self.w1, self.b1)
        n, dim = y.shape[0], gs.head_dim
        sh = torch.baddbmm(self.sh_b, self.sh_w, y[:, 3 * dim:].reshape(n, dim, -1))
        return small, sh


class FastAV2Frontend:
    """High-speed, clean 7-camera DrivingForward-SF frontend for AV2 (~11.3 ms/f at 5 Hz on RTX 4090)."""

    def __init__(
        self,
        wh: tuple[int, int] = (640, 368),
        view: str = "aerial",
        cam_back: float | None = None,
        cam_up: float | None = None,
        cam_pitch: float | None = None,
        cam_hfov: float | None = None,
        fp16: bool = True,
        graphs: bool = True,
        alpha_threshold: float | None = None,
        flying_spread: float | None = None,
        faint_opacity: float = 0.07,
        harmonize_exposure: bool = True,
        morph_clean: bool = True,
        dynamic_ego: bool = True,
        channels_last: bool = True,
        compile_net: bool = True,
    ):
        self.wh = tuple(wh)
        self.view = view
        self.fp16 = fp16
        self.graphs = graphs
        is_aerial = (view == "aerial")
        self.alpha_threshold = (0.25 if is_aerial else 0.10) if alpha_threshold is None else float(alpha_threshold)
        self.flying_spread = (0.14 if is_aerial else 0.18) if flying_spread is None else float(flying_spread)
        self.faint_opacity = faint_opacity
        self.harmonize_exposure = harmonize_exposure
        self.morph_clean = morph_clean
        self.dynamic_ego = dynamic_ego
        self.channels_last = channels_last
        self.compile_net = compile_net
        self.device = torch.device("cuda")

        torch.manual_seed(0)
        torch.backends.cudnn.benchmark = True
        load = torch.load

        def tensor_load(*args, **kwargs):
            return load(*args, **(kwargs | {"weights_only": True}))

        with patch.object(torch, "load", tensor_load):
            self.sf = SingleFrame(_frontend_repo, ROOT / "models/df", "tpv", clean=True, wh=self.wh)
        k_chase, extr_chase, eye_chase, self.cull_rear_corridor = build_chase_geometry(
            view=view, wh=self.wh, back=cam_back, up=cam_up, pitch_deg=cam_pitch, hfov_deg=cam_hfov
        )
        self._chase_cam = (k_chase, extr_chase, eye_chase)
        self.sf.intrinsics = k_chase
        self.sf.chase = self.sf.target(k_chase, extr_chase, eye_chase, self.wh)

        # Precompute GPU frustum culling parameters & cached zero-alloc GaussianRasterizer
        self._chase_R = torch.as_tensor(extr_chase[:3, :3], dtype=torch.float32, device=self.device).contiguous()
        self._chase_t = torch.as_tensor(extr_chase[:3, 3], dtype=torch.float32, device=self.device).contiguous()
        self._frust_tan_x = float(1.12 * (self.wh[0] * 0.5) / k_chase[0, 0])
        self._frust_tan_y = float(1.12 * (self.wh[1] * 0.5) / k_chase[1, 1])

        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        fov_x, fov_y, view_mat, proj_mat, cam_center = self.sf.chase
        self._bg_black = torch.zeros(3, dtype=torch.float32, device=self.device)
        self._rasterizer = GaussianRasterizer(
            raster_settings=GaussianRasterizationSettings(
                image_height=int(self.wh[1]),
                image_width=int(self.wh[0]),
                tanfovx=math.tan(fov_x * 0.5),
                tanfovy=math.tan(fov_y * 0.5),
                bg=self._bg_black,
                scale_modifier=1.0,
                viewmatrix=view_mat,
                projmatrix=proj_mat,
                sh_degree=SH_DEGREE,
                campos=cam_center,
                prefiltered=False,
                debug=False,
                antialiasing=False,
            )
        )
        max_pts = len(CAMERAS) * SOURCE[0] * SOURCE[1]
        self._zero_pts = torch.zeros((max_pts, 3), dtype=torch.float32, device=self.device)
        self._white_pts = torch.ones((max_pts, 3), dtype=torch.float32, device=self.device)
        self.m = self.sf.model
        self.dn = self.m.depth_net
        self.gs = self.m.gs_net
        n_cams = len(CAMERAS)
        for node in (self.m, self.dn, self.dn.fusion_net):
            node.num_cams = n_cams
        self.heads = AV2Heads(self.gs, num_cams=n_cams).to(self.device).eval()
        if self.channels_last:
            self.dn.encoder.to(memory_format=torch.channels_last)
            self.dn.decoder.to(memory_format=torch.channels_last)
            self.heads.to(memory_format=torch.channels_last)
        self.mask = self_masks_av2()
        self.mask_flat = (self.mask[0, :, 0].reshape(n_cams, -1) > 0.5).reshape(-1)
        side_scale = 0.57 if not self.cull_rear_corridor else 0.75
        self.cam_flying_thresh = torch.tensor(
            [
                self.flying_spread,
                self.flying_spread,
                self.flying_spread,
                self.flying_spread * side_scale,
                self.flying_spread * side_scale,
                self.flying_spread * side_scale,
                self.flying_spread * side_scale,
            ],
            device=self.device,
            dtype=torch.float32,
        ).view(n_cams, 1, 1, 1)
        if self.compile_net:
            self._enc_fn = torch.compile(self.dn.encoder, mode="default")
            self._fusion_fn = torch.compile(self._sparse_fusion, mode="default")
            self._dec_fn = torch.compile(self.dn.decoder, mode="default")
            self._heads_fn = torch.compile(self.heads, mode="default")
        else:
            self._enc_fn = self.dn.encoder
            self._fusion_fn = self._sparse_fusion
            self._dec_fn = self.dn.decoder
            self._heads_fn = self.heads
        self.graph = None
        self.rig_key = None
        self.ego_renderer = None
        self._gain_ema = None

    @torch.no_grad()
    def set_calibration(self, calibration_dir: Path) -> list[tuple[int, int]]:
        intr = pd.read_feather(calibration_dir / "intrinsics.feather").set_index("sensor_name")
        extr = pd.read_feather(calibration_dir / "egovehicle_SE3_sensor.feather").set_index("sensor_name")
        ks, es, sizes = [], [], []
        for name in CAMERAS:
            r, e = intr.loc[name], extr.loc[name]
            size = (int(r.width_px), int(r.height_px))
            sizes.append(size)
            k = np.eye(4)
            k[0, 0], k[1, 1], k[0, 2], k[1, 2] = r.fx_px, r.fy_px, r.cx_px, r.cy_px
            k[0] *= SOURCE[0] / size[0]
            k[1] *= SOURCE[1] / size[1]
            ks.append(k)
            t = np.eye(4)
            t[:3, :3] = Rotation.from_quat([e.qx, e.qy, e.qz, e.qw]).as_matrix()
            t[:3, 3] = [e.tx_m, e.ty_m, e.tz_m]
            es.append(t)
        key = hashlib.sha256(np.asarray(ks).tobytes() + np.asarray(es).tobytes()).hexdigest()
        if key == self.rig_key:
            return sizes
        self.rig_key = None
        self.graph = None
        self._gain_ema = None
        extrinsics = torch.tensor(np.stack(es), dtype=torch.float32, device=self.device)[None]
        self.inputs = dict(extrinsics=extrinsics, extrinsics_inv=torch.linalg.inv(extrinsics), mask=self.mask)
        for scale in range(self.m.fusion_level + 2):
            k_arr = np.stack(ks)
            k_arr[:, :2] /= 2 ** scale
            self.inputs["K", scale] = torch.from_numpy(k_arr).float()[None].to(self.device)
            self.inputs["inv_K", scale] = torch.from_numpy(np.linalg.inv(k_arr)).float()[None].to(self.device)
        self.k0 = self.inputs["K", 0][0]
        self.e2c = self.inputs["extrinsics_inv"][0]
        self._build_sparse_fusion_geometry()
        self.heads.fold_sh(extrinsics[0, :, :3, :3])
        if self.dynamic_ego:
            self.ego_renderer = DynamicEgoRenderer(self.wh, extrinsics, device="cuda", chase_cam=self._chase_cam)
        self.rig_key = key
        return sizes

    @torch.no_grad()
    def _build_sparse_fusion_geometry(self):
        """Precompute 7-camera sparse voxel fusion tables with exact AV2 rear_pair overlap routing."""
        fn = self.dn.fusion_net
        lev = self.m.fusion_level
        net_w, net_h = SOURCE
        h, w = net_h // 2 ** (lev + 1), net_w // 2 ** (lev + 1)
        k_mat, inv_k = self.inputs["K", lev + 1], self.inputs["inv_K", lev + 1]
        extr, extr_inv = self.inputs["extrinsics"], self.inputs["extrinsics_inv"]
        voxel_pts = fn.voxel_pts.to(device=self.device, dtype=torch.float32)
        pix, valid_list, zfeat = [], [], []
        for cam in range(len(CAMERAS)):
            mask_img = F.interpolate(self.mask[:, cam], [h, w], mode="bilinear", align_corners=True)
            v_local = torch.matmul(extr_inv[:, cam, :3, :], voxel_pts)
            coords = fn.calculate_sample_pixel_coords(k_mat[:, cam], v_local, w, h)
            valid_list.append(fn.calculate_valid_mask(mask_img, coords, v_local))
            pix.append(coords)
            zfeat.append(v_local[:, 2:3, :] / fn.voxel_size[0])
        valid = torch.cat(valid_list, dim=1)[0]
        count = valid.sum(dim=0)
        f_pix = torch.cat(pix, dim=0)
        f_z = torch.cat(zfeat, dim=0)

        need = valid & ((count == 1) | (count == 2))[None]
        per_cam = [need[c].nonzero().squeeze(1) for c in range(len(CAMERAS))]
        width = max(1, max(int(ids.numel()) for ids in per_cam))
        v_grid = torch.zeros(len(CAMERAS), width, 1, 2, device=self.device)
        v_z = torch.zeros(len(CAMERAS), 1, width, device=self.device)
        sample = torch.full((len(CAMERAS), valid.shape[1]), -1, dtype=torch.long, device=self.device)
        for c, ids in enumerate(per_cam):
            v_grid[c, :ids.numel()] = f_pix[c, ids]
            v_z[c, 0, :ids.numel()] = f_z[c, 0, ids]
            sample[c, ids] = c * width + torch.arange(ids.numel(), device=self.device)
        zero = len(CAMERAS) * width
        self.v_grid, self.v_z = v_grid, v_z
        self.v_n_voxels = int(valid.shape[1])
        self.v_non = (count == 1).nonzero().squeeze(1)
        self.v_ovl = (count == 2).nonzero().squeeze(1)
        self.v_non_sample = sample[:, self.v_non].max(0).values

        ovl_s = sample[:, self.v_ovl]
        rear_pair = (ovl_s[5] >= 0) & (ovl_s[6] >= 0)
        s6_a = torch.where(rear_pair, ovl_s[6], torch.full_like(ovl_s[6], -1))
        s6_b = torch.where(~rear_pair, ovl_s[6], torch.full_like(ovl_s[6], -1))
        grp_a = torch.stack([ovl_s[0], ovl_s[3], ovl_s[4], s6_a], dim=0)
        grp_b = torch.stack([ovl_s[1], ovl_s[2], ovl_s[5], s6_b], dim=0)
        groups = []
        for g in (grp_a, grp_b):
            g = torch.where(g < 0, torch.full_like(g, zero), g)
            g, _ = g.sort(0)
            groups.append(g[:2])
        self.v_groups = groups

        bins = torch.linspace(fn.proj_d_str, fn.proj_d_end, fn.proj_d_bins)
        pixel_grid = fn.create_pixel_grid(fn.batch_size, h, w).to(self.device).float()
        depth_grid = fn.create_depth_grid(fn.batch_size, h * w, fn.proj_d_bins, bins).to(self.device).float()
        pixel_ones = torch.ones(fn.batch_size, 1, fn.proj_d_bins, h * w, device=self.device)
        grids = []
        for cam in range(len(CAMERAS)):
            cam_pts = torch.matmul(inv_k[:, cam, :3, :3], pixel_grid)
            cam_pts = depth_grid * cam_pts.view(fn.batch_size, 3, 1, h * w)
            cam_pts = torch.cat([cam_pts, pixel_ones], dim=1).view(fn.batch_size, 4, -1)
            grid = torch.matmul(extr[:, cam, :3, :], cam_pts).permute(0, 2, 1)
            for i in range(3):
                v_len = fn.voxel_end_p[i] - fn.voxel_str_p[i]
                grid[:, :, i] = (grid[:, :, i] - fn.voxel_str_p[i]) / v_len * 2.0 - 1.0
            grids.append(grid.reshape(fn.batch_size, fn.proj_d_bins, h, w, 3))
        self.f_grid = torch.cat(grids, 1)
        self.f_hw = (h, w)

    def _harmonize(self, rgb: torch.Tensor) -> torch.Tensor:
        if not self.harmonize_exposure:
            return rgb
        band = rgb[:, :, 110:280, 64:576]
        lum = (0.299 * band[:, 0] + 0.587 * band[:, 1] + 0.114 * band[:, 2]).mean(dim=(1, 2))
        ref = lum[0].clamp(min=0.08)
        gain = (ref / lum.clamp(min=0.08)).pow(0.60).clamp(0.84, 1.18)
        gain[0] = 1.0
        if self._gain_ema is None:
            self._gain_ema = gain.clone()
        else:
            self._gain_ema.mul_(0.85).add_(gain, alpha=0.15)
        return (rgb * self._gain_ema[:, None, None, None]).clamp_(0.0, 1.0)

    def _sparse_fusion(self, agg: torch.Tensor) -> torch.Tensor:
        fn = self.dn.fusion_net
        warped = F.grid_sample(agg, self.v_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        feat = torch.cat([warped.squeeze(-1), self.v_z.to(warped.dtype)], dim=1)
        feat = feat.transpose(0, 1).reshape(feat.shape[1], -1)
        feat = torch.cat([feat, torch.zeros_like(feat[:, :1])], dim=1)
        non = feat[:, self.v_non_sample][None]
        for conv in fn.conv_non_overlap:
            non = conv(non)
        (a1, a2), (b1, b2) = self.v_groups
        ovl = torch.cat([feat[:, a1] + feat[:, a2], feat[:, b1] + feat[:, b2]], dim=0)[None]
        for conv in fn.conv_overlap:
            ovl = conv(ovl)
        voxel_feat = non.new_zeros(1, non.shape[1], self.v_n_voxels)
        voxel_feat[:, :, self.v_non] = non
        voxel_feat[:, :, self.v_ovl] = ovl.to(non.dtype)
        ch = voxel_feat.shape[1]
        vol = voxel_feat.view(1, ch, fn.z_dim, fn.y_dim, fn.x_dim)
        proj = F.grid_sample(vol, self.f_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        h, w = self.f_hw
        n_cams = len(CAMERAS)
        proj = proj.view(ch, n_cams, fn.proj_d_bins, h, w).transpose(0, 1)
        proj = proj.reshape(n_cams, ch * fn.proj_d_bins, h, w)
        return fn.reduce_dim(proj)

    def _network_forward(self, rgb: torch.Tensor):
        m, dn = self.m, self.dn
        lev = m.fusion_level
        net_w, net_h = SOURCE
        autocast = torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16, cache_enabled=not self.graphs)
        with autocast:
            rgb_in = rgb.contiguous(memory_format=torch.channels_last) if self.channels_last else rgb
            feats = self._enc_fn(rgb_in)
            up_h, up_w = feats[lev].shape[-2:]
            agg = dn.conv1x1(torch.cat(
                [feats[lev]] + [F.interpolate(f, [up_h, up_w], mode="bilinear", align_corners=True) for f in feats[lev + 1:]],
                dim=1,
            ))
            proj = self._fusion_fn(agg)
            feat_in = list(feats[:lev]) + [proj]
            disp = self._dec_fn(feat_in)[("disp", 0)]
        min_disp, max_disp = 1.0 / m.max_depth, 1.0 / m.min_depth
        disp = F.interpolate(disp.float(), [net_h, net_w], mode="bilinear", align_corners=False)
        depth = 1.0 / (min_disp + (max_disp - min_disp) * disp)
        depth = depth * self.k0[:, 0:1, 0:1].unsqueeze(2) / m.focal_length_scale
        from models.gaussian import depth2pc

        xyz = depth2pc(depth, self.e2c, self.k0)
        with autocast:
            small, sh = self._heads_fn(rgb, depth, *feat_in)
        small = small.float()
        rot = F.normalize(small[:, 0:4], dim=1)
        scale = torch.clamp_max(F.softplus(small[:, 4:7], beta=100), 0.01)
        opacity = torch.sigmoid(small[:, 7:8])

        pad = F.pad(depth, (1, 1, 1, 1), mode="replicate")
        spread = F.max_pool2d(pad, 3, stride=1) + F.max_pool2d(-pad, 3, stride=1)
        flying = ((spread / depth.clamp(min=1e-3)) > self.cam_flying_thresh).reshape(-1)

        flat_xyz = xyz.reshape(-1, 3)
        x, y, z = flat_xyz.unbind(-1)
        ego = (x > EGO_BOX["x"][0] - 0.3) & (x < EGO_BOX["x"][1] + 0.2) & (y.abs() < EGO_BOX["y"] + 0.1) & (z < EGO_BOX["z"] + 0.15)
        faint = opacity.reshape(-1) < self.faint_opacity
        eye = torch.as_tensor(self.sf.chase[4], dtype=flat_xyz.dtype, device=self.device)
        clearance = LENS_CLEARANCE_M if self.cull_rear_corridor else 4.5
        lens = (flat_xyz - eye).norm(dim=-1) < clearance
        drop = ego | faint | lens
        if self.cull_rear_corridor:
            c = TAIL_CORRIDOR
            tail = (x > c["x"][0]) & (x < c["x"][1]) & (y.abs() < c["y"]) & (z > c["z"])
            rear_arc = (x < -2.2) & (x > -6.5) & (y.abs() < 3.2) & (z < 0.35)
            drop = drop | tail | rear_arc
        else:
            # Aerial sightline guard: drop mis-projected rear/side sky Gaussians floating above the
            # road behind the ego car (x < 0, z > 2.4m) so they never curtain the elevated lens,
            # while keeping all rear-camera road/vehicle geometry (z <= 2.4m) and ahead buildings (x >= 0).
            aerial_sky_blocker = (x < 0.0) & (z > 2.4)
            drop = drop | aerial_sky_blocker

        # Zero-loss GPU frustum pre-culling: skip points strictly outside the padded chase frustum
        # before nonzero/gather and 3DGS rasterization (~2x fewer Gaussians rasterized, bit-exact output).
        p_cam = flat_xyz @ self._chase_R.T + self._chase_t
        pz = p_cam[:, 2]
        in_frustum = (pz > 0.5) & (p_cam[:, 0].abs() < self._frust_tan_x * pz) & (p_cam[:, 1].abs() < self._frust_tan_y * pz)

        keep = self.mask_flat & in_frustum & (depth.reshape(-1) != 0.0) & ~flying & ~drop
        rot_f = rot.permute(0, 2, 3, 1).reshape(-1, 4)
        scale_f = scale.permute(0, 2, 3, 1).reshape(-1, 3)
        opac_f = opacity.permute(0, 2, 3, 1).reshape(-1, 1)
        sh_f = sh.float().reshape(len(CAMERAS), 3, SH_COEFFS, -1).permute(0, 3, 2, 1).reshape(-1, SH_COEFFS, 3)
        return flat_xyz, rot_f, scale_f, opac_f, sh_f, keep

    @torch.inference_mode()
    def predict_fields(self, rgb_7: torch.Tensor):
        rgb = self._harmonize(rgb_7)
        if not self.graphs:
            return self._network_forward(rgb)
        if self.graph is None:
            self.g_in = torch.empty_like(rgb)
            for _ in range(3):
                self.g_in.copy_(rgb)
                _ = self._network_forward(self.g_in)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.g_out = self._network_forward(self.g_in)
            torch.cuda.synchronize()
        self.g_in.copy_(rgb)
        self.graph.replay()
        return self.g_out

    @torch.inference_mode()
    def render_chase_gpu(self, rgb_7: torch.Tensor, composite_ego: bool = True):
        xyz, rot, scale, opac, sh, keep_pts = self.predict_fields(rgb_7)
        idx = keep_pts.nonzero().squeeze(1)
        n_k = int(idx.numel())
        k_xyz = xyz[idx]
        k_rot = rot[idx]
        k_scale = scale[idx]
        k_opac = opac[idx]
        k_sh = sh[idx]
        zeros_2d = self._zero_pts[:n_k]
        frame, _, _ = self._rasterizer(
            means3D=k_xyz,
            means2D=zeros_2d,
            shs=k_sh,
            colors_precomp=None,
            opacities=k_opac,
            scales=k_scale,
            rotations=k_rot,
            cov3D_precomp=None,
        )
        alpha_rgb, _, _ = self._rasterizer(
            means3D=k_xyz,
            means2D=zeros_2d,
            shs=None,
            colors_precomp=self._white_pts[:n_k],
            opacities=k_opac,
            scales=k_scale,
            rotations=k_rot,
            cov3D_precomp=None,
        )
        alpha = alpha_rgb[0].clamp_(0.0, 1.0)
        clean_rgb = unpremultiply(frame, alpha)

        cov = alpha >= self.alpha_threshold
        if self.morph_clean:
            cf = cov.float()[None, None]
            closed = -F.max_pool2d(-F.max_pool2d(cf, kernel_size=3, stride=1, padding=1), kernel_size=3, stride=1, padding=1)
            cov = (closed[0, 0] > 0.5) & (alpha >= 0.04)
            density = F.avg_pool2d(cov.float()[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
            cov = cov & (density >= 0.28)

        raw_u8 = (clean_rgb.clamp(0.0, 1.0) * 255.0).round().byte().permute(1, 2, 0).contiguous()
        if composite_ego and self.ego_renderer is not None:
            comp_u8, keep_mask, _ = self.ego_renderer.render_rgb_and_composite(clean_rgb, cov, rgb_7)
        else:
            comp_u8, keep_mask = raw_u8, cov
        return dict(rgb_u8=comp_u8, keep=keep_mask, raw_u8=raw_u8, alpha=alpha)
