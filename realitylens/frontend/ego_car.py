"""Real-time GPU screen-space G-buffer PBR ego-vehicle renderer with live 7-camera sky reflections."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if "/mini/scripts_port" not in sys.path:
    sys.path.insert(0, "/mini/scripts_port")

from ffgs_chase import chase_geometry
from rv.compose.ego_car_pbr import EgoCar, GLASS, PAINT, SHADOW, TAIL
from rv.splat.raster_torch import render as render_car


class LiveSkyEnv:
    """Lightweight real-time GPU sky/environment panorama built from the 7 AV2 ring cameras (<0.3 ms)."""

    def __init__(self, extrinsics: torch.Tensor, h: int = 32, w: int = 128):
        self.device = extrinsics.device
        self.h, self.w = h, w
        fwd = extrinsics[0, :, :3, 2]  # camera +Z axis in ego frame [7, 3]
        self.yaws = torch.atan2(fwd[:, 1], fwd[:, 0])
        az = torch.linspace(-math.pi, math.pi, w, device=self.device)
        diff = torch.atan2(
            torch.sin(az[:, None] - self.yaws[None, :]),
            torch.cos(az[:, None] - self.yaws[None, :]),
        )
        self.cam_idx = diff.abs().argmin(dim=1)
        chosen_diff = diff[torch.arange(w, device=self.device), self.cam_idx]
        self.u_coord = (-chosen_diff / 0.55).clamp(-0.95, 0.95)
        self.filled = None
        self._ema = None

    @torch.no_grad()
    def update(self, rgb_7: torch.Tensor) -> torch.Tensor:
        """Build upper-hemisphere reflection map and return estimated road ground color `[3]`."""
        h_in = rgb_7.shape[2]
        upper = F.interpolate(rgb_7[:, :, :int(h_in * 0.62), :], size=(self.h, 32), mode="bilinear", align_corners=False)
        u_idx = ((self.u_coord * 0.5 + 0.5) * 31.0).long().clamp(0, 31)
        pano = upper[self.cam_idx, :, :, u_idx].permute(2, 0, 1)
        pano_t = pano.permute(2, 0, 1)[None]
        pano_t = F.avg_pool2d(F.pad(pano_t, (2, 2, 1, 1), mode="replicate"), kernel_size=(3, 5), stride=1)
        pano = pano_t[0].permute(1, 2, 0).contiguous()
        if self._ema is None:
            self._ema = pano.clone()
        else:
            self._ema.mul_(0.75).add_(pano, alpha=0.25)
        self.filled = self._ema
        road_strip = rgb_7[:, :, int(h_in * 0.68):int(h_in * 0.86), int(rgb_7.shape[3] * 0.25):int(rgb_7.shape[3] * 0.75)]
        return road_strip.mean(dim=(0, 2, 3)).clamp(0.12, 0.65)

    def lookup(self, dirs: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        """Lookup unit reflection vectors `[N, 3]` in ego frame -> `[N, 3]` RGB."""
        if self.filled is None:
            return fallback.expand(dirs.shape[0], 3)
        az = torch.atan2(dirs[:, 1], dirs[:, 0])
        el = dirs[:, 2].clamp(0.0, 1.0)
        u = (az / math.pi).clamp(-1.0, 1.0)
        v = (1.0 - 2.0 * el.pow(0.7)).clamp(-1.0, 1.0)
        grid = torch.stack([u, v], dim=-1).view(1, -1, 1, 2)
        env = F.grid_sample(self.filled.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="border", align_corners=True)
        return env[0, :, :, 0].T


class DynamicEgoRenderer:
    """Baked screen-space G-buffer PBR EgoCar renderer (<0.3 ms/frame) with live sky/road reflections."""

    def __init__(
        self,
        wh: tuple[int, int],
        extrinsics: torch.Tensor,
        device: str = "cuda",
        chase_cam: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        self.wh = tuple(wh)
        self.device = torch.device(device)
        k, e, eye = chase_cam if chase_cam is not None else chase_geometry("tpv", self.wh)
        self.k = torch.as_tensor(k, device=self.device, dtype=torch.float32)
        self.e = torch.as_tensor(e, device=self.device, dtype=torch.float32)
        self.eye = torch.as_tensor(eye, device=self.device, dtype=torch.float32)
        self.R_id = torch.eye(3, device=self.device, dtype=torch.float32)
        self.t_zero = torch.zeros(3, device=self.device, dtype=torch.float32)
        self.car = EgoCar(self.device, paint=(0.63, 0.625, 0.615), sky_tint=0.35, light=1.18)
        self.body = self.car.mat != SHADOW
        self.shadow_sel = ~self.body
        self.sky = LiveSkyEnv(extrinsics)

        # Bake static screen-space G-buffer once (ego pose relative to chase camera is rigid)
        xyz_b = self.car.xyz[self.body]
        n_b = self.car.n[self.body]
        rad_b = self.car.radius[self.body]
        mat_b = self.car.mat[self.body]

        xyz_min = xyz_b.min(0).values
        xyz_span = (xyz_b.max(0).values - xyz_min).clamp(min=1e-4)
        p_img = render_car(xyz_b, (xyz_b - xyz_min) / xyz_span, rad_b, self.k, self.e, *self.wh, fill_holes=1)
        n_img = render_car(xyz_b, n_b * 0.5 + 0.5, rad_b, self.k, self.e, *self.wh, fill_holes=1)
        mat_scores = []
        for mid in range(7):
            w = (mat_b == mid).float()[:, None].expand(-1, 3)
            mat_scores.append(render_car(xyz_b, w, rad_b, self.k, self.e, *self.wh, fill_holes=1).rgb[..., 0])
        mat_map = torch.stack(mat_scores, dim=0).argmax(dim=0)

        sh_xyz, sh_rgb, sh_rad = self.car.shade(self.R_id, self.t_zero, self.eye, None, None)
        sh_img = render_car(
            sh_xyz[self.shadow_sel], sh_rgb[self.shadow_sel], sh_rad[self.shadow_sel],
            self.k, self.e, *self.wh, fill_holes=1,
        )

        self.body_alpha = p_img.alpha.clamp(0.0, 1.0)
        bk = (self.body_alpha >= 0.72).float()[None, None]
        self.body_keep = (-F.max_pool2d(-bk, kernel_size=3, stride=1, padding=1))[0, 0] > 0.5
        sh_raw = (sh_img.alpha * (1.0 - sh_img.rgb.mean(-1)) * 0.56).clamp(0.0, 0.76)
        self.shadow_mask = F.avg_pool2d(sh_raw[None, None], kernel_size=7, stride=1, padding=3)[0, 0]

        vis = self.body_alpha > 0.01
        self.vis_ys, self.vis_xs = vis.nonzero(as_tuple=True)
        a_vis = self.body_alpha[vis].clamp(min=0.05)[:, None]
        self.g_xyz = (p_img.rgb[vis] / a_vis).clamp(0.0, 1.0) * xyz_span + xyz_min
        self.g_n = F.normalize((n_img.rgb[vis] / a_vis).clamp(0.0, 1.0) * 2.0 - 1.0, dim=-1)
        self.g_mat = mat_map[vis]
        self.g_v = F.normalize(self.g_xyz - self.eye, dim=-1)
        self.g_r = self.g_v - 2.0 * (self.g_v * self.g_n).sum(-1, keepdim=True) * self.g_n
        self.g_r_unit = F.normalize(self.g_r, dim=-1)
        cos = (-(self.g_v * self.g_n).sum(-1)).clamp(0.0, 1.0)
        self.g_up = self.g_n[:, 2:3] * 0.5 + 0.5
        self.g_k = (self.g_r[:, 2:3] / 0.08).clamp(-1.0, 1.0)
        self.g_f_paint = (0.05 + 0.95 * (1.0 - cos) ** 5)[:, None]
        self.g_f_glass = (0.06 + 0.94 * (1.0 - cos) ** 5)[:, None]
        sun_dir = F.normalize(torch.tensor([0.35, 0.3, 0.88], device=self.device), dim=0)
        self.g_sun = (self.g_n @ sun_dir).clamp(min=0.0)[:, None]
        self.g_paint = self.car.paint
        self.g_is_paint = (self.g_mat == PAINT)[:, None]
        self.g_is_glass = (self.g_mat == GLASS)[:, None]
        self.g_is_tail = (self.g_mat == TAIL)[:, None]
        self.g_is_trim = (self.g_mat == 6)[:, None]
        self.g_is_tyre = (self.g_mat == 2)[:, None]
        self.g_is_rim = (self.g_mat == 3)[:, None]

        z_lo = float(xyz_min[2])
        y_span = max(float(xyz_span[1]), 1e-3)
        y_abs_norm = (self.g_xyz[:, 1].abs() / (0.5 * y_span)).clamp(0.0, 1.0)
        rear_face = self.g_n[:, 0] < -0.55
        diffuser = rear_face & (self.g_xyz[:, 2] < z_lo + 0.30)
        bumper_lip = rear_face & (self.g_xyz[:, 2] >= z_lo + 0.30) & (self.g_xyz[:, 2] < z_lo + 0.36)
        self.g_ao = torch.ones((len(self.g_xyz), 1), device=self.device, dtype=torch.float32)
        self.g_ao = torch.where(diffuser[:, None], self.g_ao * 0.28, self.g_ao)
        self.g_ao = torch.where(bumper_lip[:, None], self.g_ao * 0.78, self.g_ao)
        self.g_tail_grad = (0.86 + 0.16 * (1.0 - y_abs_norm.pow(2)))[:, None]
        self.car_buf = torch.zeros((3, self.wh[1], self.wh[0]), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def render_rgb_and_composite(self, chase_rgb_f: torch.Tensor, coverage: torch.Tensor, rgb_7: torch.Tensor):
        ground_rgb = self.sky.update(rgb_7)
        sky_avg = self.sky.filled[:self.sky.h // 2].reshape(-1, 3).mean(0).clamp(min=0.48, max=0.90)
        sky_d = sky_avg.mean() + (sky_avg - sky_avg.mean()) * self.car.sky_tint
        irr = self.car.light * (sky_d * self.g_up + ground_rgb * (1.0 - self.g_up) * 0.92)
        horizon = sky_avg * 0.80 + ground_rgb * 0.20
        env_up = self.sky.lookup(self.g_r_unit, sky_avg)
        env = torch.where(
            self.g_k > 0,
            horizon * (1.0 - self.g_k) + env_up * self.g_k,
            horizon * (1.0 + self.g_k) + ground_rgb * (-self.g_k),
        )

        pd = self.g_paint * irr * (0.76 + 0.36 * self.g_sun)
        paint = (pd * (1.0 - self.g_f_paint * 0.76) + env * (0.16 + self.g_f_paint * 0.76)) * self.g_ao
        glass = torch.tensor([0.022, 0.028, 0.036], device=self.device) + env * (0.18 + 0.74 * self.g_f_glass)
        trim = torch.tensor([0.030, 0.031, 0.034], device=self.device) * irr * 1.8 + env * 0.06
        tyre = torch.tensor([0.035, 0.035, 0.038], device=self.device) * irr * 1.5
        rim = torch.tensor([0.34, 0.35, 0.37], device=self.device) * irr + env * 0.45
        tail = torch.tensor([0.58, 0.055, 0.045], device=self.device) * self.g_tail_grad + env * 0.08
        head = torch.tensor([0.92, 0.93, 0.95], device=self.device)

        rgb = torch.where(
            self.g_is_paint, paint,
            torch.where(
                self.g_is_glass, glass,
                torch.where(
                    self.g_is_trim, trim,
                    torch.where(
                        self.g_is_tyre, tyre,
                        torch.where(self.g_is_rim, rim, torch.where(self.g_is_tail, tail, head)),
                    ),
                ),
            ),
        )
        rgb = (rgb / (1.0 + 0.14 * rgb)).clamp_(0.0, 1.0)

        self.car_buf.zero_()
        self.car_buf[:, self.vis_ys, self.vis_xs] = rgb.T

        eff_shadow = self.shadow_mask * coverage.float()
        out = chase_rgb_f * (1.0 - eff_shadow[None])
        a = self.body_alpha[None]
        out = out * (1.0 - a) + self.car_buf * a
        out_u8 = (out.clamp(0.0, 1.0) * 255.0).round().byte().permute(1, 2, 0).contiguous()
        keep = coverage | self.body_keep
        return out_u8, keep, self.car_buf
