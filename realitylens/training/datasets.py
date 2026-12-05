"""Datasets for native 832x480 HD codec training, SR-832 PatchGAN training, and 2-step 45-block distillation."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from realitylens.engine.codec import fold_mask
from realitylens.engine.weights import chunk_ticks


class HD832CodecDataset(Dataset):
    """Native 832x480 teacher + real-HD camera dataset for encoder alignment & decoder training."""

    def __init__(self, files: list[Path]):
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        d = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        ctrl_rgb = torch.from_numpy(d["ctrl_rgb"]).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0)
        hole = torch.from_numpy(~d["ctrl_cov"])[None]
        ctrl_rgb.masked_fill_(hole, 0.0)
        z_keep = d["ctx_off"][0, :16].permute(1, 0, 2, 3).float()
        z_zero = d["ctx_off"][0, 16:32].permute(1, 0, 2, 3).float()
        z_teach = d["x0_teacher"][0].permute(1, 0, 2, 3).float()
        rgb_teach = torch.from_numpy(d["rgb_teacher"]).permute(0, 3, 1, 2).float().div_(255.0)
        z_real = d["x0_real_hd"][0].permute(1, 0, 2, 3).float()
        rgb_real = torch.from_numpy(d["rgb_real_hd"]).permute(0, 3, 1, 2).float().div_(255.0)
        return ctrl_rgb, z_keep, z_zero, z_teach, rgb_teach, z_real, rgb_real


class SR832Dataset(Dataset):
    """Pairs 640x368 Official-VAE teacher/real latents with native 832x480 RGB targets."""

    def __init__(self, files: list[Path], cache640: Path):
        self.files = files
        self.cache640 = cache640

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        f = self.files[idx]
        d = torch.load(f, map_location="cpu", weights_only=False)
        c = torch.load(self.cache640 / f.parent.name / f.name, map_location="cpu", weights_only=False)
        z_t = c["z_teach_640"][0].permute(1, 0, 2, 3).float()
        z_r = c["z_real_640"][0].permute(1, 0, 2, 3).float()
        rgb_t = torch.from_numpy(d["rgb_teacher"]).permute(0, 3, 1, 2).float().div_(255.0)
        rgb_r = torch.from_numpy(d["rgb_real_hd"]).permute(0, 3, 1, 2).float().div_(255.0)
        return z_t, rgb_t, z_r, rgb_r


class HD832SR2StepDataset(Dataset):
    """End-to-end dataset pairing 640x368 chase controls with 640x368 teacher latents and native 832x480 RGB."""

    def __init__(self, files: list[Path], cache640: Path, lat_wh: tuple[int, int] = (640, 368)):
        self.files = files
        self.cache640 = cache640
        self.lat_wh = lat_wh

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        f = self.files[idx]
        d = torch.load(f, map_location="cpu", weights_only=False)
        c = torch.load(self.cache640 / f.parent.name / f.name, map_location="cpu", weights_only=False)

        c_rgb = np.stack([cv2.resize(im, self.lat_wh, interpolation=cv2.INTER_AREA) for im in d["ctrl_rgb"]], axis=0)
        c_cov = np.stack(
            [cv2.resize(m.astype(np.uint8), self.lat_wh, interpolation=cv2.INTER_NEAREST) > 0 for m in d["ctrl_cov"]],
            axis=0,
        )
        ctrl_rgb = torch.from_numpy(c_rgb).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0)
        hole = torch.from_numpy(~c_cov)[None]
        ctrl_rgb.masked_fill_(hole, 0.0)
        masks = [fold_mask(hole[0, chunk_ticks(k)[-1]].float())[:, 0] for k in range(5)]
        mask_f = torch.stack(masks, dim=0)

        z_teach = c["z_teach_640"][0].float()
        rgb_teach = torch.from_numpy(d["rgb_teacher"]).permute(0, 3, 1, 2).float().div_(255.0)
        rgb_real = torch.from_numpy(d["rgb_real_hd"]).permute(0, 3, 1, 2).float().div_(255.0)
        seed_id = int(d["seed_id"])
        return ctrl_rgb, mask_f, z_teach, rgb_teach, rgb_real, seed_id
