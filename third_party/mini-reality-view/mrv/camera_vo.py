"""Causal metric ground-plane odometry from calibrated, possibly asynchronous cameras.

Motion is the current ego origin in the previous ego frame (x forward, y left,
yaw counterclockwise). Calibrations map camera coordinates into a z=0 road frame.
Pass dynamic masks as True at excluded pixels. Failed steps return no motion.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)


def advance(pose, motion):
    return np.r_[pose[:2] + rotation(pose[2]) @ motion[:2], pose[2] + motion[2]]


@dataclass(frozen=True)
class Camera:
    intrinsic: np.ndarray
    camera_to_ego: np.ndarray

    def ground(self, pixels):
        k = self.intrinsic
        ray = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.solve(k.T, self.camera_to_ego[:3, :3].T)
        center = self.camera_to_ego[:3, 3]
        depth = -center[2] / np.minimum(ray[:, 2], -1e-8)
        xy = center[:2] + depth[:, None] * ray[:, :2]
        distance = np.linalg.norm(xy, axis=1)
        return xy, (ray[:, 2] < -.055) & (distance >= 3) & (distance <= 24)

    def project(self, ego):
        points = (ego - self.camera_to_ego[:3, 3]) @ self.camera_to_ego[:3, :3]
        uv = points @ self.intrinsic.T
        return uv[:, :2] / np.maximum(uv[:, 2:], .2), points[:, 2]


@dataclass(frozen=True)
class Exposure:
    gray: np.ndarray
    timestamp_us: int
    dynamic: np.ndarray


def tracks(previous, current, camera, roi):
    points = cv2.goodFeaturesToTrack(previous.gray, 400, .014, 7,
                                    mask=(roi & ~previous.dynamic).astype(np.uint8))
    if points is None:
        return None
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous.gray, current.gray, points, None)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(current.gray, previous.gray, moved, None)
    consistent = (ok & ok_back).ravel().astype(bool) & (np.linalg.norm(back - points, axis=2).ravel() < .8)
    first, second = points[consistent, 0], moved[consistent, 0]
    h, w = current.gray.shape
    x, y = np.rint(second).astype(int).T
    inside = (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
    inside[inside] &= ~current.dynamic[y[inside], x[inside]]
    first, second = first[inside], second[inside]
    src, src_ok = camera.ground(first)
    dst, dst_ok = camera.ground(second)
    valid = src_ok & dst_ok
    return src[valid], dst[valid], second[valid]


def fit_motion(src, dst, ratio, camera_ids, pixels, cameras):
    """Fit current-to-previous SE(2), adjusting each track for its exposure interval."""
    from scipy.optimize import least_squares

    stats = {"tracks": len(src), "inliers": 0, "cameras": 0, "spread_m": None, "rms_px": None}
    if len(src) < 25:
        return None, dict(stats, gate="tracks")
    normal_dst = src + (dst - src) / ratio[:, None]
    seed, support = cv2.estimateAffinePartial2D(normal_dst, src, ransacReprojThreshold=.24)
    if seed is None:
        return None, dict(stats, gate="ransac")
    initial = np.r_[seed[:, 2], np.arctan2(seed[1, 0], seed[0, 0])]
    scale = np.linalg.norm(seed[:, 0])
    if not .85 <= scale <= 1.15:
        return None, dict(stats, gate="scale")

    def residual(motion):
        # Constant body twist over a pair; use the exact SE(2) interpolation.
        denom = np.sinc(motion[2] / (2 * np.pi))
        angle = ratio * motion[2]
        trans = (rotation((angle - motion[2]) / 2) @ motion[:2]) * (
            ratio * np.sinc(angle / (2 * np.pi)) / denom)[:, None]
        expected = (rotation(-angle) @ (src - trans)[..., None])[..., 0]
        return expected - dst

    inliers = support.ravel().astype(bool)
    motion = initial
    for _ in range(2):
        motion = least_squares(lambda m: residual(m)[inliers].ravel(), motion,
                               loss="soft_l1", f_scale=.08, max_nfev=12).x
        error = residual(motion)
        reproj = np.full(len(src), np.inf)
        for idx, camera in enumerate(cameras):
            mask = camera_ids == idx
            uv, depth = camera.project(np.c_[dst[mask] + error[mask], np.zeros(mask.sum())])
            reproj[mask] = np.where(depth > .2, np.linalg.norm(uv - pixels[mask], axis=1), np.inf)
        inliers = (np.linalg.norm(error, axis=1) < .24) & (reproj < 3.5)
        count = int(inliers.sum())
        stats["inliers"] = count
        if count < max(25, .35 * len(src)):
            return None, dict(stats, gate="inliers")
    stats["cameras"] = len(np.unique(camera_ids[inliers]))
    stats["spread_m"] = float(max(0., np.linalg.eigvalsh(np.cov(src[inliers].T))[0]) ** .5)
    stats["rms_px"] = float(np.sqrt(np.mean(reproj[inliers] ** 2)))
    if stats["cameras"] < 2 or stats["spread_m"] < .8:
        return None, dict(stats, gate="spread")
    if stats["rms_px"] > 2.5:
        return None, dict(stats, gate="reprojection")
    if np.linalg.norm(motion[:2]) > 4 or abs(motion[2]) > .20:
        return None, dict(stats, gate="speed")
    return motion, dict(stats, gate="ok")


class CameraOdometry:
    def __init__(self, cameras):
        self.cameras = cameras
        self.reset()

    def reset(self):
        self.previous = None
        self.timestamp_us = None
        self.roi = {}

    def update(self, timestamp_us, exposures):
        if len(exposures) != len(self.cameras):
            raise ValueError("Each calibrated camera needs one exposure")
        previous, last = self.previous, self.timestamp_us
        self.previous, self.timestamp_us = exposures, timestamp_us
        if previous is None:
            return None, {"gate": "start"}
        dt = timestamp_us - last
        if not 80_000 <= dt <= 120_000:
            return None, {"gate": "timestamp"}
        pairs = []
        for index, camera in enumerate(self.cameras):
            old, new = previous[index], exposures[index]
            exposure_dt = new.timestamp_us - old.timestamp_us
            if not 0 < exposure_dt <= 200_000:
                continue
            if index not in self.roi:
                y, x = np.indices(new.gray.shape)
                _, ground = camera.ground(np.c_[x.ravel(), y.ravel()])
                roi = ground.reshape(new.gray.shape)
                roi[:2] = roi[-2:] = False
                roi[:, :2] = roi[:, -2:] = False
                self.roi[index] = roi
            pair = tracks(old, new, camera, self.roi[index])
            if pair is not None and len(pair[0]):
                pairs.append((*pair, np.full(len(pair[0]), exposure_dt / dt),
                              np.full(len(pair[0]), index)))
        if not pairs:
            return None, {"gate": "tracks", "tracks": 0}
        src, dst, pixels, ratio, camera_ids = map(np.concatenate, zip(*pairs))
        return fit_motion(src, dst, ratio, camera_ids, pixels, self.cameras)
