"""Render 17-frame AV2 real-photo training pairs for the mini-reality-view VACE adapter."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image
import torch

import frontend
from ffgs_chase import u8, unpremultiply
from rv.data.av2_log import AV2Log
from rv.geometry.se3 import quat_to_rot, se3_inv, transform_points
from rv.data.categories import DYNAMIC_CATEGORIES


SIZE = (512, 288)
FRAMES = 17
FRONT = frontend.CAMERAS[0]
# Binary vertex index uses x, y, z signs as bits. Edges flip exactly one bit.
SIGNS = np.array([[1 if i & b else -1 for b in (4, 2, 1)] for i in range(8)])
EDGES = [(i, i ^ b) for i in range(8) for b in (4, 2, 1) if not i & b]


def target_geometry(calib):
    """Center-crop the undistorted portrait frame and map its intrinsics to the training grid."""
    width, height = SIZE
    scale = max(width / calib.width, height / calib.height)
    crop_width, crop_height = round(width / scale), round(height / scale)
    left, top = (calib.width - crop_width) // 2, (calib.height - crop_height) // 2
    k = calib.K.copy()
    k[0, 2] -= left
    k[1, 2] -= top
    k[0] *= width / crop_width
    k[1] *= height / crop_height
    return k, (left, top, left + crop_width, top + crop_height)


def moving_tracks(log):
    """City-frame cuboids and horizontal speeds. A one-second velocity window reduces box jitter."""
    ann = log.annotations
    if ann is None:
        raise ValueError(f"{log.log_id} is missing annotations.feather")
    tracks = []
    city_from_ego = {int(t): log.ego_poses.interp(t) for t in ann.timestamp_ns.unique()}
    for _, group in ann[ann.category.isin(DYNAMIC_CATEGORIES)].groupby("track_uuid", sort=False):
        group = group.sort_values("timestamp_ns")
        times = group.timestamp_ns.to_numpy()
        ego = np.stack([city_from_ego[t] for t in times])
        rotation = ego[:, :3, :3] @ quat_to_rot(group[["qw", "qx", "qy", "qz"]].to_numpy())
        centers = (ego[:, :3, :3] @ group[["tx_m", "ty_m", "tz_m"]].to_numpy()[..., None])[..., 0] + ego[:, :3, 3]
        half = 0.5 * group[["length_m", "width_m", "height_m"]].to_numpy()
        corners = (half[:, None] * SIGNS) @ rotation.transpose(0, 2, 1) + centers[:, None]
        left = times.searchsorted(times - 500_000_000)
        right = times.searchsorted(times + 500_000_000, side="right") - 1
        duration = (times[right] - times[left]) * 1e-9
        moving = (duration == 0) | (np.linalg.norm(centers[right, :2] - centers[left, :2], axis=1) > 0.2 * duration)
        if moving.any():
            tracks.append((times, corners, moving))
    return tracks


def project_box(mask, corners, k):
    near = 0.1
    visible = corners[:, 2] >= near
    if not visible.any():
        return
    points = list(corners[visible])
    for a, b in EDGES:
        if visible[a] != visible[b]:
            edge = corners[b] - corners[a]
            points.append(corners[a] + edge * ((near - corners[a, 2]) / edge[2]))
    pixel = np.asarray(points) @ k.T
    uv = np.rint(pixel[:, :2] / pixel[:, 2, None]).clip(-1e6, 1e6).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(uv), 1)


def moving_mask(tracks, camera_from_city, k, exposures):
    mask = np.zeros(SIZE[::-1], np.uint8)
    for times, corners, moving in tracks:
        for stamp in exposures:
            hi = min(times.searchsorted(stamp), len(times) - 1)
            lo = max(0, hi - 1) if times[hi] >= stamp else hi
            if min(abs(stamp - times[lo]), abs(stamp - times[hi])) > 75_000_000:
                continue
            if not (moving[lo] or moving[hi]):
                continue
            # Interpolate adjacent sweeps. At track boundaries take the nearest available box.
            if hi == lo or times[hi] - times[lo] > 150_000_000:
                box = corners[lo if abs(stamp - times[lo]) < abs(stamp - times[hi]) else hi]
            else:
                blend = np.clip((stamp - times[lo]) / (times[hi] - times[lo]), 0, 1)
                box = (1 - blend) * corners[lo] + blend * corners[hi]
            project_box(mask, transform_points(camera_from_city, box), k)
    return cv2.dilate(mask, np.ones((33, 33), np.uint8)).astype(bool)


def validate_pair(log, pair):
    target = np.asarray(pair["target_ns"], dtype=np.int64)
    source = np.asarray(pair["source_ns"], dtype=np.int64)
    rigs = np.asarray(pair["source_exposures_ns"], dtype=np.int64)
    if target.shape != (FRAMES,) or source.shape != target.shape or rigs.shape != (FRAMES, len(frontend.CAMERAS)):
        raise ValueError("Expected 17 target exposures and 17 seven-camera source rigs")
    if (np.diff(target) <= 0).any() or (np.diff(rigs, axis=0) <= 0).any() or not np.array_equal(rigs[:, 0], source):
        raise ValueError("Time series is unordered or source front timestamps disagree")
    if target[-1] >= source[0] or np.max(np.abs(rigs - source[:, None])) > 60_000_000:
        raise ValueError("Overlapping target/source front windows or unsynchronized rig")
    baseline = [float(np.linalg.norm(log.ego_poses.interp(t)[:2, 3] - log.ego_poses.interp(s)[:2, 3]))
                for t, s in zip(target, source)]
    if not all(3.0 <= b <= 14.0 for b in baseline):
        raise ValueError(f"Time-shifted view has out-of-range baselines: {baseline}")
    return target, source, rigs, baseline


def render_pair(log, pair, sf, batch, sizes, tracks):
    targets, sources, rigs, baseline = validate_pair(log, pair)
    k, crop = target_geometry(log.calib[FRONT])
    rgb = np.empty((FRAMES, *SIZE[::-1], 3), np.uint8)
    target = np.empty_like(rgb)
    alpha = np.empty(rgb.shape[:-1], np.uint8)
    chase_alpha = np.empty_like(alpha)
    moving = np.empty_like(alpha, dtype=bool)
    for i, (t, s, rig) in enumerate(zip(targets, sources, rigs)):
        source_from_city = se3_inv(log.ego_poses.interp(s))
        images, extrinsics = [], []
        for camera, stamp, size in zip(frontend.CAMERAS, rig, sizes):
            with Image.open(log.image_path(camera, stamp)) as image:
                if image.size != size:
                    raise ValueError(f"{camera}/{stamp}: size differs from calibration")
                images.append(np.asarray(image.convert("RGB").resize(frontend.SOURCE, Image.Resampling.LANCZOS)))
            extrinsics.append(source_from_city @ log.ego_poses.interp(stamp) @ log.calib[camera].T_ego_cam)
        extr = torch.as_tensor(np.stack(extrinsics), dtype=torch.float32, device="cuda")[None]
        colors = torch.from_numpy(np.stack(images)).cuda()[None].permute(0, 1, 4, 2, 3).contiguous().float() / 255
        batch["color", 0, 0] = batch["color_aug", 0, 0] = colors
        batch["extrinsics"], batch["extrinsics_inv"] = extr, torch.linalg.inv(extr)
        sf.chase_culls = False
        fields, _ = sf.predict(batch)
        sf.chase_culls = True
        chase_alpha[i] = u8(sf.coverage(sf.cull(fields), sf.chase, SIZE)).numpy()
        city_from_camera = log.ego_poses.interp(t) @ log.calib[FRONT].T_ego_cam
        source_from_camera = source_from_city @ city_from_camera
        eye = source_from_camera[:3, 3]
        xyz = fields[0]
        keep = (xyz - torch.as_tensor(eye, dtype=xyz.dtype, device=xyz.device)).norm(dim=1) >= 1.0
        fields = tuple(field[keep] for field in fields)
        view = sf.target(k, se3_inv(source_from_camera), eye, SIZE)
        cover = sf.coverage(fields, view, SIZE)
        image = sf.render(fields, view, SIZE)
        if not torch.isfinite(cover).all() or not torch.isfinite(image).all():
            raise ValueError(f"Non-finite renderer output for {log.log_id}/{s}")
        rgb[i] = u8(unpremultiply(image, cover)).permute(1, 2, 0).numpy()
        alpha[i] = u8(cover).numpy()
        with Image.open(log.image_path(FRONT, t)) as photo:
            target[i] = np.asarray(photo.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS, box=crop))
        moving[i] = moving_mask(tracks, se3_inv(city_from_camera), k, (t, s))
    meta = dict(pair, log_id=log.log_id, scene=log.log_id, cameras=frontend.CAMERAS, target_crop=crop,
                target_intrinsics=k.tolist(), baseline_m=baseline)
    return dict(rgb=rgb, alpha=alpha, target=target, moving=moving, chase_alpha=chase_alpha, meta=json.dumps(meta))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="default: LOG/pairs.json, otherwise select from local images")
    parser.add_argument("--clips", type=int, default=3)
    args = parser.parse_args()
    if args.clips < 1:
        parser.error("--clips must be positive")
    render_log(args.log, args.out, args.clips, args.manifest)


@torch.inference_mode()
def render_log(log_dir, out, clips, manifest_path=None, sf=None):
    log = AV2Log(log_dir, cameras=frontend.CAMERAS)
    manifest = manifest_path or log_dir / "pairs.json"
    if manifest_path or manifest.exists():
        pairs = json.loads(manifest.read_text())
    else:
        from stage_av2_train import select_pairs
        pairs = select_pairs(log.cam_ts, log.ego_poses.ts, log.ego_poses.t[:, :2], clips)
    if not pairs:
        raise ValueError(f"No disjoint 17-frame pairs for {log.log_id}")
    out.mkdir(parents=True, exist_ok=True)
    if sf is None:
        sf = frontend.load_frontend(wh=SIZE)
    batch, sizes = frontend.calibration(sf, log_dir / "calibration")
    tracks = moving_tracks(log)
    for pair in pairs[:clips]:
        path = out / f"{log.log_id}_{pair['target_ns'][0]}.npz"
        if path.is_file():
            print(f"Cached {path}", flush=True)
            continue
        arrays = render_pair(log, pair, sf, batch, sizes, tracks)
        with NamedTemporaryFile(dir=out, suffix=".partial", delete=False) as handle:
            temp = Path(handle.name)
            try:
                np.savez_compressed(handle, **arrays)
                handle.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        print(f"PAIR {path} coverage={(arrays['alpha'] >= 26).mean():.3f} moving={arrays['moving'].mean():.3f}",
              flush=True)


if __name__ == "__main__":
    main()
