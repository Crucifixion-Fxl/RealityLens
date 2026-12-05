"""Real-photo training pairs for the real-look VACE ("time-shifted front camera").

For a 17-frame clip of real CAM_FRONT photos at times t_i, build cleaned DrivingForward-SF splats from the six cameras
at s_i = t_i + delta (the car has driven 4-8 m further) and render them from where CAM_FRONT was at t_i. A camera a
few metres behind the car looking forward is close to the chase camera, and the photo it took is a real answer.
Moving road users (devkit boxes interpolated to t_i and s_i) are marked so the loss can ignore them.

Run with ext/DrivingForward/.venv/bin/python, PYTHONPATH=scripts_realook:scripts:. .
Writes runs/realook/pairs/<scene>_<clip>.npz: control rgb/alpha, target rgb, moving mask (all 17 x 288 x 512).
"""
import argparse
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch

import ffgs_chase as f
from mrv.nusc import CAMS, ego_to_world, sensor_to_world

FRAMES = 17
W, H = 512, 288
HELD_OUT = Path("data/temporal_lists.json")
MAX_SYNC_S = .06
MIN_SHIFT_US = 1.6e6
LENS_M = 1.0


def series(nusc, scene_record, channel):
    sample = nusc.get("sample", scene_record["first_sample_token"])
    sd = nusc.get("sample_data", sample["data"][channel])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    out = []
    while True:
        out.append(sd)
        if not sd["next"]:
            return out
        sd = nusc.get("sample_data", sd["next"])


def nearest(frames, stamps, t):
    i = int(np.clip(np.searchsorted(stamps, t), 1, len(stamps) - 1))
    i = i - 1 if abs(stamps[i - 1] - t) <= abs(stamps[i] - t) else i
    return frames[i], abs(stamps[i] - t) / 1e6


def moving_mask(nusc, sd_target, sd_times, world_to_camera, k):
    mask = np.zeros((H, W), np.uint8)
    for sd in sd_times:
        for box in nusc.get_boxes(sd["token"]):
            name = box.name
            if not name.startswith(("vehicle.", "human.", "cycle")):
                continue
            speed = np.linalg.norm(nusc.box_velocity(box.token)[:2])
            if not (speed > .2 or np.isnan(speed)):  # unknown speed counts as moving (Astra review)
                continue
            corners = box.corners().T
            xyz = corners @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
            # Clip the box to the near plane before projecting (a box beside the camera must not explode).
            near = .1
            points = [xyz[i] for i in range(8) if xyz[i, 2] > near]
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
                if (xyz[a, 2] > near) != (xyz[b, 2] > near):
                    points.append(xyz[a] + (near - xyz[a, 2]) / (xyz[b, 2] - xyz[a, 2]) * (xyz[b] - xyz[a]))
            if len(points) < 3:
                continue
            uv = np.asarray(points) @ k.T
            uv = uv[:, :2] / uv[:, 2:3]
            uv = np.clip(uv, -4 * W, 5 * W)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
    return cv2.dilate(mask, np.ones((33, 33), np.uint8)) > 0


@torch.inference_mode()
def main(a):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    lists = json.loads(HELD_OUT.read_text())
    held = set().union(*(lists[k] for k in ("dev", "decision", "final", "dev_features")))
    scenes = sorted(set(create_splits_scenes()["train"]) - held)[a.shard::a.shards]
    model = f.SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True)
    model.chase_culls = False  # target views use their own lens clearance below
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    by_name = {s["name"]: s for s in nusc.scene}
    a.out.mkdir(parents=True, exist_ok=True)
    written = 0
    for scene in scenes:
        rng = random.Random(f"{a.seed}:{scene}")  # per scene, so restarts make the same choices
        record = by_name[scene]
        cams = {cam: series(nusc, record, cam) for cam in CAMS}
        stamps = {cam: np.array([sd["timestamp"] for sd in cams[cam]]) for cam in CAMS}
        front = cams["CAM_FRONT"]
        position = np.array([nusc.get("ego_pose", sd["ego_pose_token"])["translation"][:2] for sd in front])
        starts = list(range(0, len(front) - FRAMES, 30))
        rng.shuffle(starts)
        clips = 0
        for start in starts:
            if clips >= a.clips_per_scene:
                break
            path = a.out / f"{scene}_{start:03d}.npz"
            if path.exists():
                clips += 1
                continue
            middle = start + FRAMES // 2
            distance = random.Random(f"{a.seed}:{scene}:{start}").uniform(4.0, 8.0)
            travelled = np.linalg.norm(position[middle:] - position[middle], axis=1)
            ahead = np.flatnonzero(travelled >= distance)
            if not len(ahead):
                continue
            delta = stamps["CAM_FRONT"][middle + ahead[0]] - stamps["CAM_FRONT"][middle]
            if delta > 3e6:  # slower than ~1.5 m/s: the view barely changes
                continue
            # A source rig must never contain a target photo of the same clip (the clip spans ~1.33 s).
            delta = max(delta, MIN_SHIFT_US)
            # Select every source rig up front: sync, exact baselines, and no target photo reused as a source.
            rigs = []
            for i in range(FRAMES):
                rig, gaps = zip(*(nearest(cams[cam], stamps[cam], front[start + i]["timestamp"] + delta) for cam in CAMS))
                rigs.append(rig if max(gaps) <= MAX_SYNC_S else None)
            if any(rig is None for rig in rigs):
                continue
            targets = {front[start + i]["token"] for i in range(FRAMES)}
            if targets & {rig[CAMS.index("CAM_FRONT")]["token"] for rig in rigs}:
                continue
            index = {sd["token"]: n for n, sd in enumerate(front)}
            baseline = [float(np.linalg.norm(position[index[rigs[i][CAMS.index("CAM_FRONT")]["token"]]] -
                                             position[start + i])) for i in range(FRAMES)]
            if not all(3.0 <= b <= 14.0 for b in baseline):
                continue
            started = time.perf_counter()
            rgb = np.zeros((FRAMES, H, W, 3), np.uint8)
            alpha = np.zeros((FRAMES, H, W), np.uint8)
            target = np.zeros((FRAMES, H, W, 3), np.uint8)
            moving = np.zeros((FRAMES, H, W), bool)
            chase_alpha = np.zeros((FRAMES, H, W), np.uint8)  # this drive's own chase-view holes

            ok = True
            for i in range(FRAMES):
                sd_t = front[start + i]
                rig = rigs[i]
                origin = np.linalg.inv(ego_to_world(nusc, rig[CAMS.index("CAM_FRONT")]))
                files = [sd["filename"] for sd in rig]
                intr = np.stack([np.asarray(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"])
                                 for sd in rig])
                c2e = np.stack([origin @ sensor_to_world(nusc, sd) for sd in rig])
                inputs = model.batch(a.dataroot, files, intr, c2e)
                fields, _ = model.predict(inputs)
                model.chase_culls = True  # the chase view's own lens and tail-corridor culls, as at deployment
                chase_alpha[i] = f.u8(model.coverage(model.cull(fields), model.chase, f.CHASE_WH)).numpy()
                model.chase_culls = False
                # Target camera: CAM_FRONT where it was at t_i, in the ego frame at s_i.
                cam_to_ego = origin @ sensor_to_world(nusc, sd_t)
                eye = cam_to_ego[:3, 3]
                xyz = fields[0]
                lens = (xyz - torch.as_tensor(eye, dtype=xyz.dtype, device=xyz.device)).norm(dim=-1) < LENS_M
                fields = tuple(field[~lens] for field in fields)
                k = np.asarray(nusc.get("calibrated_sensor", sd_t["calibrated_sensor_token"])["camera_intrinsic"], float)
                with Image.open(a.dataroot / sd_t["filename"]) as photo:
                    scale = W / photo.width
                    target[i] = np.asarray(photo.convert("RGB").resize((W, H), Image.Resampling.LANCZOS))
                k[:2] *= scale
                view = model.target(k, np.linalg.inv(cam_to_ego), eye, (W, H))
                image = model.render(fields, view, (W, H))
                cover = model.coverage(fields, view, (W, H))
                rgb[i] = f.u8(f.unpremultiply(image, cover)).permute(1, 2, 0).numpy()
                alpha[i] = f.u8(cover).numpy()
                world_to_camera = np.linalg.inv(sensor_to_world(nusc, sd_t))
                moving[i] = moving_mask(nusc, sd_t, (sd_t, rig[CAMS.index("CAM_FRONT")]), world_to_camera, k)
            if not ok:
                continue
            np.savez_compressed(path.with_suffix(".partial.npz"), rgb=rgb, alpha=alpha, target=target, moving=moving,
                                chase_alpha=chase_alpha,
                                meta=json.dumps(dict(scene=scene, start=start, distance_m=distance, delta_s=delta / 1e6,
                                                     baseline_m=baseline)))
            path.with_suffix(".partial.npz").replace(path)
            clips += 1
            written += 1
            print(f"PAIR {path.name} d={distance:.1f}m delta={delta / 1e6:.2f}s cover={alpha.mean() / 255:.2f} "
                  f"moving={moving.mean():.2f} {time.perf_counter() - started:.1f}s", flush=True)
    print(f"DONE shard {a.shard}/{a.shards} wrote {written}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=f.ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=f.ROOT / "data/nuscenes_full")
    p.add_argument("--out", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--clips-per-scene", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
