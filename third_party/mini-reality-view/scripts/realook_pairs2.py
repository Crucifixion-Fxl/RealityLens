"""pairs2: the full nuScenes harvest of real-photo pairs at native 832x480 (council/DATA-more-training.md, actions 1-2).

Same recipe as realook_pairs.py: a 17-frame clip of real photos from one camera at times t_i is the answer, and the
control is DrivingForward-SF splats from the six cameras at a shifted time s_i, rendered from where that camera was
at t_i. What changes:

- every non-overlapping 17-frame window of a drive (stride 17, no per-drive cap), not at most 3 windows 30 frames apart;
- CAM_BACK is a second answer camera. CAM_FRONT takes its rig LATER (s = t + delta: the car has driven 4-8 m on, so
  the answer camera is a few metres behind the rig in its own looking direction); CAM_BACK takes it EARLIER
  (s = t - delta: the car was 4-8 m further back, which is "ahead" of the rear camera). Same filters, same leak rule
  (no answer photo of the clip is in any of its source rigs), applied to the answer camera's own tokens;
- the control is rasterised natively at 832x480 with the answer camera's own intrinsics after the carft832 crop
  (1600x900 -> central 1560x900 -> x8/15), and the answer is that photo cropped and scaled the same way (LANCZOS):
  realook_carft.photo_box / scaled_intrinsic, re-implemented here and checked by self-test against it;
- a lidar trust map: the LIDAR_TOP sweep nearest each answer time, projected into the answer camera and compared with
  the splat depth. A splat pixel is "agreeing" when |d_splat - d_lidar| <= max(10 %, 0.5 m); the sparse verdicts are
  spread to a dense map over a beam-gap sized window. `trust` = share agreeing (uint8, x255), `trust_seen` = whether
  any lidar evidence (on a covered pixel) is nearby. Loss weight is left to the trainer (e.g. 1 where unseen);
- tags per clip (night / rain from the drive description, turn from the ego heading, dense traffic from the boxes in
  view), so hard cases can be over-sampled later;
- moving road users keep loss weight 0 (the `moving` mask, as before), but each clip stores, per frame, the moving
  instances' tokens and world boxes at t and at s plus the exact rig, answer camera and ego poses, so the moving-car
  rigid-box warp (scripts_mov/realook_mov.py) can plug in later without re-planning.

Stages (run with ext/DrivingForward/.venv/bin/python, PYTHONPATH=scripts_pairs2:scripts:.):
  self-test   geometry, window rule and trust-map checks (CPU)
  plan        every window of every eligible drive and both answer cameras, with the reason each rejected window
              fails, plus the legacy-rule diagnosis of drives that gave no clip (CPU)  -> OUT/plan.jsonl, rejects,
              diagnosis.json
  render      GPU: render the planned windows of shard K of N (or a --sample list)  -> OUT/clips/<scene>_<cam>_<start>.npz
  sample      choose the stratified 60-clip sample from the plan                    -> OUT/sample.txt
  sheet       contact sheets of rendered clips (target | 832 control | trust | tags)  -> OUT/sheet/*.jpg
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

FRAMES = 17
W, H = 832, 480
PHOTO_WH = (1600, 900)
HELD_OUT = Path("data/temporal_lists.json")
HELD_KEYS = ("dev", "decision", "final", "dev_features")
EVAL_DRIVES = ("scene-0234", "scene-0043", "scene-0396", "scene-0285", "scene-0468")  # must always be held out
CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]  # mrv.nusc
DIAGNOSTIC_ROOT = Path("runs/realook/live_cft2/check/pairs")
TARGETS = {"CAM_FRONT": +1, "CAM_BACK": -1}   # sign of s - t
SHORT = {"CAM_FRONT": "front", "CAM_BACK": "back"}
STRIDE = FRAMES                                # non-overlapping windows
MAX_SYNC_S = .06                               # == realook_pairs (legacy diagnosis)
# Allow the nearest exposure across a single dropped frame. Each camera uses its own ego pose;
# moving road users can still shift between exposures, so mask their source and target boxes.
PAIRS2_MAX_SYNC_S = .10
MIN_SHIFT_US = 1.6e6                           # == realook_pairs: leak rule (the clip spans 1.33 s)
MAX_SHIFT_US = 3e6                             # == realook_pairs: slower than ~1.5-2.7 m/s, the view barely changes
DISTANCE_M = (4.0, 8.0)                        # == realook_pairs
BASELINE_M = (3.0, 14.0)                       # == realook_pairs (per frame)
LENS_M = 1.0                                   # == realook_pairs
MOVING_SPEED = .2                              # == realook_pairs.moving_mask; NaN (unknown speed) counts as moving
MOVING_DILATE = 55                             # realook_pairs' 33 px at 512 x 5/3 (the 832 crop's linear scale)
# Lidar trust map
LIDAR_MAX_DT_S = .06                           # LIDAR_TOP runs at 20 Hz: the nearest sweep is <= 25 ms away
TRUST_REL, TRUST_ABS_M = .10, .5               # agree when |d_splat - d_lidar| <= max(10 %, 0.5 m)
TRUST_MIN_COVER = .5                           # only judge pixels the splats actually cover
TRUST_WINDOW = (9, 21)                         # (w, h) px: a 32-beam sweep leaves ~16 px rows between beams at 832x480
TRUST_MIN_POINTS = 2                           # lidar verdicts needed inside the window to call a pixel "seen"
ZBUF_BLOCK, ZBUF_SLACK = 3, 1.05               # drop lidar points > 5 % behind the nearest one in their 3x3 px block
LIDAR_MIN_Z, LIDAR_MAX_Z = .5, 80.0
DEPTH_NORM = 100.0                             # splat depth is rendered as a colour z / 100 (kept inside [0, 1])
EGO_HITS = dict(x=(-3.1, 4.4), y=1.7, z=2.5)   # == realook_carft.EGO_HITS: our own car's lidar returns
# Tags (raw numbers are stored too; thresholds are provisional, quartiles can be taken later)
TURN_DEG = 10.0                                # |heading change| over the clip's 1.33 s
DENSE_COUNT = 12                               # vehicles + people within DENSE_RANGE_M, centre in the answer view
DENSE_RANGE_M = 50.0
NIGHT_RE, RAIN_RE = re.compile(r"\bnight", re.I), re.compile(r"\brain", re.I)
ROAD_USERS = ("vehicle.", "human.", "cycle")   # == realook_pairs.moving_mask


# ------------------------------------------------------------------------------------------------------- pure helpers
def photo_box(width, height, wh=(W, H)):
    """== realook_carft.photo_box at MRV_CARFT_WH=832x480: central crop of aspect W/H, then uniform scale.
    1600x900 -> ((20, 0, 1580, 900), 8/15)."""
    w, h = wh
    if width * h >= height * w:
        cw = height * w / h
        return (float((width - cw) / 2), 0.0, float((width + cw) / 2), float(height)), w / cw
    ch = width * h / w
    return (0.0, float((height - ch) / 2), float(width), float((height + ch) / 2)), w / width


def scaled_intrinsic(k, width, height, wh=(W, H)):
    """== realook_carft.scaled_intrinsic: the camera matrix of the cropped, scaled frame (continuous pixels)."""
    (x0, y0, _, _), scale = photo_box(width, height, wh)
    k = np.asarray(k, float).copy()
    k[0, 2] -= x0
    k[1, 2] -= y0
    k[:2] *= scale
    return k


def nearest(stamps, t):
    """Index of the stamp nearest t and the gap in seconds (== realook_pairs.nearest, on indices)."""
    i = int(np.clip(np.searchsorted(stamps, t), 1, len(stamps) - 1))
    i = i - 1 if abs(stamps[i - 1] - t) <= abs(stamps[i] - t) else i
    return i, abs(stamps[i] - t) / 1e6


def yaw_of(rotation):
    from pyquaternion import Quaternion

    x = Quaternion(rotation).rotation_matrix[:, 0]
    return math.atan2(x[1], x[0])


def wrap_deg(radians):
    return abs((math.degrees(radians) + 180) % 360 - 180)


def window_rule(start, sign, stamps, positions, all_stamps, target_cam, distance, max_baseline=BASELINE_M[1],
                min_shift=MIN_SHIFT_US, max_sync=MAX_SYNC_S):
    """The pair rule for one window of the answer camera. stamps / positions: the answer camera's stream (us, ego xy);
    all_stamps: {cam: stamps}. -> (reason or None, info). info has delta_us (>0), rig indices per frame per camera,
    baselines. Reasons: no_distance (the car never gets distance m away within the drive), slow (> 3 s to get there),
    edge (a shifted time falls off the drive), sync (a camera has no frame within max_sync), leak, baseline_low / _high."""
    middle = start + FRAMES // 2
    if sign > 0:
        travelled = np.linalg.norm(positions[middle:] - positions[middle], axis=1)
    else:
        travelled = np.linalg.norm(positions[middle::-1] - positions[middle], axis=1)
    ahead = np.flatnonzero(travelled >= distance)
    info = dict(distance_m=distance)
    if not len(ahead):
        return "no_distance", info
    j = middle + sign * int(ahead[0])
    delta = abs(int(stamps[j]) - int(stamps[middle]))
    info["raw_delta_us"] = delta
    if delta > MAX_SHIFT_US:
        return "slow", info
    delta = max(delta, min_shift)
    info["delta_us"] = int(delta)
    rigs, worst = [], 0.0
    for i in range(FRAMES):
        want = int(stamps[start + i]) + sign * delta
        row = {}
        for cam in CAMS:
            s = all_stamps[cam]
            if want < s[0] - max_sync * 1e6 or want > s[-1] + max_sync * 1e6:
                return "edge", info
            k, gap = nearest(s, want)
            worst = max(worst, gap)
            if gap > max_sync:
                info.update(sync_cam=cam, sync_gap_s=round(gap, 3), sync_frame=i)
                return "sync", info
            row[cam] = k
        rigs.append(row)
    info["rigs"] = rigs
    info["worst_gap_s"] = round(worst, 4)
    targets = set(range(start, start + FRAMES))
    if targets & {row[target_cam] for row in rigs}:
        return "leak", info
    baseline = [float(np.linalg.norm(positions[rigs[i][target_cam]] - positions[start + i])) for i in range(FRAMES)]
    info["baseline_m"] = [round(b, 3) for b in baseline]
    if min(baseline) < BASELINE_M[0]:
        return "baseline_low", info
    if max(baseline) > max_baseline:
        return "baseline_high", info
    return None, info


def densify_trust(agree, disagree, window=TRUST_WINDOW, min_points=TRUST_MIN_POINTS):
    """Sparse per-pixel verdict counts [H,W] -> (trust share uint8 x255, seen bool) over a box window."""
    import cv2

    a = cv2.boxFilter(agree.astype(np.float32), -1, window, normalize=False, borderType=cv2.BORDER_CONSTANT)
    d = cv2.boxFilter(disagree.astype(np.float32), -1, window, normalize=False, borderType=cv2.BORDER_CONSTANT)
    support = a + d
    seen = support >= min_points - 1e-3
    share = np.where(seen, a / np.maximum(support, 1e-6), 0.0)
    return np.rint(share * 255).astype(np.uint8), seen


def lidar_verdicts(uv, z, splat_depth, cover, wh=(W, H)):
    """Lidar points in the answer camera (pixel uv [N,2], depth z [N]) against the splat depth / coverage maps [H,W].
    -> (agree count, disagree count, stats). A coarse z-buffer drops points seen through foreground gaps."""
    w, h = wh
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > LIDAR_MIN_Z) & (z < LIDAR_MAX_Z)
    u, v, z = u[ok], v[ok], z[ok]
    bw, bh = -(-w // ZBUF_BLOCK), -(-h // ZBUF_BLOCK)
    block = (v // ZBUF_BLOCK) * bw + u // ZBUF_BLOCK
    near = np.full(bw * bh, np.inf)
    np.minimum.at(near, block, z)
    front = z <= near[block] * ZBUF_SLACK
    u, v, z = u[front], v[front], z[front]
    covered = cover[v, u] >= TRUST_MIN_COVER
    u, v, z = u[covered], v[covered], z[covered]
    ds = splat_depth[v, u]
    good = np.abs(ds - z) <= np.maximum(TRUST_REL * z, TRUST_ABS_M)
    agree = np.zeros((h, w), np.int32)
    disagree = np.zeros((h, w), np.int32)
    np.add.at(agree, (v[good], u[good]), 1)
    np.add.at(disagree, (v[~good], u[~good]), 1)
    rel = np.abs(ds - z) / z
    stats = dict(points=int(len(z)), agree=int(good.sum()),
                 median_rel_err=float(np.median(rel)) if len(z) else None,
                 median_ratio=float(np.median(ds / z)) if len(z) else None)
    return agree, disagree, stats


def jsonable(value):
    """numpy scalars / arrays in metadata -> plain Python."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def clip_name(scene, cam, start):
    return f"{scene}_{SHORT[cam]}_{start:03d}"


# --------------------------------------------------------------------------------------------------- nuScenes helpers
def series(nusc, scene_record, channel):
    """== realook_pairs.series: the full stream (keyframes and sweeps) of one channel."""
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


def tf(rotation, translation):
    from pyquaternion import Quaternion

    out = np.eye(4)
    out[:3, :3] = Quaternion(rotation).rotation_matrix
    out[:3, 3] = translation
    return out


def ego_to_world(nusc, sd):
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return tf(pose["rotation"], pose["translation"])


def sensor_to_world(nusc, sd):
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return ego_to_world(nusc, sd) @ tf(cs["rotation"], cs["translation"])


def intrinsic(nusc, sd):
    return np.asarray(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"], float)


def held_out():
    lists = json.loads(HELD_OUT.read_text())
    held = set().union(*(lists[k] for k in HELD_KEYS))
    missing = set(EVAL_DRIVES) - held
    if missing:
        raise SystemExit(f"eval drives {sorted(missing)} are not in the held-out lists")
    return held


def eligible_scenes():
    from nuscenes.utils.splits import create_splits_scenes

    return sorted(set(create_splits_scenes()["train"]) - held_out())


def tags_of(description):
    return dict(night=bool(NIGHT_RE.search(description)), rain=bool(RAIN_RE.search(description)))


def box_record(nusc, box):
    speed = float(np.linalg.norm(nusc.box_velocity(box.token)[:2]))
    ann = nusc.get("sample_annotation", box.token)
    return dict(instance=ann["instance_token"], ann=box.token, name=box.name,
                speed=None if not math.isfinite(speed) else round(speed, 3),
                center=[round(float(x), 4) for x in box.center], wlh=[round(float(x), 4) for x in box.wlh],
                rotation=[float(x) for x in box.orientation.elements])


def is_moving(record):
    return record["speed"] is None or record["speed"] > MOVING_SPEED


def road_users(nusc, sd):
    return [(box, box_record(nusc, box)) for box in nusc.get_boxes(sd["token"]) if box.name.startswith(ROAD_USERS)]


def in_view_count(boxes, world_to_camera, k, max_range=DENSE_RANGE_M):
    n = 0
    for box, _ in boxes:
        c = world_to_camera[:3, :3] @ box.center + world_to_camera[:3, 3]
        if not 1.0 < c[2] or np.linalg.norm(c) > max_range:
            continue
        u, v = k[0, 0] * c[0] / c[2] + k[0, 2], k[1, 1] * c[1] / c[2] + k[1, 2]
        n += int(0 <= u < W and 0 <= v < H)
    return n


# ------------------------------------------------------------------------------------------------------------- plan
def legacy_windows(scene, cams, stamps, positions, seed=0, cap=3, stride=30):
    """realook_pairs.py's selection on one drive (CAM_FRONT, starts every 30, shuffled, at most 3), without rendering.
    -> (accepted starts, reasons Counter)."""
    starts = list(range(0, len(cams["CAM_FRONT"]) - FRAMES, stride))
    random.Random(f"{seed}:{scene}").shuffle(starts)
    got, reasons = [], Counter()
    for start in starts:
        if len(got) >= cap:
            break
        distance = random.Random(f"{seed}:{scene}:{start}").uniform(*DISTANCE_M)
        reason, _ = window_rule(start, +1, stamps["CAM_FRONT"], positions["CAM_FRONT"], stamps, "CAM_FRONT", distance)
        reasons[reason or "ok"] += 1
        if reason is None:
            got.append(start)
    return got, reasons


def plan(a):
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    by_name = {s["name"]: s for s in nusc.scene}
    scenes = EVAL_DRIVES if a.holdout_diagnostic else eligible_scenes()
    a.out.mkdir(parents=True, exist_ok=True)
    old, old_delta = defaultdict(int), []
    for path in (() if a.holdout_diagnostic else a.old_pairs.glob("scene-*.npz")):
        if not path.name.endswith(".partial.npz"):
            old[path.stem.rsplit("_", 1)[0]] += 1
            with np.load(path) as pair:
                old_delta.append(json.loads(str(pair["meta"]))["delta_s"])
    print(f"old pairs {len(old_delta)}: delta < 1.6 s in {sum(d < 1.6 - 1e-6 for d in old_delta)}", flush=True)
    windows, rejects, drives = [], [], {}
    started = time.time()
    for n, scene in enumerate(scenes):
        record = by_name[scene]
        tags = tags_of(record["description"])
        cams = {cam: series(nusc, record, cam) for cam in CAMS}
        stamps = {cam: np.array([sd["timestamp"] for sd in cams[cam]], np.int64) for cam in CAMS}
        poses = {cam: [nusc.get("ego_pose", sd["ego_pose_token"]) for sd in cams[cam]] for cam in TARGETS}
        positions = {cam: np.array([p["translation"][:2] for p in poses[cam]]) for cam in TARGETS}
        front_t = stamps["CAM_FRONT"]
        speed = np.linalg.norm(np.diff(positions["CAM_FRONT"], axis=0), axis=1) / np.maximum(np.diff(front_t) / 1e6, 1e-3)
        gaps = {cam: float(np.diff(stamps[cam]).max() / 1e6) for cam in CAMS}
        legacy, legacy_reasons = legacy_windows(scene, cams, stamps, positions)
        legacy_all, legacy_noclamp = Counter(), Counter()  # every 30-frame window, with / without the 1.6 s floor
        for start in range(0, len(cams["CAM_FRONT"]) - FRAMES, 30):
            distance = random.Random(f"0:{scene}:{start}").uniform(*DISTANCE_M)
            reason, info = window_rule(start, +1, front_t, positions["CAM_FRONT"], stamps, "CAM_FRONT", distance)
            legacy_all[reason or "ok"] += 1
            reason, _ = window_rule(start, +1, front_t, positions["CAM_FRONT"], stamps, "CAM_FRONT", distance,
                                    min_shift=0)
            legacy_noclamp[reason or "ok"] += 1
        drive = dict(scene=scene, description=record["description"], **tags, frames=len(cams["CAM_FRONT"]),
                     median_speed=float(np.median(speed)), p90_speed=float(np.percentile(speed, 90)),
                     max_frame_gap_s=gaps, old_clips=old.get(scene, 0), legacy_pred=len(legacy),
                     legacy_reasons=dict(legacy_reasons), legacy_all=dict(legacy_all),
                     legacy_noclamp=dict(legacy_noclamp), new=Counter())
        for cam, sign in TARGETS.items():
            stream = cams[cam]
            for start in range(0, len(stream) - FRAMES + 1, a.stride):
                distance = random.Random(f"{a.seed}:{scene}:{cam}:{start}").uniform(*DISTANCE_M)
                reason, info = window_rule(start, sign, stamps[cam], positions[cam], stamps, cam, distance,
                                           max_baseline=a.max_baseline, max_sync=a.max_sync)
                drive["new"][f"{SHORT[cam]}:{reason or 'ok'}"] += 1
                if reason:
                    rejects.append(dict(scene=scene, cam=cam, start=start, reason=reason,
                                        **{k: v for k, v in info.items() if k != "rigs"}))
                    continue
                mid = start + FRAMES // 2
                yaws = [yaw_of(poses[cam][start + i]["rotation"]) for i in (0, FRAMES - 1)]
                sd_mid = stream[mid]
                k = scaled_intrinsic(intrinsic(nusc, sd_mid), *PHOTO_WH)
                dense = in_view_count(road_users(nusc, sd_mid), np.linalg.inv(sensor_to_world(nusc, sd_mid)), k)
                speed_mid = float(np.median(speed[max(0, mid - 8):mid + 8])) if cam == "CAM_FRONT" else None
                turn = wrap_deg(yaws[1] - yaws[0])
                windows.append(dict(
                    clip=clip_name(scene, cam, start), scene=scene, cam=cam, start=start, sign=sign,
                    distance_m=round(distance, 3), delta_us=info["delta_us"], raw_delta_us=info["raw_delta_us"],
                    baseline_m=info["baseline_m"], worst_gap_s=info["worst_gap_s"], max_sync_s=a.max_sync,
                    targets=[stream[start + i]["token"] for i in range(FRAMES)],
                    rigs=[{c: cams[c][row[c]]["token"] for c in CAMS} for row in info["rigs"]],
                    tags=dict(tags, turn=turn >= TURN_DEG, dense=dense >= DENSE_COUNT),
                    turn_deg=round(turn, 2), dense_count=dense, speed_mps=speed_mid))
        drive["new"] = dict(drive["new"])
        drives[scene] = drive
        if n % 50 == 0:
            print(f"plan {n}/{len(scenes)} {scene} windows={len(windows)} {time.time() - started:.0f}s", flush=True)

    if a.holdout_diagnostic:
        # Prefer front-facing views and preserve the declared drive order.
        first_by_drive = {}
        for window in windows:
            first_by_drive.setdefault(window["scene"], window)
        windows = list(first_by_drive.values())[:2]
        if len(windows) != 2:
            raise RuntimeError("need two held-out windows that pass the pairs2 alignment checks")
    with open(a.out / "plan.jsonl", "w") as fh:
        for w in windows:
            fh.write(json.dumps(w, default=jsonable) + "\n")
    with open(a.out / "rejects.jsonl", "w") as fh:
        for r in rejects:
            fh.write(json.dumps(r, default=jsonable) + "\n")
    (a.out / "drives.json").write_text(json.dumps(drives, indent=1, default=jsonable) + "\n")
    summary = summarise(windows, rejects, drives)
    summary["old_pairs_delta_below_1p6"] = sum(d < 1.6 - 1e-6 for d in old_delta)
    (a.out / "diagnosis.json").write_text(json.dumps(summary, indent=2, default=jsonable) + "\n")
    print(json.dumps(summary, indent=2, default=jsonable), flush=True)


def summarise(windows, rejects, drives):
    still = {s for s, d in drives.items() if d["median_speed"] < 0.5}
    empty = {s for s, d in drives.items() if d["old_clips"] == 0}
    movable_empty = sorted(empty - still)
    by_reason = Counter()
    for s in movable_empty:
        d = drives[s]
        by_reason["legacy predicts clips (run lost them)" if d["legacy_pred"] else
                  "legacy rule rejects every window"] += 1
    reasons_empty, noclamp_empty = Counter(), Counter()
    for s in movable_empty:
        reasons_empty.update(drives[s]["legacy_all"])
        noclamp_empty.update(drives[s]["legacy_noclamp"])
    fast = [s for s in movable_empty if drives[s]["p90_speed"] > 14.0 / 1.6]
    per_cam = Counter(w["cam"] for w in windows)
    tag_counts = {cam: Counter() for cam in TARGETS}
    for w in windows:
        tag_counts[w["cam"]].update(k for k, v in w["tags"].items() if v)
    return dict(
        drives=len(drives), still_drives=len(still), drives_without_old_clip=len(empty),
        movable_without_old_clip=len(movable_empty), movable_empty_by_cause=dict(by_reason),
        movable_empty_legacy_window_reasons=dict(reasons_empty),
        movable_empty_legacy_noclamp_reasons=dict(noclamp_empty),
        movable_empty_ok_without_floor=sum(1 for s in movable_empty if drives[s]["legacy_noclamp"].get("ok")), movable_empty_fast_p90=len(fast),
        movable_empty_scenes=movable_empty,
        legacy_predicted_clips=sum(d["legacy_pred"] for d in drives.values()),
        old_clips=sum(d["old_clips"] for d in drives.values()),
        windows=len(windows), windows_by_cam=dict(per_cam),
        tags_by_cam={cam: dict(c) for cam, c in tag_counts.items()},
        reject_reasons={cam: dict(Counter(r["reason"] for r in rejects if r["cam"] == cam)) for cam in TARGETS},
        new_windows_from_movable_empty=sum(1 for w in windows if w["scene"] in set(movable_empty)),
        drives_with_windows=len({w["scene"] for w in windows}),
        movable_empty_with_windows=len({w["scene"] for w in windows} & set(movable_empty)),
        windows_at_60ms_sync=sum(1 for w in windows if w["worst_gap_s"] <= MAX_SYNC_S),
    )


def choose_sample(a):
    """A fixed, stratified sample: half CAM_FRONT, half CAM_BACK, one clip per drive, with night, rain and turns
    over-represented (about 1/5, 1/5 and 1/6 of each half first, then random)."""
    windows = [json.loads(line) for line in open(a.out / "plan.jsonl")]
    rng = random.Random(f"sample:{a.seed}")
    picked, scenes = [], set()
    for cam in TARGETS:
        pool = [w for w in windows if w["cam"] == cam]
        rng.shuffle(pool)
        want = a.count // 2
        mine = []
        for tag, quota in (("night", want // 5), ("rain", want // 5), ("turn", want // 6), (None, want)):
            got = 0
            for w in pool:
                if len(mine) >= want or got >= quota:
                    break
                if (tag is None or w["tags"][tag]) and w["scene"] not in scenes:
                    mine.append(w)
                    scenes.add(w["scene"])
                    got += 1
        picked += mine
    (a.out / "sample.txt").write_text("".join(w["clip"] + "\n" for w in picked))
    print(f"sample {len(picked)}: " + json.dumps(Counter(w["cam"] for w in picked)) + " night "
          f"{sum(w['tags']['night'] for w in picked)} rain {sum(w['tags']['rain'] for w in picked)} turn "
          f"{sum(w['tags']['turn'] for w in picked)} dense {sum(w['tags']['dense'] for w in picked)}")


# ----------------------------------------------------------------------------------------------------------- render
def moving_mask(boxes, moving_ids, world_to_camera, k):
    """== realook_pairs.moving_mask at 832x480 (boxes at t and at s, near-plane clipped, dilated 55 px)."""
    import cv2

    mask = np.zeros((H, W), np.uint8)
    for box, record in boxes:
        if record["instance"] not in moving_ids:
            continue
        xyz = box.corners().T @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        near = .1
        points = [xyz[i] for i in range(8) if xyz[i, 2] > near]
        for p, q in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            if (xyz[p, 2] > near) != (xyz[q, 2] > near):
                points.append(xyz[p] + (near - xyz[p, 2]) / (xyz[q, 2] - xyz[p, 2]) * (xyz[q] - xyz[p]))
        if len(points) < 3:
            continue
        uv = np.asarray(points) @ k.T
        uv = np.clip(uv[:, :2] / uv[:, 2:3], -4 * W, 5 * W)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
    return cv2.dilate(mask, np.ones((MOVING_DILATE, MOVING_DILATE), np.uint8)) > 0


def lidar_in_camera(nusc, dataroot, lidar_stream, lidar_stamps, sd, world_to_camera):
    """Nearest LIDAR_TOP sweep (<= 60 ms) without our own car's returns, in the camera frame. -> (xyz, token, dt)."""
    from nuscenes.utils.data_classes import LidarPointCloud

    j = int(np.argmin(np.abs(lidar_stamps - sd["timestamp"])))
    dt = abs(int(lidar_stamps[j]) - sd["timestamp"]) / 1e6
    if dt > LIDAR_MAX_DT_S:
        return None, None, dt
    lsd = lidar_stream[j]
    points = LidarPointCloud.from_file(str(dataroot / lsd["filename"])).points[:3].T.astype(np.float64)
    cs = nusc.get("calibrated_sensor", lsd["calibrated_sensor_token"])
    in_ego = points @ tf(cs["rotation"], cs["translation"])[:3, :3].T + np.asarray(cs["translation"])
    own = ((in_ego[:, 0] > EGO_HITS["x"][0]) & (in_ego[:, 0] < EGO_HITS["x"][1])
           & (np.abs(in_ego[:, 1]) < EGO_HITS["y"]) & (in_ego[:, 2] < EGO_HITS["z"]))
    to_camera = world_to_camera @ ego_to_world(nusc, lsd)
    xyz = in_ego[~own] @ to_camera[:3, :3].T + to_camera[:3, 3]
    return xyz, lsd["token"], dt


def render(a):
    from nuscenes.nuscenes import NuScenes
    from PIL import Image
    import torch

    import ffgs_chase as f

    windows = [json.loads(line) for line in open(a.out / "plan.jsonl")]
    held = held_out()
    if a.holdout_diagnostic:
        if (len(windows) != 2 or len({w["scene"] for w in windows}) != 2
                or any(w["scene"] not in held or w["scene"] not in EVAL_DRIVES for w in windows)):
            raise SystemExit("diagnostic plan must contain two distinct held-out eval drives")
    elif any(w["scene"] in held for w in windows):
        raise SystemExit("pairs2 training plan contains a held-out drive")
    frame_count = 1 if a.holdout_diagnostic else FRAMES
    if a.sample:
        wanted = set(Path(a.sample).read_text().split())
        windows = [w for w in windows if w["clip"] in wanted]
    windows = windows[a.shard::a.shards]
    out = a.out / "clips"
    out.mkdir(parents=True, exist_ok=True)
    todo = [w for w in windows if not (out / f"{w['clip']}.npz").exists()]
    print(f"shard {a.shard}/{a.shards}: {len(windows)} windows, {len(todo)} to render", flush=True)
    if not todo:
        print(f"DONE shard {a.shard}/{a.shards} wrote 0", flush=True)
        return
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    by_name = {s["name"]: s for s in nusc.scene}
    model = f.SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=(W, H))
    model.chase_culls = False
    lidar_cache = {}
    written = 0
    with torch.inference_mode():
        for w in todo:
            started = time.perf_counter()
            if w["scene"] not in lidar_cache:
                lidar_cache.clear()
                stream = series(nusc, by_name[w["scene"]], "LIDAR_TOP")
                lidar_cache[w["scene"]] = (stream, np.array([sd["timestamp"] for sd in stream], np.int64))
            lidar_stream, lidar_stamps = lidar_cache[w["scene"]]
            cam = w["cam"]
            rgb = np.zeros((frame_count, H, W, 3), np.uint8)
            alpha = np.zeros((frame_count, H, W), np.uint8)
            target = np.zeros((frame_count, H, W, 3), np.uint8)
            moving = np.zeros((frame_count, H, W), bool)
            chase_alpha = np.zeros((frame_count, H, W), np.uint8)
            trust = np.zeros((frame_count, H, W), np.uint8)
            trust_seen = np.zeros((frame_count, H, W), bool)
            frames = []
            for i in range(frame_count):
                sd_t = nusc.get("sample_data", w["targets"][i])
                rig = [nusc.get("sample_data", w["rigs"][i][c]) for c in CAMS]
                sd_s = rig[CAMS.index(cam)]
                if sd_s["token"] in set(w["targets"]):
                    raise SystemExit(f"{w['clip']}: leak")
                origin = np.linalg.inv(ego_to_world(nusc, rig[CAMS.index("CAM_FRONT")]))  # == realook_pairs
                c2e = np.stack([origin @ sensor_to_world(nusc, sd) for sd in rig])
                inputs = model.batch(a.dataroot, [sd["filename"] for sd in rig],
                                     np.stack([intrinsic(nusc, sd) for sd in rig]), c2e)
                fields, _ = model.predict(inputs)
                model.chase_culls = True  # the deploy chase view's own culls, natively at 832x480
                chase_fields = model.cull(fields)
                if not chase_fields[0].shape[0]:
                    raise RuntimeError(f"{w['clip']} frame {i}: no splats after chase culling")
                chase_alpha[i] = f.u8(model.coverage(chase_fields, model.chase, (W, H))).numpy()
                del chase_fields
                model.chase_culls = False
                cam_to_ego = origin @ sensor_to_world(nusc, sd_t)
                eye = cam_to_ego[:3, 3]
                xyz = fields[0]
                lens = (xyz - torch.as_tensor(eye, dtype=xyz.dtype, device=xyz.device)).norm(dim=-1) < LENS_M
                fields = tuple(field[~lens] for field in fields)
                if not fields[0].shape[0]:
                    raise RuntimeError(f"{w['clip']} frame {i}: no splats after target culling")
                k = scaled_intrinsic(intrinsic(nusc, sd_t), sd_t["width"], sd_t["height"])
                with Image.open(a.dataroot / sd_t["filename"]) as photo:
                    box, _ = photo_box(photo.width, photo.height)
                    target[i] = np.asarray(photo.convert("RGB").resize((W, H), Image.Resampling.LANCZOS, box=box))
                ego_to_cam = np.linalg.inv(cam_to_ego)
                view = model.target(k, ego_to_cam, eye, (W, H))
                cover = model.coverage(fields, view, (W, H))
                rgb[i] = f.u8(f.unpremultiply(model.render(fields, view, (W, H)), cover)).permute(1, 2, 0).numpy()
                alpha[i] = f.u8(cover).numpy()
                # Splat depth: alpha-weighted camera z, rendered as a precomputed colour.
                pts = fields[0]
                rot_z = torch.as_tensor(ego_to_cam[2, :3], dtype=pts.dtype, device=pts.device)
                # The legacy CUDA stack rejects GEMV on full DrivingForward clouds.
                z = (pts * rot_z).sum(dim=-1) + float(ego_to_cam[2, 3])
                colour = (z / DEPTH_NORM).clamp(0, 1)[:, None].expand(-1, 3).contiguous()
                fx, fy, vm, proj, centre = view
                _, rotation, scale, opacity, _ = fields
                depth = model.render_gaussians(fx, fy, H, W, vm, proj, centre, pts, colour, rotation, scale, opacity,
                                               None, [0.0, 0.0, 0.0])[0]
                cover_np = cover.float().cpu().numpy()
                splat_depth = depth.float().cpu().numpy() * DEPTH_NORM / np.maximum(cover_np, 1e-4)
                # Lidar trust at the answer time t, in the answer camera at t.
                world_to_camera = np.linalg.inv(sensor_to_world(nusc, sd_t))
                lidar, lidar_token, lidar_dt = lidar_in_camera(nusc, a.dataroot, lidar_stream, lidar_stamps, sd_t,
                                                               world_to_camera)
                lstats = dict(points=0)
                if lidar is not None:
                    front = lidar[:, 2] > LIDAR_MIN_Z
                    lidar = lidar[front]
                    uv = lidar @ k.T
                    uv = uv[:, :2] / uv[:, 2:3]
                    agree, disagree, lstats = lidar_verdicts(uv, lidar[:, 2], splat_depth, cover_np)
                    trust[i], trust_seen[i] = densify_trust(agree, disagree)
                # Moving road users at t and at s: masked (weight 0) and stored for the later box warp.
                boxes_t, boxes_s = road_users(nusc, sd_t), road_users(nusc, sd_s)
                moving_ids = {r["instance"] for _, r in boxes_t + boxes_s if is_moving(r)}
                moving[i] = moving_mask(boxes_t + boxes_s, moving_ids, world_to_camera, k)
                frames.append(dict(
                    t_us=sd_t["timestamp"], s_us=sd_s["timestamp"],
                    ego_t=ego_to_world(nusc, sd_t).round(6).tolist(), ego_s=ego_to_world(nusc, sd_s).round(6).tolist(),
                    origin_to_world=np.linalg.inv(origin).round(6).tolist(), cam_to_ego=cam_to_ego.round(6).tolist(),
                    sync_s=round(max(abs(sd["timestamp"] - (sd_t["timestamp"] + w["sign"] * w["delta_us"]))
                                     for sd in rig) / 1e6, 4),
                    lidar=lidar_token, lidar_dt_s=round(lidar_dt, 4), trust_stats=lstats,
                    trust_mean=round(float(trust[i][trust_seen[i]].mean() / 255), 4) if trust_seen[i].any() else None,
                    trust_seen_share=round(float(trust_seen[i].mean()), 4),
                    movers_t=[r for _, r in boxes_t if r["instance"] in moving_ids],
                    movers_s=[r for _, r in boxes_s if r["instance"] in moving_ids]))
            k = scaled_intrinsic(intrinsic(nusc, nusc.get("sample_data", w["targets"][0])), *PHOTO_WH)
            meta = dict({x: w[x] for x in ("clip", "scene", "cam", "start", "sign", "distance_m", "delta_us", "max_sync_s",
                                           "worst_gap_s",
                                           "baseline_m", "targets", "rigs", "tags", "turn_deg", "dense_count",
                                           "speed_mps")},
                        description=by_name[w["scene"]]["description"], delta_s=w["sign"] * w["delta_us"] / 1e6,
                        wh=[W, H], photo_crop=photo_box(*PHOTO_WH)[0], k=k.round(5).tolist(),
                        frames=frames, trust_rule=dict(rel=TRUST_REL, abs_m=TRUST_ABS_M, window=TRUST_WINDOW,
                                                       min_points=TRUST_MIN_POINTS, min_cover=TRUST_MIN_COVER),
                        moving_rule=dict(speed=MOVING_SPEED, dilate_px=MOVING_DILATE), version="pairs2-v1")
            path = out / f"{w['clip']}.npz"
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, rgb=rgb, alpha=alpha, target=target, moving=moving, chase_alpha=chase_alpha,
                                trust=trust, trust_seen=trust_seen, meta=json.dumps(meta, default=jsonable))
            tmp.replace(path)
            written += 1
            seen = trust_seen.mean()
            tmean = trust[trust_seen].mean() / 255 if trust_seen.any() else float("nan")
            print(f"PAIR {path.name} cam={SHORT[cam]} d={w['distance_m']:.1f}m delta={meta['delta_s']:+.2f}s "
                  f"cover={alpha.mean() / 255:.2f} moving={moving.mean():.2f} trust={tmean:.2f} seen={seen:.2f} "
                  f"tags={','.join(t for t, v in w['tags'].items() if v) or '-'} {time.perf_counter() - started:.1f}s",
                  flush=True)
    print(f"DONE shard {a.shard}/{a.shards} wrote {written}", flush=True)


# ------------------------------------------------------------------------------------------------------------ sheet
def trust_tile(target, trust, seen, alpha):
    """Dimmed photo; green = lidar agrees with the splats, red = disagrees, blue tint = no splat cover, none = unseen."""
    base = (target.astype(np.float32) * .45)
    share = trust.astype(np.float32)[..., None] / 255
    colour = share * np.array([40, 230, 80]) + (1 - share) * np.array([240, 40, 40])
    out = np.where(seen[..., None], .35 * base + .65 * colour, base)
    out[alpha < 128] = out[alpha < 128] * .6 + np.array([20, 40, 120]) * .4
    return np.clip(out, 0, 255).astype(np.uint8)


def sheet(a):
    from PIL import Image, ImageDraw, ImageFont

    names = Path(a.sample).read_text().split() if a.sample else sorted(p.stem for p in (a.out / "clips").glob("*.npz")
                                                                       if not p.name.endswith(".partial.npz"))
    dest = a.out / "sheet"
    dest.mkdir(parents=True, exist_ok=True)
    tw, th = W // 2, H // 2
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    rows, summary = [], []
    for name in names:
        path = a.out / "clips" / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as d:
            meta = json.loads(str(d["meta"]))
            i = FRAMES // 2
            target, rgb, alpha = d["target"][i], d["rgb"][i], d["alpha"][i]
            control = (rgb.astype(np.float32) * alpha[..., None] / 255).astype(np.uint8)
            trust = trust_tile(target, d["trust"][i], d["trust_seen"][i], alpha)
            moving = d["moving"][i]
            seen = d["trust_seen"]
            tmean = float(d["trust"][seen].mean() / 255) if seen.any() else float("nan")
            stats = dict(clip=name, cover=float(d["alpha"].mean() / 255), moving=float(d["moving"].mean()),
                         trust=tmean, seen=float(seen.mean()))
        summary.append(stats)
        control_tile = control.copy()
        edge = moving ^ np.pad(moving, 2, mode="edge")[4:, 4:][:H, :W]
        control_tile[edge] = (255, 220, 0)
        tiles = [Image.fromarray(x).resize((tw, th), Image.Resampling.BILINEAR)
                 for x in (target, control_tile, trust)]
        info = Image.new("RGB", (tw, th), (18, 18, 22))
        draw = ImageDraw.Draw(info)
        f0 = meta["frames"][i]
        lines = [name, meta["description"][:52], meta["description"][52:104],
                 "tags: " + (", ".join(t for t, v in meta["tags"].items() if v) or "-"),
                 f"turn {meta['turn_deg']:.1f} deg  in-view users {meta['dense_count']}",
                 f"shift {meta['distance_m']:.1f} m  dt {meta['delta_s']:+.2f} s",
                 f"baseline {min(meta['baseline_m']):.1f}-{max(meta['baseline_m']):.1f} m",
                 f"cover {stats['cover']:.2f}  moving {stats['moving']:.2f}",
                 f"trust {stats['trust']:.2f}  lidar-seen {stats['seen']:.2f}",
                 f"f8 lidar pts {f0['trust_stats'].get('points', 0)}  ratio {f0['trust_stats'].get('median_ratio') or 0:.2f}",
                 f"movers t/s {len(f0['movers_t'])}/{len(f0['movers_s'])}"]
        for n, line in enumerate(lines):
            draw.text((8, 6 + 20 * n), line, fill=(235, 235, 235), font=font)
        for n, label in enumerate(("real target f8", "832 control (+moving)", "lidar trust")):
            ImageDraw.Draw(tiles[n]).text((6, 4), label, fill=(255, 255, 0), font=font)
        row = Image.new("RGB", (tw * 4, th))
        for n, tile in enumerate(tiles + [info]):
            row.paste(tile, (n * tw, 0))
        rows.append(row)
    for page in range(0, len(rows), a.rows_per_page):
        chunk = rows[page:page + a.rows_per_page]
        image = Image.new("RGB", (tw * 4, th * len(chunk)))
        for n, row in enumerate(chunk):
            image.paste(row, (0, n * th))
        image.save(dest / f"sheet-{page // a.rows_per_page + 1:02d}.jpg", quality=88)
    (dest / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"sheet: {len(rows)} clips -> {dest}")


# -------------------------------------------------------------------------------------------------------- self-test
def self_test(a):
    box, scale = photo_box(*PHOTO_WH)
    assert box == (20.0, 0.0, 1580.0, 900.0) and abs(scale - 8 / 15) < 1e-12, (box, scale)
    k = np.array([[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]])
    ks = scaled_intrinsic(k, *PHOTO_WH)
    assert np.allclose(ks[0], [1266.4 * 8 / 15, 0, (816.3 - 20) * 8 / 15]) and np.allclose(ks[1, 2], 491.5 * 8 / 15)
    try:  # against realook_carft at 832x480 (the carft832 targets)
        os.environ["MRV_CARFT_WH"] = "832x480"
        import realook_carft as carft
        assert carft.WH == (W, H)
        assert carft.photo_box(*PHOTO_WH) == photo_box(*PHOTO_WH)
        assert np.allclose(carft.scaled_intrinsic(k, *PHOTO_WH), ks)
        print("PASS photo_box / scaled_intrinsic == realook_carft at 832x480")
    except ImportError as error:
        print(f"SKIP realook_carft comparison ({error})")
    # Window rule on a synthetic drive at constant speed: 12 Hz cameras, small per-camera phase offsets.
    n = 240
    stamps = {cam: (np.arange(n) * 83333 + 7000 * c).astype(np.int64) for c, cam in enumerate(CAMS)}
    for v, expect in ((5.0, None), (0.5, "no_distance"), (1.8, "slow"), (10.0, "baseline_high")):
        pos = np.stack([np.arange(n) * v / 12, np.zeros(n)], 1)
        for cam, sign in TARGETS.items():
            reason, info = window_rule(100, sign, stamps[cam], pos, stamps, cam, 6.0)
            assert reason == expect, (v, cam, reason)
            if reason is None:
                assert info["delta_us"] == int(1.6e6) and all(row[cam] > 100 + 16 for row in info["rigs"]) == (sign > 0)
    dropped = {cam: s.copy() for cam, s in stamps.items()}
    dropped["CAM_BACK_LEFT"] = np.delete(dropped["CAM_BACK_LEFT"], np.arange(130, 133))  # 3 dropped frames
    pos = np.stack([np.arange(n) * 5.0 / 12, np.zeros(n)], 1)
    reason, info = window_rule(100, +1, dropped["CAM_FRONT"], pos, dropped, "CAM_FRONT", 6.0)
    assert reason == "sync" and info["sync_cam"] == "CAM_BACK_LEFT", (reason, info)
    dropped["CAM_BACK_LEFT"] = np.delete(stamps["CAM_BACK_LEFT"], 130)
    reason, _ = window_rule(100, +1, stamps["CAM_FRONT"], pos, dropped, "CAM_FRONT", 6.0)
    assert reason == "sync"
    reason, info = window_rule(100, +1, stamps["CAM_FRONT"], pos, dropped, "CAM_FRONT", 6.0,
                               max_sync=PAIRS2_MAX_SYNC_S)
    assert reason is None and MAX_SYNC_S < info["worst_gap_s"] <= PAIRS2_MAX_SYNC_S, (reason, info)
    print("PASS window rule: CAM_BACK earlier, CAM_FRONT later, legacy and pairs2 sync bounds")
    # Trust: a flat splat depth of 10 m, lidar at 10 m on the left half and 14 m on the right half.
    depth = np.full((H, W), 10.0)
    cover = np.ones((H, W))
    vv, uu = np.mgrid[0:H:16, 0:W:2]
    uv = np.stack([uu.ravel() + .5, vv.ravel() + .5], 1)
    z = np.where(uu.ravel() < 417, 10.2, 14.0)  # split on a 3x3 z-buffer block edge
    agree, disagree, stats = lidar_verdicts(uv, z, depth, cover)
    share, seen = densify_trust(agree, disagree)
    assert seen[8:-16, 8:-8].all(), seen.mean()
    assert share[H // 2, W // 4] == 255 and share[H // 2, 3 * W // 4] == 0
    assert stats["points"] == len(z) and stats["agree"] == (uu < 417).sum(), stats
    # A background point behind a foreground one in the same 3x3 block is dropped (seen through a gap).
    a2, d2, s2 = lidar_verdicts(np.array([[10.2, 10.2], [11.2, 11.2]]), np.array([10.0, 30.0]), depth, cover)
    assert s2["points"] == 1 and a2.sum() == 1 and d2.sum() == 0
    print("PASS trust verdicts, densify and z-buffer")
    assert tags_of("Night, rain, peds") == dict(night=True, rain=True)
    assert tags_of("Rainy day, after brain surgery clinic") == dict(night=False, rain=True)
    assert tags_of("Wait at intersection, nightclub") == dict(night=True, rain=False)  # acceptable: 'nightclub' rare
    print("PASS tags")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("self-test", "plan", "sample", "render", "sheet"))
    p.add_argument("--repo", type=Path, default=Path("ext/DrivingForward"))
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--out", type=Path, default=Path("runs/realook/pairs2"))
    p.add_argument("--old-pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--stride", type=int, default=STRIDE)
    p.add_argument("--max-baseline", type=float, default=BASELINE_M[1])
    p.add_argument("--max-sync", type=float, default=PAIRS2_MAX_SYNC_S, help="seconds; 0.06 = realook_pairs")
    p.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--sample", type=Path, help="render / sheet only the clip names in this file")
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--rows-per-page", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout-diagnostic", action="store_true", help="plan/render plane 0 on two eval drives")
    a = p.parse_args()
    if a.holdout_diagnostic:
        if (a.stage not in ("plan", "render") or a.out != DIAGNOSTIC_ROOT
                or a.shards != 1 or a.sample):
            p.error(f"holdout diagnostic requires plan/render, one shard, and --out {DIAGNOSTIC_ROOT}")
    if not 0 <= a.shard < a.shards:
        p.error("bad shard")
    dict(plan=plan, render=render, sheet=sheet, sample=choose_sample)[a.stage](a) if a.stage != "self-test" \
        else self_test(a)


if __name__ == "__main__":
    main()
