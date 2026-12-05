"""Prepare Stage 2 road calibration and track-coherent training detections."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import zlib

import numpy as np
from pyquaternion import Quaternion
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from mrv.carmap import gt_frame
from mrv.nusc import CAMS
from path3_control import detections, paint_controls
from path3_metrics import ratios, write_json
from path3_train_manifest import validate

RUN = Path("runs/path3_s2")
RAW = Path("runs/path3_train")
DENSE = Path("runs/vace_aligned/big")
TRAIN = RUN / "train"
DATA = Path("data/nuscenes_full")
BINS = ("0-15m", "15-30m", "30-50m")
DROP = (.037, .102, .270)
JITTER = (.15, .26, .42)
PHANTOM = (0., .05, .24)


def read(path):
    return json.loads(path.read_text())


class Metadata:
    def __init__(self, *tables):
        self.tables = {
            table: {row["token"]: row for row in read(DATA / "v1.0-trainval" / f"{table}.json")
                    if table != "sample_data" or row["is_key_frame"]}
            for table in tables
        }

    def get(self, table, token):
        return self.tables[table][token]


def prepare():
    manifest = read(RAW / "stage1_manifest.json")
    scenes = set((DENSE / "train_scenes.txt").read_text().split())
    windows = read(DENSE / "windows.json")
    assert manifest.keys() == scenes and len(scenes) == 144
    assert windows["frames"] == 17 and len(windows["windows"]) == 3208
    assert {scene for scene, _ in windows["windows"]} == scenes
    data = Metadata("sample_data", "calibrated_sensor", "sensor")
    # The causal first rig can contain sweeps. Find calibration from the first
    # key exposure of the same sensor, via the first sample_data anchor.
    first_tokens = {rows[0]["anchor_token"] for rows in manifest.values()}
    key_calib = defaultdict(dict)
    for row in data.tables["sample_data"].values():
        if row["sample_token"] in first_tokens and row["filename"].startswith("samples/CAM"):
            calib = data.get("calibrated_sensor", row["calibrated_sensor_token"])
            key_calib[row["sample_token"]][data.get("sensor", calib["sensor_token"])["channel"]] = calib
    TRAIN.mkdir(parents=True, exist_ok=True)
    for scene, rows in manifest.items():
        calibs = key_calib[rows[0]["anchor_token"]]
        assert set(calibs) == set(CAMS)
        write_json(TRAIN / f"{scene}_calib.json", calibs)
    available = {scene: {row["tick"] for row in rows} for scene, rows in manifest.items()}
    for scene, first in windows["windows"]:
        assert set(range(first, first + 17)) <= available[scene], (scene, first)
    for name, origin in (("stage1_manifest.json", RAW / "stage1_manifest.json"),
                         ("keys", DENSE / "train/keys"), ("windows.json", DENSE / "windows.json")):
        path = TRAIN / name
        if not path.is_symlink():
            path.symlink_to(origin.resolve(strict=True))
        else:
            assert path.resolve() == origin.resolve()
    print(f"TRAIN_MANIFEST {len(scenes)} drives, {len(windows['windows'])} windows", flush=True)


def bin_id(distance):
    return int(distance >= 15) + int(distance >= 30)


def track_cars(frames, poses, scene):
    tracks = []
    active = {}
    for tick, (frame, (ego_r, ego_t)) in enumerate(zip(frames, poses, strict=True)):
        lidar_r = Quaternion(frame["lidar2ego_r"]).rotation_matrix
        lidar_t = np.asarray(frame["lidar2ego_t"])
        lidar_to_world = ego_r @ lidar_r
        candidates = []
        for index, (box, _, label) in enumerate(frame["items"]):
            if label != "car":
                continue
            ego = lidar_r @ box[:3] + lidar_t
            velocity = (lidar_to_world @ np.r_[box[7:9], 0])[:2]
            velocity *= min(1., 50 / max(np.linalg.norm(velocity), 1e-6))
            candidates.append((index, (ego_r @ ego + ego_t)[:2], np.linalg.norm(ego[:2]),
                               lidar_to_world.T, velocity))
        active = {track: point for track, point in active.items() if tick - point[0] <= 3}
        track_ids = list(active)
        matches = {}
        if track_ids and candidates:
            gaps = [tick - active[t][0] for t in track_ids]
            forecast = [active[t][1] + active[t][2] * gap / 10 for t, gap in zip(track_ids, gaps)]
            delta = cdist(forecast, [c[1] for c in candidates])
            radius = np.array([(4.0 if len(tracks[t]) == 1 else 2.2) + (gap - 1) * 1.2
                               for t, gap in zip(track_ids, gaps)])
            for i, j in zip(*linear_sum_assignment(np.where(delta <= radius[:, None], delta, 1e6))):
                if delta[i, j] <= radius[i]:
                    matches[j] = track_ids[i]
        for j, (index, xy, distance, world_to_lidar, velocity) in enumerate(candidates):
            track = matches.get(j)
            if track is None:
                track = len(tracks)
                tracks.append([])
            else:
                last_tick, last_xy, last_velocity = active[track]
                observed = (xy - last_xy) * 10 / (tick - last_tick)
                velocity = .25 * last_velocity + .75 * observed
            tracks[track].append((tick, index, distance, world_to_lidar))
            active[track] = (tick, xy, velocity)

    changes = {}
    eligible, dropped = [0, 0, 0], [0, 0, 0]
    for track, points in enumerate(tracks):
        b = bin_id(float(np.median([p[2] for p in points])))
        rng = np.random.default_rng(zlib.crc32(f"path3-s2|{scene}|{track}".encode()))
        drop_draw = rng.random()
        jitter = np.r_[rng.normal(0, JITTER[b], 2), 0]
        phantom = rng.random() < PHANTOM[b]
        angle = rng.uniform(0, 2 * np.pi)
        offset = rng.uniform(2.5, 6) * np.array([np.cos(angle), np.sin(angle), 0])
        yaw_offset = rng.uniform(-np.pi, np.pi)
        for tick, index, distance, world_to_lidar in points:
            bin_index = bin_id(distance)
            drop = drop_draw < DROP[bin_index]
            if distance < 50:
                eligible[bin_index] += 1
                dropped[bin_index] += int(drop)
            changes[tick, index] = (drop, world_to_lidar @ jitter, world_to_lidar @ offset if phantom else None, yaw_offset)

    for tick, frame in enumerate(frames):
        items = []
        for index, (box, score, label) in enumerate(frame.pop("items")):
            if label != "car":
                items.append((box, score, label))
                continue
            drop, jitter, offset, yaw_offset = changes[tick, index]
            if drop:
                continue
            box = box.copy()
            box[:3] = (box[:3] + jitter).tolist()
            items.append((box, score, label))
            if offset is not None:
                copy = box.copy()
                copy[:3] = (box[:3] + offset).tolist()
                copy[6] += yaw_offset
                items.append((copy, score, label))
        frame["boxes"], frame["scores"], frame["labels"] = map(list, zip(*items)) if items else ([], [], [])
    return len(tracks), {b: {"eligible": e, "dropped": d} for b, e, d in zip(BINS, eligible, dropped)}


def car_centres(frame):
    rotation = Quaternion(frame["lidar2ego_r"]).rotation_matrix
    xyz = np.asarray([box[:3] for box, _, label in detections(frame) if label == "car"]).reshape(-1, 3)
    xy = (xyz @ rotation.T + frame["lidar2ego_t"])[:, :2]
    return xy[np.linalg.norm(xy, axis=1) < 50]


def bin_counts(actual, predicted):
    distance = cdist(actual, predicted)
    used_a, used_p = set(), set()
    count = np.zeros((3, 3), dtype=int)
    for k in np.argsort(distance, axis=None):
        i, j = divmod(int(k), len(predicted))
        if distance[i, j] > 2:
            break
        if i not in used_a and j not in used_p:
            used_a.add(i)
            used_p.add(j)
            count[bin_id(np.linalg.norm(actual[i])), 0] += 1
    for column, points, used in ((1, predicted, used_p), (2, actual, used_a)):
        for i, point in enumerate(points):
            if i not in used:
                count[bin_id(np.linalg.norm(point)), column] += 1
    return count


def render(scenes):
    from nuscenes.nuscenes import NuScenes
    from scipy.spatial.transform import Rotation, Slerp

    data = NuScenes("v1.0-trainval", str(DATA), verbose=False)
    manifest = read(TRAIN / "stage1_manifest.json")
    for scene in scenes:
        rows = manifest[scene]
        from_path = RAW / f"{scene}-boxes.json"
        validate(from_path, scene, rows)
        boxes = read(from_path)
        frames = [boxes[f"{scene}/t{row['tick']:04d}"] for row in rows]
        key_rows = [r for r in rows if r["token"]]
        anchors = [data.get("sample", token) for token in dict.fromkeys(r["anchor_token"] for r in rows)]
        times = np.array([sample["timestamp"] for sample in anchors], dtype=np.float64)
        time_of_tick = [r["t_us"] for r in rows]
        key_poses = [data.get("ego_pose", data.get(
            "sample_data", sample["data"]["LIDAR_TOP"])["ego_pose_token"]) for sample in anchors]
        rotation = Slerp(times, Rotation.from_quat([p["rotation"] for p in key_poses], scalar_first=True))
        translation = np.array([p["translation"] for p in key_poses])
        poses = zip(rotation(time_of_tick).as_matrix(),
                    np.array([np.interp(time_of_tick, times, vector) for vector in translation.T]).T)
        for frame in frames:
            frame["items"] = list(detections(frame))
        tracks, drops = track_cars(frames, poses, scene)

        count = sum((bin_counts(car_centres(gt_frame(data, r["token"])), car_centres(frame))
                     for r, frame in zip(rows, frames, strict=True) if r["token"]), np.zeros((3, 3), dtype=int))
        result = {b: ratios(*c) for b, c in zip(BINS, count, strict=True)}
        out = TRAIN / "augmented-sealed"
        out.mkdir(exist_ok=True)
        augmented = out / f"{scene}-boxes.json"
        write_json(augmented, boxes)
        write_json(out / f"{scene}-stats.json",
                   {"tracks": tracks, "keyframes": len(key_rows), "bins": result, "drops": drops})
        print("AUGMENTED", scene, json.dumps({"bins": result, "drops": drops}), flush=True)
        paint_controls(argparse.Namespace(scene=scene, root=TRAIN, boxes=augmented, threshold=.3,
                                          road=TRAIN / "road-sealed", controls=TRAIN / "controls-sealed"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path)
    args = parser.parse_args()
    if args.render:
        render(args.render.read_text().split())
    else:
        prepare()
