"""Offline nuScenes ground-truth analysis. The camera-only runner never imports this."""
from collections import Counter, defaultdict

import numpy as np
from pyquaternion import Quaternion
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from mrv.nusc import CAMS, apply, tf
from path3_control import detections

REGIMES = ("single", "temporal-01", "temporal-05")


def rotate(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = xy.T
    return np.column_stack((c * x - s * y, s * x + c * y))


def angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def describe(values):
    if len(values) == 0:
        return None
    values = np.asarray(values)
    return {"count": len(values), "mean": float(values.mean()), "rmse": float(np.sqrt(np.mean(values ** 2))),
            "median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def ego_series(nusc, samples, times):
    poses = {}
    for cam in CAMS + ["LIDAR_TOP"]:
        data = nusc.get("sample_data", samples[0]["data"][cam])
        while data["prev"]:
            data = nusc.get("sample_data", data["prev"])
        while True:
            pose = nusc.get("ego_pose", data["ego_pose_token"])
            poses[data["timestamp"]] = [*pose["translation"][:2], Quaternion(pose["rotation"]).yaw_pitch_roll[0]]
            if not data["next"]:
                break
            data = nusc.get("sample_data", data["next"])
    clock = sorted(poses)
    assert clock[0] <= times[0] <= times[-1] <= clock[-1]
    xy_yaw = np.array([poses[t] for t in clock])
    xy_yaw[:, 2] = np.unwrap(xy_yaw[:, 2])
    return np.column_stack([np.interp(times, clock, col) for col in xy_yaw.T])


def odometry(vo, truth):
    rows = vo["rows"]
    accepted = np.array([row["gate"] == "ok" for row in rows])
    est = np.array([row["pose"] for row in rows])
    scene_truth = np.column_stack((rotate(truth[:, :2] - truth[0, :2], -truth[0, 2]),
                                   truth[:, 2] - truth[0, 2]))
    trajectory_error = est - scene_truth
    trajectory_error[:, 2] = angle(trajectory_error[:, 2])
    rpe = {}
    for interval in (1, 5):
        valid = np.array([idx for idx in range(interval, len(rows))
                          if accepted[idx - interval + 1:idx + 1].all()], dtype=int)
        edges = valid - interval
        delta_est = rotate(est[valid, :2] - est[edges, :2], -est[edges, 2])
        delta_gt = rotate(truth[valid, :2] - truth[edges, :2], -truth[edges, 2])
        dyaw_est = est[valid, 2] - est[edges, 2]
        dyaw_gt = truth[valid, 2] - truth[edges, 2]
        rpe[str(interval)] = {
            "position_m": np.linalg.norm(delta_est - delta_gt, axis=1).tolist(),
            "yaw_deg": np.abs(np.degrees(angle(dyaw_est - dyaw_gt))).tolist(),
            "xy_bias_m": (delta_est - delta_gt).mean(0).tolist() if len(valid) else None,
        }
    for i, row in enumerate(rows):
        row["gt_scene_pose"] = scene_truth[i].tolist()
        row["pose_error_m"] = float(np.linalg.norm(trajectory_error[i, :2]))
        row["yaw_error_deg"] = float(np.degrees(trajectory_error[i, 2]))
        row["gt_delta"] = (np.r_[rotate(truth[i:i+1, :2] - truth[i-1, :2], -truth[i-1, 2])[0],
                                  truth[i, 2] - truth[i-1, 2]].tolist() if i else None)
    return {
        "gates": dict(Counter(row["gate"] for row in rows)),
        "rpe": {span: {key: describe(samples) if key != "xy_bias_m" else samples
                      for key, samples in value.items()} for span, value in rpe.items()},
        "rpe_samples": rpe,
        "trajectory_position_m": describe(np.linalg.norm(trajectory_error[:, :2], axis=1)),
        "trajectory_yaw_deg": describe(np.abs(np.degrees(trajectory_error[:, 2]))),
        "end_position_error_m": rows[-1]["pose_error_m"],
        "end_yaw_error_deg": rows[-1]["yaw_error_deg"],
        "gt_path_length_m": float(np.linalg.norm(np.diff(truth[:, :2], axis=0), axis=1).sum()),
    }


def car_tracks(nusc, samples, key_ticks, count):
    tracks = defaultdict(list)
    for sample, tick in zip(samples, key_ticks, strict=True):
        for token in sample["anns"]:
            ann = nusc.get("sample_annotation", token)
            if ann["category_name"] == "vehicle.car":
                tracks[ann["instance_token"]].append((tick, ann["translation"][:2], int(ann["visibility_token"])))
    dense = [dict() for _ in range(count)]
    for instance, track in tracks.items():
        ticks, xy, _ = zip(*track)
        grid = np.arange(ticks[0], ticks[-1] + 1)
        interpolated = np.column_stack([np.interp(grid, ticks, axis) for axis in np.asarray(xy).T])
        for tick, position in zip(grid, interpolated):
            dense[tick][instance] = position
    return tracks, dense


def detections_world(frames, scene, truth):
    positions = []
    for i, pose in enumerate(truth):
        frame = frames[f"{scene}/t{i:04d}"]
        coords = [box[:3] for box, _, label in detections(frame) if label == "car"]
        lidar = tf(frame["lidar2ego_r"], frame["lidar2ego_t"])
        ego = apply(lidar, np.asarray(coords).reshape(-1, 3))
        positions.append(rotate(ego[:, :2], pose[2]) + pose[:2])
    return positions


def match_cars(dense, det):
    matches = []
    for frame, points in zip(dense, det, strict=True):
        instances = list(frame)
        gt = np.asarray(list(frame.values())).reshape(-1, 2)
        distances = cdist(gt, points)
        rr, cc = linear_sum_assignment(np.where(distances <= 2, distances, 1e5))
        matches.append({instances[r] for r, c in zip(rr, cc) if distances[r, c] <= 2})
    return matches


def slices(nusc, scene, samples, rows, truth, frames):
    key_ticks = [row["tick"] for row in rows if row["token"]]
    assert [row["token"] for row in rows if row["token"]] == [sample["token"] for sample in samples]
    tracks, dense = car_tracks(nusc, samples, key_ticks, len(rows))
    det = {name: detections_world(value, scene, truth) for name, value in frames.items()}
    matched = {name: match_cars(dense, value) for name, value in det.items()}
    events = {"first_sight_beyond_40m": [], "short_occlusion_reappearance": [], "range_exit_false_persistence": []}

    def reacquisition(kind, instance, tick, distance):
        stop = min(len(rows), tick + 3)
        latency = {name: next((offset for offset, at in enumerate(range(tick, stop)) if instance in hits[at]), None)
                   for name, hits in matched.items()}
        events[kind].append(dict(instance=instance, tick=tick, distance_m=distance, latency_ticks=latency))

    for instance, track in tracks.items():
        distance = np.linalg.norm([np.asarray(xy) - truth[tick, :2] for tick, xy, _ in track], axis=1)
        eligible = [vis >= 3 and d <= 50 for (_, _, vis), d in zip(track, distance)]
        visible = [i for i, ok in enumerate(eligible) if ok]
        if visible and track[visible[0]][0] > 0 and distance[visible[0]] > 40:
            i = visible[0]
            reacquisition("first_sight_beyond_40m", instance, track[i][0], distance[i])
        for j, i in zip(visible, visible[1:]):
            if i - j in (2, 3) and track[i][0] - track[j][0] == 5 * (i - j) and all(
                    vis <= 2 and distance[k] <= 50 for k, (_, _, vis) in enumerate(track)
                    if j < k < i):
                reacquisition("short_occlusion_reappearance", instance, track[i][0], distance[i])
        ticks, _, _ = zip(*track)
        for j, (start, end) in enumerate(zip(ticks, ticks[1:])):
            if not eligible[j] or not (distance[j] <= 50 < distance[j + 1]):
                continue
            crossing = next((i for i in range(start + 1, end + 1)
                             if np.linalg.norm(dense[i][instance] - truth[i, :2]) > 50), end)
            post = list(range(crossing, min(crossing + 5, ticks[-1] + 1)))
            if len(post) < 5 or any(np.linalg.norm(dense[i][instance] - truth[i, :2]) <= 50 for i in post):
                continue
            stale = dense[crossing - 1][instance]
            persistence = {}
            for name, positions in det.items():
                count = 0
                for i in post:
                    gt = np.array(list(dense[i].values()))
                    pts = positions[i]
                    near_stale = (np.linalg.norm(pts - stale, axis=1) <= 4) & (
                        np.linalg.norm(pts - truth[i, :2], axis=1) <= 50)
                    unmatched = (cdist(pts, gt) > 2).all(1)
                    count += int((near_stale & unmatched).any())
                persistence[name] = count
            events["range_exit_false_persistence"].append(dict(
                instance=instance, tick=crossing, unmatched_ticks_of_next_five=persistence))
    return events


def measure(nusc, scene, rows, vo, frames):
    scene_row = next(record for record in nusc.scene if record["name"] == scene)
    samples = []
    token = scene_row["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]
    truth = ego_series(nusc, samples, [row["t_us"] for row in rows])
    return {"accuracy": odometry(vo, truth), "detections": slices(nusc, scene, samples, rows, truth, frames),
            "inference": vo}
