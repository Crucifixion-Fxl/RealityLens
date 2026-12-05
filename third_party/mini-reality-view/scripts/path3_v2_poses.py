"""Camera-only Phase 1 detections, tracked prop poses, and sun heading."""
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

import path3_mesh_control as mesh

BARRIER_BOUNDS = (.924, 1.607, 1.609)
STRIDE_M = 1.4


@dataclass
class Detection(mesh.Observation):
    score: float


def barrier_geometry(corners):
    edges = corners[[1, 3], :2] - corners[0, :2]
    lengths = np.linalg.norm(edges, axis=1)
    long_edge = edges[np.argmax(lengths)]
    return math.atan2(long_edge[1], long_edge[0]), tuple(sorted(lengths))


def footprint(xy, yaw, size):
    short, long = np.asarray(size[:2]) / 2
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    across = np.array([-forward[1], forward[0]])
    return np.asarray(xy) + np.outer([-long, long, long, -long], forward) + np.outer(
        [-short, -short, short, short], across)


def suppress_barriers(items):
    from shapely.geometry import Polygon

    ranked = sorted((i for i, d in enumerate(items) if d.asset == "barrier"),
                    key=lambda i: -items[i].score)
    keep = []
    accepted = set()
    for i in ranked:
        d = items[i]
        box = Polygon(footprint(d.xy, d.yaw, d.size))
        if not box.is_valid or not box.area:
            raise ValueError(f"Invalid barrier footprint at {d.xy}")
        for other in keep:
            overlap = box.intersection(other).area
            if overlap > .35 * (box.area + other.area - overlap):
                break
        else:
            keep.append(box)
            accepted.add(i)
    return [d for i, d in enumerate(items) if d.asset != "barrier" or i in accepted]


def observations(scene, rows):
    from pyquaternion import Quaternion

    from mrv.carmap import box_corners_ego
    from path3_control import detections

    frames = mesh.read(mesh.M1 / f"{scene}-boxes.json")
    for row in rows:
        tick = row["tick"]
        frame = frames[f"{scene}/t{tick:04d}"]
        assert frame["t_us"] == row["t_us"]
        r, trans = frame["lidar2ego_r"], frame["lidar2ego_t"]
        rotation = Quaternion(r).rotation_matrix
        items = []
        for box, score, label in detections(frame):
            corners, yaw, _ = box_corners_ego(box, r, trans, conv=frame.get("yaw_conv", "mmdet3d"))
            size = tuple(box[3:6])
            asset = mesh.ASSET[label]
            if asset == "barrier":
                yaw, sides = barrier_geometry(corners)
                size = (*sides, box[5])
            velocity = (rotation @ np.r_[box[7:9], 0])[:2]
            speed = np.linalg.norm(velocity)
            velocity *= min(1., 40 / max(speed, 1e-6))
            items.append(Detection(asset, corners[:4, :2].mean(0), yaw, size, velocity, score))
        yield tick, suppress_barriers(items)


def pose_frames(ticks):
    state = {}
    for tick, current, missing in mesh.track_frames(ticks):
        poses = []
        state = {p.id: state[p.id] for p in current + missing if p.id in state}
        for p in current:
            d = p.detection
            yaw, sizes, phase = state.get(p.id, (d.yaw, deque(maxlen=5), 0.))
            if d.asset == "barrier":
                delta = math.remainder(d.yaw - yaw, math.pi)
                yaw += mesh.adaptive_gain(abs(delta), math.radians(12), math.radians(30), .22, .75) * delta
                sizes.append(d.size)
            else:
                yaw = p.yaw
            if d.asset == "pedestrian":
                # BEVFormer predicts ground velocity in LIDAR_TOP axes. The tracker's velocity
                # is ego-relative and only used for association and positional smoothing.
                speed = np.linalg.norm(d.velocity)
                if p.hits > 1 and .3 < speed <= 8:
                    phase = (phase + speed / (10 * STRIDE_M)) % 1.
            state[p.id] = yaw, sizes, phase
        for p in current + [p for p in missing if p.hits >= 2 and tick - p.tick <= mesh.RENDER_AGE]:
            yaw, sizes, phase = state[p.id]
            xy = p.xy if tick == p.tick else p.predict(tick)
            size = np.median(sizes, axis=0) if sizes else p.detection.size
            poses.append([p.model, *xy, yaw, *size, p.id, phase, p.detection.score])
        yield tick, poses


def sun_headings(rows, calib):
    """Estimate incremental heading from static road features in causal front RGB."""
    import cv2
    from pyquaternion import Quaternion

    rotation = Quaternion(calib["rotation"]).rotation_matrix
    camera = np.asarray(calib["translation"])
    inverse_k = np.linalg.inv(calib["camera_intrinsic"])
    scale = 2  # Track at half resolution.
    root = Path("data/nuscenes_full")

    def ground(pixels):
        ray = np.c_[pixels.reshape(-1, 2) * scale, np.ones(len(pixels))] @ (rotation @ inverse_k).T
        distance = -camera[2] / np.minimum(ray[:, 2], -1e-6)
        xy = camera[:2] + ray[:, :2] * distance[:, None]
        return xy, (xy[:, 0] > 3.5) & (xy[:, 0] < 21.)

    cv2.setNumThreads(1)
    previous = previous_file = mask = None
    heading = 0.
    for row in rows:
        file = row["files"][1]
        assert "/CAM_FRONT/" in file
        if file == previous_file:
            yield heading, None
            continue
        image = cv2.imread(str(root / file), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if image is None:
            raise FileNotFoundError(root / file)
        if mask is None:
            y, x = np.indices(image.shape)
            _, valid = ground(np.stack((x.ravel(), y.ravel()), axis=-1))
            mask = valid.reshape(image.shape).astype(np.uint8) * 255
        inlier_count = None
        if previous is not None:
            inlier_count = 0
            points = cv2.goodFeaturesToTrack(previous, 450, .015, 7, mask=mask)
            if points is not None and len(points) >= 12:
                moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, image, points, None)
                back, ok_back, _ = cv2.calcOpticalFlowPyrLK(image, previous, moved, None)
                consistent = ((ok & ok_back).ravel() > 0) & (np.linalg.norm(back - points, axis=2).ravel() < 1)
                src, src_ok = ground(points[consistent])
                dst, dst_ok = ground(moved[consistent])
                valid = src_ok & dst_ok
                if valid.sum() >= 12:
                    motion, inliers = cv2.estimateAffinePartial2D(src[valid], dst[valid], ransacReprojThreshold=.22)
                    if motion is not None:
                        support = int(inliers.sum())
                        yaw = math.atan2(motion[1, 0], motion[0, 0])
                        similarity_scale = math.hypot(motion[1, 0], motion[0, 0])
                        if support >= max(12, .35 * valid.sum()) and abs(yaw) < .18 and .9 < similarity_scale < 1.1:
                            heading -= yaw
                            inlier_count = support
        yield heading, inlier_count
        previous, previous_file = image, file


def prepare(scene, run):
    from path3_metrics import write_json

    rows = mesh.read(mesh.SEALED / "stage1_manifest.json")[scene]
    assert [r["tick"] for r in rows] == list(range(len(rows)))
    calib = mesh.read(mesh.M1 / f"{scene}_calib.json")["CAM_FRONT"]
    frames = {tick: {"poses": poses, "heading": heading, "heading_inliers": support}
              for (tick, poses), (heading, support) in zip(
                  pose_frames(observations(scene, rows)), sun_headings(rows, calib), strict=True)}
    baseline = mesh.read(Path("runs/path3_empty_s2/unanchored-smooth/poses") / f"{scene}.json")
    for tick, frame in frames.items():
        expected = [p for p in baseline[str(tick)] if p[0] in mesh.VEHICLE_SIZES]
        actual = [p[:7] for p in frame["poses"] if p[0] in mesh.VEHICLE_SIZES]
        assert [p[0] for p in actual] == [p[0] for p in expected], (scene, tick)
        np.testing.assert_allclose([p[1:] for p in actual], [p[1:] for p in expected],
                                   atol=1e-9, rtol=0, err_msg=f"{scene} t{tick:04d}")
    write_json(run / "poses" / f"{scene}.json", frames)
