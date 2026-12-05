"""Infer three BEVFormer regimes from causal RGB, rig geometry, and camera VO."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from mrv.camera_vo import Camera, CameraOdometry, Exposure, advance
from mrv.carmap import FACES, _clip_face, box_corners_ego
from mrv.nusc import CAMS, tf
from path3_metrics import write_json

MODEL_CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
                 "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
REGIMES = {"single": 0, "temporal-01": 1, "temporal-05": 5}


def read(path):
    return json.loads(path.read_text())


def rig(calib):
    transforms = {name: tf(value["rotation"], value["translation"]) for name, value in calib.items()}
    intrinsics = {name: np.asarray(calib[name]["camera_intrinsic"]) for name in CAMS}
    images, camera_matrices, viewpads = [], [], []
    for name in MODEL_CAMERAS:
        viewpad = np.eye(4)
        viewpad[:3, :3] = intrinsics[name]
        matrix = np.linalg.solve(transforms[name], transforms["LIDAR_TOP"])
        viewpads.append(viewpad)
        camera_matrices.append(matrix)
        images.append(viewpad @ matrix)
    half = np.diag([.5, .5, 1])
    cameras = [Camera(half @ intrinsics[name], transforms[name]) for name in CAMS]
    return cameras, dict(lidar2img=images, lidar2cam=camera_matrices, cam_intrinsic=viewpads)


def paths_and_times(camera_root, row):
    paths = {}
    times = {}
    assert len(row["files"]) == len(row["off_ms"]) == len(CAMS)
    for cam, file, offset in zip(CAMS, row["files"], row["off_ms"]):
        file = Path(file)
        assert len(file.parts) == 3 and file.parts[0] in ("samples", "sweeps")
        assert file.parts[1] == cam and offset <= 0
        paths[cam] = str(camera_root / file)
        times[cam] = row["t_us"] + round(offset * 1000)
    return paths, times


def masked_exposures(paths, times, cameras, frame):
    moving = []
    for box, label in zip(frame["boxes"], frame["labels"]):
        if label in ("barrier", "traffic_cone"):
            continue
        corners, _, _ = box_corners_ego(box, frame["lidar2ego_r"], frame["lidar2ego_t"])
        moving.append(corners.mean(0) + (corners - corners.mean(0)) * 1.20)
    exposures = []
    for name, camera in zip(CAMS, cameras):
        gray = cv2.imread(paths[name], cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if gray is None:
            raise FileNotFoundError(paths[name])
        mask = np.zeros(gray.shape, np.uint8)
        for corners in moving:
            center = camera.camera_to_ego[:3, 3]
            xyz = (corners - center) @ camera.camera_to_ego[:3, :3]
            if (xyz[:, 2] < .2).all():
                continue
            if (xyz[:, 2] >= .2).all():
                points = xyz
            else:
                points = np.concatenate([_clip_face(xyz[list(face)], .2) for face in FACES
                                         if (xyz[list(face), 2] >= .2).any()])
            uv = points @ camera.intrinsic.T
            uv = np.rint(uv[:, :2] / uv[:, 2:]).astype(np.int32)
            cv2.fillConvexPoly(mask, cv2.convexHull(uv), 1)
        dynamic = cv2.dilate(mask, np.ones((17, 17), np.uint8)).astype(bool)
        exposures.append(Exposure(gray, times[name], dynamic))
    return exposures


def save_frame(pb, cfg, lidar, scene, row):
    b = pb["boxes_3d"].tensor.cpu().numpy()
    scores = pb["scores_3d"].cpu().numpy()
    labels = pb["labels_3d"].cpu().numpy()
    keep = scores >= .2
    return dict(scene=scene, boxes=b[keep].round(3).tolist(), scores=scores[keep].round(3).tolist(),
                labels=[cfg.class_names[int(label)] for label in labels[keep]],
                lidar2ego_t=lidar["translation"], lidar2ego_r=lidar["rotation"],
                tick=row["tick"], t_us=row["t_us"], sample_token=row["token"])


class History:
    """A bounded bank of 10 Hz or five interleaved 2 Hz BEV streams."""
    def __init__(self, spacing):
        self.spacing = spacing
        self.frames = {}

    def reset(self):
        self.frames.clear()

    def previous(self, tick, timestamp):
        key = tick % self.spacing
        entry = self.frames.pop(key, None)
        if entry is None:
            return {"scene_token": None, "prev_bev": None}, None
        old_tick, old_ts, state = entry
        if tick - old_tick != self.spacing or abs(timestamp - old_ts - self.spacing * 100_000) > 20_000:
            return {"scene_token": None, "prev_bev": None}, None
        return state, old_tick

    def store(self, tick, timestamp, state):
        self.frames[tick % self.spacing] = tick, timestamp, state


def main():
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet.datasets.pipelines import Compose
    from mmdet3d.core.bbox import get_box_type
    from mmdet3d.models import build_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene")
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()

    camera_root = args.inputs / "rgb"
    assert set(p.name for p in camera_root.iterdir()) == {"samples", "sweeps"}
    assert set(p.name for p in args.inputs.iterdir()) == {"rgb", "rows.json", "rig.json"}
    rows = read(args.inputs / "rows.json")
    calib = read(args.inputs / "rig.json")
    assert [row["tick"] for row in rows] == list(range(len(rows)))
    assert all(b["t_us"] > a["t_us"] for a, b in zip(rows, rows[1:]))
    cameras, matrices = rig(calib)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)

    cfg = Config.fromfile(str(args.config))
    importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
    assert not Path(cfg.data_root).exists() and not Path("data/can_bus").exists()
    assert cfg.input_modality.use_camera and not cfg.input_modality.use_lidar
    pipeline = Compose(cfg.data.test.pipeline)
    box_type, box_mode = get_box_type(cfg.data.test.box_type_3d)
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
    model.cuda().eval()

    def prepare(row):
        paths, times = paths_and_times(camera_root, row)
        record = dict(matrices, img_filename=[paths[name] for name in MODEL_CAMERAS],
                      scene_token=args.scene, sample_idx=f"{args.scene}/t{row['tick']:04d}",
                      box_type_3d=box_type, box_mode_3d=box_mode, can_bus=np.zeros(18))
        record.update({name: [] for name in ("img_fields", "bbox3d_fields", "pts_mask_fields",
                                             "pts_seg_fields", "bbox_fields", "mask_fields", "seg_fields")})
        return pipeline(record), paths, times

    vo = CameraOdometry(cameras)
    pose = np.zeros(3)
    histories = {name: History(spacing) for name, spacing in REGIMES.items() if spacing}
    boxes = {name: {} for name in REGIMES}
    stats = {name: [] for name in REGIMES}
    odometry = []
    start = perf_counter()
    previous_index = None

    def forward(record, batch, name, tick, timestamp):
        meta = deepcopy(record["img_metas"][0].data)
        bus = meta["can_bus"]
        history = histories.get(name)
        if history is None:
            state, prior = {"scene_token": None, "prev_bev": None}, None
        else:
            state, prior = history.previous(tick, timestamp)
            bus[:2] = pose[:2]
            bus[-2:] = pose[2], np.degrees(pose[2])
        model.prev_frame_info = state
        model.video_test_mode = history is not None
        before = perf_counter()
        result = model(return_loss=False, rescale=True, img=[batch.unsqueeze(0)], img_metas=[[meta]])[0]["pts_bbox"]
        torch.cuda.synchronize()
        stats[name].append(perf_counter() - before)
        if history is not None:
            # forward_test mutates the cached grid in place. Each grid is consumed once.
            history.store(tick, timestamp, model.prev_frame_info)
        return result, prior

    with torch.no_grad(), ThreadPoolExecutor(max_workers=1) as cpu:
        pending = cpu.submit(prepare, rows[0])
        for i, row in enumerate(rows):
            tick, timestamp = row["tick"], row["t_us"]
            token = f"{args.scene}/t{tick:04d}"
            record, paths, times = pending.result()
            if i + 1 < len(rows):
                pending = cpu.submit(prepare, rows[i + 1])
            # The upstream backbone squeezes the batch dimension in place.
            batch = record["img"][0].data.cuda()
            torch.cuda.synchronize()
            result, _ = forward(record, batch, "single", tick, timestamp)
            baseline = save_frame(result, cfg, calib["LIDAR_TOP"], args.scene, row)
            boxes["single"][token] = baseline
            vo_start = perf_counter()
            motion, gates = vo.update(timestamp, masked_exposures(paths, times, cameras, baseline))
            if motion is None or (previous_index is not None and tick != previous_index + 1):
                for history in histories.values():
                    history.reset()
            else:
                pose = advance(pose, motion)
            entry = dict(gates, tick=tick, t_us=timestamp, delta=motion.tolist() if motion is not None else None,
                         pose=pose.tolist(), cpu_seconds=perf_counter() - vo_start, history={})
            for name in histories:
                result, prior = forward(record, batch, name, tick, timestamp)
                boxes[name][token] = save_frame(result, cfg, calib["LIDAR_TOP"], args.scene, row)
                entry["history"][name] = prior
            odometry.append(entry)
            previous_index = tick
            if i % 25 == 0:
                print(args.scene, tick, gates, entry["history"], flush=True)
    elapsed = perf_counter() - start
    for name, frames in boxes.items():
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / f"{args.scene}-boxes.json", frames)
    odometry_dir = args.out / "odometry"
    odometry_dir.mkdir(parents=True, exist_ok=True)
    write_json(odometry_dir / f"{args.scene}.json", {
        "rows": odometry, "camera_only_inputs": ["rgb", "rows.json", "rig.json"],
        "inputs_sha256": {name: sha256(args.inputs / name) for name in ("rows.json", "rig.json")},
        "checkpoint_sha256": sha256(args.checkpoint), "config_sha256": sha256(args.config),
        "camera_order": MODEL_CAMERAS, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "forward_seconds": {name: sum(values[1:]) for name, values in stats.items()},
        "forward_ticks": len(rows) - 1, "total_pipeline_seconds": elapsed,
    })
    print("DONE", args.scene, len(rows), f"{elapsed:.1f}s", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    main()
