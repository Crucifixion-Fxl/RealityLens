"""Project single-frame MapTRv2 vectors from the fixed nuScenes camera rig."""
import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.datasets.pipelines import Compose
from mmdet3d.models import build_model

from mrv import carmap
from mrv.nusc import CAMS, apply, tf

CONFIG = Path("projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py")
CHECKPOINT_URL = "https://drive.google.com/file/d/1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww/view"
MODEL_CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
                 "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
FRAMES = (("scene-0274", 35), ("scene-0098", 95))
COLORS = {"divider": (0, 230, 255), "ped_crossing": (255, 180, 0), "boundary": (255, 0, 235)}
SCORE_THRESHOLD = .30
NEAR = .20
CHASSIS_HEIGHT = .537  # Match the MetaDrive chassis in path3_mesh_control.py.
TPV_ROAD = Path("runs/path3_empty_s2/val-sealed/road")


def rig_record(data, scene, row, calibrations):
    assert len(row["files"]) == len(row["off_ms"]) == len(CAMS)
    assert max(row["off_ms"]) <= 0, (scene, row["tick"], row["off_ms"])
    paths = {cam: str(data / file) for cam, file in zip(CAMS, row["files"])}
    lidar = calibrations["LIDAR_TOP"]
    lidar_to_ego = tf(lidar["rotation"], lidar["translation"])
    camera_to_ego, intrinsics, lidar_to_image = {}, {}, {}
    for cam in MODEL_CAMERAS:
        calib = calibrations[cam]
        camera_to_ego[cam] = tf(calib["rotation"], calib["translation"])
        intrinsics[cam] = np.eye(4)
        intrinsics[cam][:3, :3] = calib["camera_intrinsic"]
        lidar_to_camera = np.linalg.solve(camera_to_ego[cam], lidar_to_ego)
        lidar_to_image[cam] = intrinsics[cam] @ lidar_to_camera
    record = {
        "img_filename": [paths[cam] for cam in MODEL_CAMERAS],
        "lidar2img": list(lidar_to_image.values()),
        "camera2ego": list(camera_to_ego.values()),
        "camera_intrinsics": list(intrinsics.values()),
        "lidar2ego": lidar_to_ego,
        "scene_token": scene,
        "can_bus": np.zeros(18, dtype=np.float32),
    }
    return record, paths, camera_to_ego, intrinsics


def ground_points(lidar_xy, lidar_to_ego):
    rotation, translation = lidar_to_ego[:3, :3], lidar_to_ego[:3, 3]
    lidar_z = -(lidar_xy @ rotation[2, :2] + translation[2]) / rotation[2, 2]
    ego = apply(lidar_to_ego, np.column_stack((lidar_xy, lidar_z)))
    np.testing.assert_allclose(ego[:, 2], 0, atol=1e-6)
    return ego


def check_axes(lidar_to_ego, camera_to_ego):
    origin, right, front = ground_points(np.array([[0., 0.], [5., 0.], [0., 5.]]), lidar_to_ego)
    assert right[1] < origin[1] - 4.9 and front[0] > origin[0] + 4.9
    probes = np.array([[15., 2., 0.], [15., -2., 0.]])
    front_camera = apply(np.linalg.inv(camera_to_ego["CAM_FRONT"]), probes)
    assert (front_camera[:, 2] > 0).all()
    assert front_camera[0, 0] / front_camera[0, 2] < front_camera[1, 0] / front_camera[1, 2]
    chase_uv, chase_depth = carmap.project(probes - [0, 0, CHASSIS_HEIGHT], crop=0)
    assert (chase_depth > 0).all() and chase_uv[0, 0] < 256 < chase_uv[1, 0]


def paint(image, vectors, camera_coords, intrinsic, thickness):
    height, width = image.shape[:2]
    for vector in reversed(vectors):
        if vector["score"] < SCORE_THRESHOLD:
            continue
        points = camera_coords(np.asarray(vector["ego_xyz_m"]))
        for a, b in zip(points[:-1], points[1:]):
            if max(a[2], b[2]) < NEAR:
                continue
            if a[2] < NEAR:
                a = a + (b - a) * ((NEAR - a[2]) / (b[2] - a[2]))
            if b[2] < NEAR:
                b = b + (a - b) * ((NEAR - b[2]) / (a[2] - b[2]))
            segment = np.array([a, b]) @ intrinsic.T
            pixels = np.rint(segment[:, :2] / segment[:, 2:]).astype(int)
            visible, start, end = cv2.clipLine((0, 0, width, height), *map(tuple, pixels))
            if visible:
                cv2.line(image, start, end, COLORS[vector["class"]], thickness, cv2.LINE_AA)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def save_overlays(out, tag, road_path, vectors, paths, camera_to_ego, intrinsics):
    tiles = []
    for cam in CAMS:
        image = cv2.imread(paths[cam])
        ego_to_camera = np.linalg.inv(camera_to_ego[cam])
        paint(image, vectors, lambda points: apply(ego_to_camera, points), intrinsics[cam][:3, :3], 4)
        write_image(out / f"{tag}_{cam}.png", image)
        tile = cv2.resize(image, (512, 288), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, cam, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    legend = np.zeros((38, grid.shape[1], 3), dtype=np.uint8)
    for index, (label, color) in enumerate(COLORS.items()):
        cv2.putText(legend, label, (16 + index * 178, 25), cv2.FONT_HERSHEY_SIMPLEX, .64, color, 2, cv2.LINE_AA)
    write_image(out / f"{tag}_rig.jpg", np.vstack([grid, legend]))

    chase = cv2.imread(str(road_path))
    assert chase is not None and chase.shape[:2] == (288, 512), road_path
    chase_K = np.array([[carmap._f, 0, 256], [0, carmap._f, 144], [0, 0, 1]])
    paint(chase, vectors, lambda points: carmap.chase_coordinates(points - [0, 0, CHASSIS_HEIGHT]), chase_K, 2)
    write_image(out / f"{tag}_tpv.png", chase)


def infer(model, batch, meta):
    assert np.count_nonzero(meta["can_bus"]) == 0
    inputs = batch.unsqueeze(0)
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        result = model(return_loss=False, rescale=True, img=[inputs], img_metas=[[meta]])
    torch.cuda.synchronize()
    return result[0]["pts_bbox"], (perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scene")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    m1 = args.root / "runs/path3_m1"
    manifest = json.loads((m1 / "stage1_manifest.json").read_text())
    if bool(args.scene) != bool(args.output):
        parser.error("--scene and --output must be supplied together")
    out = args.output or args.root / "runs/v2_phase2_prep"
    out.mkdir(parents=True, exist_ok=True)

    cfg = Config.fromfile(str(CONFIG))
    importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
    assert cfg.queue_length == 1 and not cfg.model.video_test_mode
    assert cfg.input_modality.use_camera and not cfg.input_modality.use_lidar
    cfg.model.pretrained = None
    transformer = cfg.model.pts_bbox_head.transformer
    transformer.use_can_bus = transformer.use_shift = transformer.rotate_prev_bev = False
    assert transformer.encoder.type == "LSSTransform"
    pipeline = Compose(cfg.test_pipeline)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    checkpoint = load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
    epoch = checkpoint["meta"]["epoch"]
    assert epoch == 24, epoch
    assert "nuscenes_map_infos_temporal_train.pkl" in checkpoint["meta"]["config"]
    del checkpoint
    model.cuda().eval()

    notes = {
        "environment": sys.prefix,
        "checkpoint_url": CHECKPOINT_URL,
        "checkpoint_sha256": subprocess.check_output(["sha256sum", str(args.checkpoint)], text=True).split()[0],
        "checkpoint_epoch": epoch,
        "checkpoint_training_split": "nuScenes train (embedded checkpoint config)",
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "upstream_config": str(CONFIG),
        "upstream_compatibility": "Skip eager registration of the two Argoverse datasets on legacy NumPy.",
        "config_diffs": {"queue_length": 1, "video_test_mode": False, "batch_size": 1,
                         "pretrained": None, "transformer.use_can_bus": False, "transformer.use_shift": False,
                         "transformer.rotate_prev_bev": False,
                         "inputs": "Camera RGB, fixed sensor calibration, synthetic 18-element zero CAN"},
        "hardware": {"host": subprocess.check_output(["hostname", "-s"], text=True).strip(),
                     "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__},
        "axis_conventions": {
            "decoded": "Local LiDAR meters, +x right, +y forward, +z up, right-handed",
            "ego": "Fixed lidar2ego calibration. +x forward, +y left, +z up, right-handed. Lift 2D points to ego z=0.",
            "camera": "Fixed camera2ego inverse, +x image right, +y image down, +z optical depth. Native intrinsics.",
            "chase": "Ego ground z=0 becomes chassis-local z=-0.537 m. carmap projection, 512x288, no crop.",
            "metadrive": "Chassis axes (right, forward, up): (-ego_y, ego_x, ego_z - 0.537 m).",
        },
        "synthetic_axis_checks": "Ground transform, front camera and chase left/right checks passed.",
        "overlay_min_score": SCORE_THRESHOLD,
        "manifest_sha256": hashlib.sha256((m1 / "stage1_manifest.json").read_bytes()).hexdigest(),
        "frames": {},
    }
    frames = FRAMES if args.scene is None else [
        (args.scene, row["tick"]) for row in manifest[args.scene]]
    inputs = {}
    for scene in {scene for scene, _ in frames}:
        calib = json.loads((m1 / f"{scene}_calib.json").read_text())
        road_source = json.loads((args.root / TPV_ROAD / scene / "input.json").read_text())
        for key, value in (("rows", manifest[scene]), ("calibration", calib)):
            digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            assert road_source[key] == digest, (scene, key)
        rows = {row["tick"]: row for row in manifest[scene]}
        assert len(rows) == len(manifest[scene])
        inputs[scene] = rows, calib
    if args.scene:
        assert "RTX A6000" in notes["hardware"]["gpu"]
        assert notes["checkpoint_sha256"] == "f143106dd60da13af9f1462aec0006ebd834fec6da9a2571b9a7a414e305a1dc"
        assert notes["upstream_commit"] == "e03f097abef19e1ba3fed5f471a8d80fbfa0a064"
        (out / "notes.json").unlink(missing_ok=True)
    for scene, tick in frames:
        tag = f"{scene}_t{tick:04d}"
        rows, calib = inputs[scene]
        row = rows[tick]
        start = perf_counter()
        record, paths, camera_to_ego, intrinsics = rig_record(args.root / "data/nuscenes_full", scene, row, calib)
        check_axes(record["lidar2ego"], camera_to_ego)
        processed = pipeline(record)
        batch = processed["img"][0].data.cuda()
        meta = processed["img_metas"][0].data
        assert batch.shape == (6, 3, 480, 800)
        assert not any("global" in key or key.startswith("gt_") for key in meta)
        torch.cuda.synchronize()
        input_ms = (perf_counter() - start) * 1000
        if not notes["frames"]:
            _, notes["first_forward_ms"] = infer(model, batch, meta)
        decoded, elapsed = infer(model, batch, meta)
        vectors = []
        for points, label, score in zip(decoded["pts_3d"], decoded["labels_3d"], decoded["scores_3d"]):
            xy = points.numpy()
            assert xy.shape == (20, 2) and np.isfinite(xy).all()
            ego = ground_points(xy, record["lidar2ego"])
            vectors.append({"class": cfg.map_classes[int(label)], "score": float(score),
                            "lidar_xy_m": xy.tolist(), "ego_xyz_m": ego.tolist()})
        assert vectors
        counts = Counter(vector["class"] for vector in vectors)
        visible = Counter(vector["class"] for vector in vectors if vector["score"] >= SCORE_THRESHOLD)
        path = out / f"{tag}_vectors.json"
        pending = path.with_suffix(".partial")
        pending.write_text(json.dumps(vectors) + "\n")
        pending.replace(path)
        road_path = TPV_ROAD / f"{scene}/t{tick:04d}.png"
        if args.scene is None:
            save_overlays(out, tag, args.root / road_path,
                          vectors, paths, camera_to_ego, intrinsics)
        notes["frames"][tag] = {
            "input_ms": input_ms, "forward_and_decode_ms": elapsed,
            "decoded_counts": {name: counts[name] for name in COLORS},
            "overlay_counts": {name: visible[name] for name in COLORS},
            "tpv_camera_only_road_background": str(road_path),
            "camera_files": dict(zip(CAMS, row["files"])),
            "camera_offsets_ms": dict(zip(CAMS, row["off_ms"])),
        }
        if args.scene is None or tick % 25 == 0:
            print(tag, input_ms, elapsed, counts, flush=True)
    (out / "notes.json").write_text(json.dumps(notes, indent=2) + "\n")


if __name__ == "__main__":
    main()
