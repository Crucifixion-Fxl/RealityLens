"""Render uncropped TPV controls from per-tick camera RGB and BEVFormer detections."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
import torch

from mrv import carmap
from mrv.nusc import CAMS
from path3_s2_integrity import bind, json_sha, seal, sha256, verify_series

PALETTE = {
    "car": (78, 155, 214), "truck": (60, 104, 158), "bus": (222, 149, 52),
    "trailer": (85, 113, 142), "construction_vehicle": (171, 117, 54),
    "pedestrian": (225, 172, 93), "motorcycle": (165, 93, 179),
    "bicycle": (76, 160, 128), "traffic_cone": (242, 110, 45), "barrier": (196, 190, 154),
    "ego": (206, 47, 46), "ego_cabin": (170, 43, 45),
}
SHADES = np.array([0.55, 1.08, 0.78, 0.88, 0.69, 0.83])
VEHICLES = {"car", "truck", "bus", "trailer", "construction_vehicle"}
ROAD_MODEL = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
H, W = carmap.H, carmap.W
CHASSIS_HEIGHT = .537


def ground_grid():
    v, u = np.indices((H, W), dtype=np.float32) + 0.5
    right, up = (u - W / 2) / carmap._f, (H / 2 - v) / carmap._f
    ray_z = -carmap._sp + up * carmap._cp
    depth = np.divide(-(2.4 + CHASSIS_HEIGHT), ray_z, out=np.full_like(ray_z, np.inf), where=ray_z < -1e-5)
    z = np.where(np.isfinite(depth), depth, 0)
    ground = np.stack([-7.5 + z * (carmap._cp + up * carmap._sp), -z * right, np.zeros_like(z)], -1)
    return ground, depth


GROUND, DEPTH = ground_grid()


def road_projection(calib, *, min_incidence=.035, max_distance=45):
    """Inverse-map the chase ground pixels into a fixed calibrated rig camera."""
    rel = GROUND - np.asarray(calib["translation"])
    cam = rel @ Quaternion(calib["rotation"]).rotation_matrix
    z = cam[..., 2]
    uvd = cam @ np.asarray(calib["camera_intrinsic"]).T
    uv = uvd[..., :2] / np.maximum(z[..., None], 0.1)
    distance = np.maximum(np.linalg.norm(rel, axis=-1), .01)
    incidence = -rel[..., 2] / distance
    weight = np.where((z > 0.2) & (incidence >= min_incidence) & (distance <= max_distance) & np.isfinite(DEPTH),
                      (np.maximum(z, 0) / distance) ** 5, 0)
    return uv.astype(np.float32), weight.astype(np.float32)


def compose_road(images, road_probabilities, projections):
    import cv2

    color = np.zeros((H, W, 3), np.float32)
    weights = np.zeros((H, W), np.float32)
    for image, probability, (uv, view_weight) in zip(images, road_probabilities, projections):
        grid = uv * np.array([probability.shape[1] / image.width, probability.shape[0] / image.height], dtype=np.float32)
        confidence = cv2.remap(probability, grid[..., 0] - .5, grid[..., 1] - .5, cv2.INTER_LINEAR)
        rgb = cv2.remap(np.asarray(image), uv[..., 0] - .5, uv[..., 1] - .5, cv2.INTER_LINEAR)
        valid = (uv[..., 0] >= .5) & (uv[..., 0] < image.width - .5) & (uv[..., 1] >= .5) & (uv[..., 1] < image.height - .5)
        w = view_weight * np.clip((confidence - .70) / .20, 0, 1) * valid
        color += rgb * w[..., None]
        weights += w
    result = np.empty((H, W, 3), dtype=np.uint8)
    result[:] = (174, 194, 202)
    result[np.isfinite(DEPTH)] = (76, 78, 80)
    covered = weights > 0
    result[covered] = np.round(color[covered] / weights[covered, None]).clip(0, 255).astype(np.uint8)
    return result


def detections(frame, threshold=.3):
    by_geometry = {}
    for box, score, label in zip(frame["boxes"], frame["scores"], frame["labels"], strict=True):
        if score < threshold:
            continue
        # BEVFormer may emit multiple classes from one query with the same geometry.
        geometry = tuple(box[:7])
        if geometry not in by_geometry or score > by_geometry[geometry][1]:
            by_geometry[geometry] = box, score, label
    return by_geometry.values()


def object_layers(frame, threshold=.3):
    depth = DEPTH.copy() + .12
    ids = np.full((H, W), -1, np.int32)
    labels = []
    for box, _, label in detections(frame, threshold):
        corners, _, _ = carmap.box_corners_ego(
            box, frame["lidar2ego_r"], frame["lidar2ego_t"], conv=frame.get("yaw_conv", "mmdet3d"))
        corners[:4, 2] = 0.0
        corners[4:, 2] = box[5]
        carmap.paint_box(depth, ids, corners, len(labels), crop=0, shade_faces=True)
        labels.append(label)
    for box, label in (([-.05, 0, 0, 1.95, 4.8, .47, -np.pi / 2], "ego"),
                       ([-.2, 0, .43, 1.54, 2.10, .36, -np.pi / 2], "ego_cabin")):
        corners, _, _ = carmap.box_corners_ego(box, [1, 0, 0, 0], [0, 0, 0], conv="carmap")
        carmap.paint_box(depth, ids, corners, len(labels), crop=0, shade_faces=True)
        labels.append(label)
    return ids, labels


def render_background_and_objects(background, ids, labels):
    table = np.clip(np.asarray([PALETTE[label] for label in labels])[:, None, :] * SHADES[None, :, None], 0, 255)
    for i, label in enumerate(labels):
        if label in VEHICLES:
            table[i, 5] = 0.65 * table[i, 1] + 0.35 * np.array([246, 235, 201])
            table[i, 3] = 0.60 * table[i, 3] + 0.40 * np.array([181, 42, 42])
    mask = ids >= 0
    background[mask] = table.reshape(-1, 3)[ids[mask]].astype(np.uint8)
    return background


def check_geometry():
    corners, _, _ = carmap.box_corners_ego([-7, 0, .1, 2.2, 4.5, 1.5, -np.pi / 2],
                                          [1, 0, 0, 0], [0, 0, 0], conv="carmap")
    z, ids = np.full((H, W), np.inf), np.full((H, W), -1)
    assert np.min(carmap.chase_coordinates(corners)[:, 2]) < .2
    carmap.paint_box(z, ids, corners, 0, crop=0)
    assert (ids == 0).any() and z[ids == 0].min() >= .2 - 1e-7
    # carmap.project takes chassis coordinates, while the real-camera homographies take road coordinates.
    ground, _ = carmap.project(GROUND[224, 192][None] - [0, 0, CHASSIS_HEIGHT], crop=0)
    np.testing.assert_allclose(ground[0], [192.5, 224.5], atol=1e-4)


@torch.inference_mode()
def render(args):
    if args.road:
        paint_controls(args)
    else:
        prepare_roads(args, output_controls=True)


@torch.inference_mode()
def prepare_roads(args, output_controls=False):
    from huggingface_hub import snapshot_download
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    snapshot = Path(snapshot_download(ROAD_MODEL, local_files_only=True))
    processor = SegformerImageProcessor.from_pretrained(snapshot, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(snapshot, local_files_only=True).cuda().half().eval()
    assert model.config.id2label[0].lower() == "road"
    @lru_cache(maxsize=24)
    def image(file):
        with Image.open(args.data / file) as source:
            return source.convert("RGB")

    manifest = json.loads((args.root / "stage1_manifest.json").read_text())
    scenes = [args.scene] if args.scene else args.scenes.read_text().split()
    for scene in scenes:
        rows = manifest[scene]
        calibs = json.loads((args.root / f"{scene}_calib.json").read_text())
        projections = [road_projection(calibs[cam]) for cam in CAMS]
        boxes = json.loads(args.boxes.read_text()) if output_controls else None
        out = (args.controls if output_controls else args.road) / scene
        bind(out, {"road_model": ROAD_MODEL, "road_revision": snapshot.name, "rows": json_sha(rows),
                   "calibration": json_sha(calibs), "renderer": sha256(Path(__file__)),
                   "projection": sha256(Path(carmap.__file__)), "threshold": args.threshold,
                   "boxes": sha256(args.boxes) if output_controls else None})
        files = []
        for i, row in enumerate(rows):
            key = f"t{row['tick']:04d}"
            path = out / f"{key}.png"
            files.append(path)
            if valid_png(path):
                continue
            images = [image(file) for file in row["files"]]
            x = processor(images=images, size={"width": 800, "height": 448}, return_tensors="pt").pixel_values.cuda().half()
            logits = model(pixel_values=x).logits.float()
            road = torch.nn.functional.interpolate(logits, size=(448, 800), mode="bilinear", align_corners=False).softmax(1)[:, 0]
            rgb = compose_road(images, road.cpu().numpy(), projections)
            if boxes is not None:
                frame = boxes[f"{scene}/{key}"]
                assert frame["t_us"] == row["t_us"]
                rgb = render_background_and_objects(rgb, *object_layers(frame, args.threshold))
            write_png(path, rgb)
            if i % 25 == 0:
                print(scene, row["tick"], flush=True)
        seal(out, files)


def valid_png(path):
    try:
        with Image.open(path) as image:
            if (image.mode, image.size) != ("RGB", (W, H)):
                return False
            image.verify()
    except (OSError, SyntaxError):
        return False
    return True


def write_png(path, rgb):
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    Image.fromarray(rgb).save(tmp, format="PNG", compress_level=2)
    tmp.replace(path)


def paint_controls(args):
    scene = args.scene
    rows = json.loads((args.root / "stage1_manifest.json").read_text())[scene]
    boxes = json.loads(args.boxes.read_text())
    out = args.controls / scene
    road = args.road / scene
    names = [f"t{row['tick']:04d}.png" for row in rows]
    road_digest = verify_series(road, names)
    bind(out, {"road": road_digest, "boxes": sha256(args.boxes), "rows": json_sha(rows),
               "renderer": sha256(Path(__file__)), "projection": sha256(Path(carmap.__file__)),
               "threshold": args.threshold})
    for row in rows:
        key = f"t{row['tick']:04d}"
        frame = boxes[f"{scene}/{key}"]
        assert frame["t_us"] == row["t_us"]
        path = out / f"{key}.png"
        if not valid_png(path):
            with Image.open(road / f"{key}.png") as image:
                rgb = render_background_and_objects(np.array(image), *object_layers(frame, args.threshold))
            write_png(path, rgb)
    seal(out, [out / name for name in names])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/path3_m1"))
    p.add_argument("--scene")
    p.add_argument("--scenes", type=Path)
    p.add_argument("--boxes", type=Path)
    p.add_argument("--controls", type=Path)
    p.add_argument("--road", type=Path)
    p.add_argument("--threshold", type=float, default=.3)
    p.add_argument("--data", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    check_geometry()
    if not args.self_test:
        if args.scenes:
            assert args.road and not args.scene and not args.boxes
            prepare_roads(args)
        else:
            assert args.scene and args.boxes
            args.controls = args.controls or args.root / "controls-grounded"
            render(args)
