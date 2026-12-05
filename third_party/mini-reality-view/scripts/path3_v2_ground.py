"""Project fixed-rig camera semantics and paint evidence onto a metric ego grid."""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mrv.nusc import CAMS, tf
from path3_s2_integrity import bind, json_sha, read, seal, sha256, verify_series

CELL = .15
REACH = 48
SIZE = round(2 * REACH / CELL)
M1 = Path("runs/path3_m1")
DATA = Path("data/nuscenes_full")
PHASE1 = Path("runs/v2_phase1")
ROAD_MODEL = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
IMAGE_SIZE = (800, 448)
# Cityscapes classes with no ground-surface evidence behind them.
OCCLUDERS = (2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18)
OTHER_GROUND = (1, 9)


def grid():
    x, y = (np.indices((SIZE, SIZE), dtype=np.float32) + .5) * CELL - REACH
    return np.stack((x, y, np.zeros_like(x)), axis=-1)


def pixels(camera, points, native_size):
    xyz = points @ camera[:3, :3].T + camera[:3, 3]
    depth = xyz[..., 2]
    uv = xyz[..., :2] / np.maximum(depth[..., None], .15)
    return (uv + .5) * (np.asarray(IMAGE_SIZE) / native_size) - .5, depth


def camera_grid(calib, native_size, ground):
    transform = tf(calib["rotation"], calib["translation"])
    camera = np.linalg.inv(transform)[:3]
    projection = np.asarray(calib["camera_intrinsic"]) @ camera
    uv, depth = pixels(projection, ground, native_size)
    rel = ground - transform[:3, 3]
    distance = np.linalg.norm(rel, axis=-1)
    incidence = -rel[..., 2] / distance
    front = np.clip(depth / distance, 0, 1)
    valid = (depth > .15) & (incidence >= .026) & (distance <= 49)
    valid &= (uv >= .0).all(-1) & (uv < np.asarray(IMAGE_SIZE) - 1).all(-1)
    # Downweight grazing, distant evidence while giving side cameras an independent vote.
    weight = front ** 2 * np.sqrt(incidence.clip(0, .25)) / (.25 ** .5 * (1 + (distance / 24) ** 2))
    return projection, np.where(valid[..., None], uv, -10).astype(np.float32), (weight * valid).astype(np.float32)


def occluder_boxes(frame):
    corner_xyz = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (0, 1)])
    boxes = []
    for _, x, y, yaw, width, length, height, *_ in frame["poses"]:
        c, s = np.cos(yaw), np.sin(yaw)
        forward = np.array([c, s])
        left = np.array([-s, c])
        xy = (corner_xyz[:, :1] * (length + .16) * forward
              + corner_xyz[:, 1:2] * (width + .16) * left + [x, y])
        boxes.append(np.column_stack((xy, corner_xyz[:, 2] * (height + .1))))
    return np.asarray(boxes).reshape(-1, 8, 3)


def occlusion_mask(projection, native_size, boxes):
    mask = np.zeros(IMAGE_SIZE[::-1], np.uint8)
    projected, depths = pixels(projection, boxes, native_size)
    for uv, depth in zip(projected, depths, strict=True):
        if depth.max() <= .15:
            continue
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def fuse(cameras, observations, boxes):
    evidence = np.zeros((SIZE, SIZE, 3), np.float32)
    vote = np.zeros((SIZE, SIZE), np.float32)
    paint = np.zeros((SIZE, SIZE, 3), np.float32)
    for (projection, uv, weight), (native_size, color, probability) in zip(cameras, observations, strict=True):
        masked = occlusion_mask(projection, native_size, boxes)
        # A pole or a box covering this pixel contributes unknown mass only.
        probability = probability.copy()
        probability[masked > 0] = (0, 0, 1)
        p = cv2.remap(probability, uv, None, cv2.INTER_LINEAR)
        evidence += weight[..., None] * p
        vote += weight
        # Select the clearest camera for marking color. Blending cameras erases narrow lane paint.
        support = weight * p[..., 0]
        best = support > paint[..., 2]
        if best.any():
            sample = cv2.remap(color, uv, None, cv2.INTER_LINEAR).astype(np.float32) / 255
            r, g, b = np.moveaxis(sample, -1, 0)
            paint[best] = np.column_stack(((.2126*r + .7152*g + .0722*b)[best],
                                            (np.minimum(r, g) - b)[best], support[best]))
    return evidence / np.maximum(vote[..., None], 1e-7), vote, paint


def prepare(scene, run, tick):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    cv2.setNumThreads(2)
    snapshot = Path(snapshot_download(ROAD_MODEL, local_files_only=True))
    rows = read(M1 / "stage1_manifest.json")[scene]
    calib = read(M1 / f"{scene}_calib.json")
    pose_path = PHASE1 / "poses" / f"{scene}.json"
    frames = read(pose_path)
    assert set(frames) == {str(row["tick"]) for row in rows}
    if tick is not None:
        rows = [row for row in rows if row["tick"] == tick]
        assert len(rows) == 1
    out = run / ("smoke/evidence" if tick is not None else "evidence") / scene
    bind(out, {"rows": json_sha(rows), "calibration": json_sha(calib), "poses": sha256(pose_path),
               "segformer": snapshot.name, "code": sha256(Path(__file__))})
    files = [out / f"t{row['tick']:04d}.npz" for row in rows]
    if (out / "ready.json").is_file():
        verify_series(out, [p.name for p in files])
        return

    processor = SegformerImageProcessor.from_pretrained(snapshot, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(snapshot, local_files_only=True).cuda().half().eval()
    assert model.config.id2label[0].lower() == "road" and len(model.config.id2label) == 19

    @lru_cache(maxsize=48)
    @torch.inference_mode()
    def observe(file):
        with Image.open(DATA / file) as source:
            image = source.convert("RGB")
        x = processor(images=image, size=dict(zip(("width", "height"), IMAGE_SIZE)),
                      return_tensors="pt").pixel_values.cuda().half()
        result = model(pixel_values=x).logits.float()
        p = torch.nn.functional.interpolate(result, IMAGE_SIZE[::-1], mode="bilinear",
                                            align_corners=False).softmax(1)[0]
        # Keep confident sidewalk and terrain seeds. The remainder is visibility uncertainty.
        unknown = p[list(OCCLUDERS)].sum(0) + p[10]
        unknown = torch.where(unknown >= .45, torch.ones_like(unknown), unknown)
        road = torch.where(unknown >= .99, 0, p[0])
        other = torch.where(unknown >= .99, 0, p[list(OTHER_GROUND)].sum(0))
        posterior = torch.stack((road, other, 1 - road - other), dim=-1).cpu().numpy()
        return image.size, np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)), posterior

    ground = grid()
    cameras = [camera_grid(calib[cam], observe(file)[0], ground) for cam, file in zip(CAMS, rows[0]["files"], strict=True)]
    for row, path in zip(rows, files, strict=True):
        assert max(row["off_ms"]) <= 0
        observations = [observe(file) for file in row["files"]]
        posterior, weight, paint = fuse(cameras, observations, occluder_boxes(frames[str(row["tick"])]))
        assert np.isfinite(posterior).all() and (posterior[..., 0] > .6).any(), row["tick"]
        pending = path.with_suffix(".partial")
        with pending.open("wb") as file:
            np.savez_compressed(file, posterior=posterior.astype(np.float16),
                                weight=weight.astype(np.float16), paint=paint.astype(np.float16))
        pending.replace(path)
        if row["tick"] % 25 == 0 or tick is not None:
            print(scene, path.name, int((posterior[..., 0] > .6).sum()), flush=True)
    seal(out, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("run", type=Path)
    parser.add_argument("--tick", type=int)
    args = parser.parse_args()
    prepare(args.scene, args.run, args.tick)
