"""Compare rendered box silhouettes with dense game-key car masks on each tick phase."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from mrv.carmap import CROP, FACES, GROUPS, OWN, box_corners_ego, gt_frame
from path3_control import DEPTH, GROUND, H, W, object_layers
from path3_metrics import phases, ratios, write_json

SEGMENTER = "facebook/mask2former-swin-large-cityscapes-panoptic"
BOX_HEIGHT = 8
NEAR_METRES = 15.0


@torch.inference_mode()
def key_masks(key, path, processor, model):
    if path.is_file():
        with np.load(path) as data:
            return np.unpackbits(data["cars"], axis=-1, count=W).astype(bool)
    with Image.open(key) as image:
        inputs = processor(images=image.convert("RGB").resize((2 * W, 2 * H), Image.BICUBIC),
                           return_tensors="pt").to("cuda")
    panoptic = processor.post_process_panoptic_segmentation(model(**inputs), threshold=.5, target_sizes=[(H, W)])[0]
    ids = panoptic["segmentation"].cpu().numpy()
    car_id = next(k for k, v in model.config.id2label.items() if v.lower() == "car")
    own = np.pad(OWN, ((CROP, 0), (0, 0)))
    masks = []
    for info in panoptic["segments_info"]:
        if info["label_id"] != car_id:
            continue
        mask = ids == info["id"]
        if (mask & own).sum() <= .5 * mask.sum():
            mask &= ~own
            if eligible(mask):
                masks.append(mask)
    result = np.asarray(masks, dtype=bool).reshape(-1, H, W)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, cars=np.packbits(result, axis=-1))
    tmp.replace(path)
    return result


def eligible(mask):
    rows = np.flatnonzero(mask.any(1))
    return len(rows) > 0 and rows[-1] - rows[0] + 1 >= BOX_HEIGHT


def pair_masks(predictions, keys):
    if not len(predictions) or not len(keys):
        return {}
    a = np.asarray(predictions).reshape(len(predictions), -1).astype(np.float32)
    b = keys.reshape(len(keys), -1).astype(np.float32)
    inter = a @ b.T
    iou = inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1)
    rows, cols = linear_sum_assignment(-iou)
    return {int(j): float(iou[i, j]) for i, j in zip(rows, cols) if iou[i, j] >= .3}


def near_key(mask):
    # Robust contact proxy from the lowest visible pixels of the game car mask.
    rows = np.flatnonzero(mask.any(1))
    visible_ground = (mask & np.isfinite(DEPTH)) & (np.arange(H)[:, None] >= rows[-1] - 2)
    xy = GROUND[visible_ground, :2]
    return bool(len(xy) and np.linalg.norm(np.median(xy, axis=0)) < NEAR_METRES)


def centres(frame, label, threshold):
    xy = [box_corners_ego(box, frame["lidar2ego_r"], frame["lidar2ego_t"],
                          frame.get("yaw_conv", "mmdet3d"))[0].mean(0)[:2]
          for box, score, kind in zip(frame["boxes"], frame["scores"], frame["labels"], strict=True)
          if score >= threshold and kind == label]
    xy = np.asarray(xy).reshape(-1, 2)
    return xy[np.linalg.norm(xy, axis=-1) < 50]


def pair_centres(prediction, actual, threshold):
    counts = {}
    for label in GROUPS:
        pr, gt = centres(prediction, label, threshold), centres(actual, label, 0)
        d = cdist(pr, gt)
        used_pred, used_gt = set(), set()
        for index in np.argsort(d, axis=None):
            i, j = divmod(int(index), len(gt))
            if d[i, j] > 2:
                break
            if i not in used_pred and j not in used_gt:
                used_pred.add(i)
                used_gt.add(j)
        tp = len(used_pred)
        counts[label] = [tp, len(pr) - tp, len(gt) - tp]
    return counts


def predict_masks(frame, threshold):
    ids, labels = object_layers(frame, threshold)
    instances = np.where(ids >= 0, ids // len(FACES), -1)
    own = np.pad(OWN, ((CROP, 0), (0, 0)))
    masks = [(instances == i) & ~own for i, kind in enumerate(labels) if kind == "car"]
    return np.asarray([mask for mask in masks if eligible(mask)], dtype=bool).reshape(-1, H, W)


def judge(args):
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    from nuscenes.nuscenes import NuScenes

    root, scene = args.root, args.scene
    rows = json.loads((root / "stage1_manifest.json").read_text())[scene]
    keys = root / "keys" / scene
    key_ticks = json.loads((keys / "ticks.json").read_text())["ticks"]
    plan = json.loads((root / "model_a_manifest.json").read_text())[scene]
    assert {int(t): tok for t, tok in key_ticks.items()} == {r["tick"]: r["token"] for r in plan}, "incomplete or misaligned keys"
    boxes = json.loads((root / f"{scene}-boxes.json").read_text())
    cache = root / "key_masks" / scene
    cache.mkdir(parents=True, exist_ok=True)
    processor = model = None
    if not all((cache / f"t{r['tick']:04d}.npz").is_file() for r in rows):
        processor = AutoImageProcessor.from_pretrained(SEGMENTER, local_files_only=True)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(SEGMENTER, local_files_only=True).cuda().eval()
    nusc = NuScenes("v1.0-trainval", str(args.data), verbose=False)

    counts, box_counts = [], {label: np.zeros(3, dtype=np.int64) for label in GROUPS}
    for i, row in enumerate(rows):
        tick = row["tick"]
        stem = f"t{tick:04d}"
        assert key_ticks[str(tick)] == row["token"]
        frame = boxes[f"{scene}/{stem}"]
        assert frame["t_us"] == row["t_us"] and frame["sample_token"] == row["token"]
        gt = key_masks(keys / f"{stem}.jpg", cache / f"{stem}.npz", processor, model)
        pr = predict_masks(frame, args.threshold)
        matches = pair_masks(pr, gt)
        near = [j for j, m in enumerate(gt) if near_key(m)]
        g, p = gt.any(0), pr.any(0)
        counts.append({"tick": tick, "tp": len(matches), "fp": len(pr) - len(matches), "fn": len(gt) - len(matches),
                       "intersection": int((g & p).sum()), "union": int((g | p).sum()), "near_gt": len(near),
                       "near_tp": len(set(near) & matches.keys()), "matched_iou_sum": sum(matches.values())})
        if row["token"]:
            bc = pair_centres(frame, gt_frame(nusc, row["token"]), args.threshold)
            for label, numbers in bc.items():
                box_counts[label] += numbers
        if i % 25 == 0:
            print(scene, tick, "car boxes and key masks", len(pr), len(gt), flush=True)
    result = {"scene": scene, "threshold": args.threshold, "near_car_metres": NEAR_METRES,
              "phases": phases(counts), "ticks": counts,
              "box_keyframes": sum(r["token"] is not None for r in rows),
              "box_3d": {k: ratios(*map(int, v)) for k, v in {**box_counts, "all": sum(box_counts.values())}.items()}}
    result["intermediate_gate"] = {
        "max_drop": .05,
        "drop_by_phase": {str(k): result["phases"]["0"]["f1"] - result["phases"][str(k)]["f1"]
                          for k in range(1, 5) if result["phases"]["0"]["f1"] is not None
                          and result["phases"][str(k)]["f1"] is not None},
    }
    drops = result["intermediate_gate"]["drop_by_phase"]
    result["intermediate_gate"]["pass"] = len(drops) == 4 and all(d <= .05 for d in drops.values())
    write_json(root / f"{scene}-judge.json", result)
    print(json.dumps(result["phases"]), flush=True)
    print("INTERMEDIATE_GATE", result["intermediate_gate"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--threshold", type=float, default=.3)
    p.add_argument("--data", type=Path, default=Path("data/nuscenes_full"))
    judge(p.parse_args())
