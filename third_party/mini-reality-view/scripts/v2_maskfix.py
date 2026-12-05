"""Truck-mask experiment for V2: Phase 2 box mask vs near-plane-clipped box mask.

The Phase 2 mask projects all 8 corners of each detected box and fills their convex hull. Corners behind a
camera get depth clamped to 0.15 m, so a box beside the car (straddling the camera plane) projects to a hull far
bigger than the vehicle and erases visible pavement. The fixed arm clips each box to the near plane first.
Everything else (detections, SegFormer, fusion, renderer) is unchanged.

  evidence: SegFormer once per frame, fuse both arms, write per-tick render inputs + camera mask overlays.
  sheets:   assemble camera masks, BEV road and chase renders vs the game key into stills and an MP4.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import path3_v2_ground as g
from mrv.nusc import CAMS
from path3_s2_integrity import read

SCENE = "scene-0560"
TICKS = range(39, 47)
RUN = Path("runs/v2_maskfix")
ARMS = ("baseline", "clipped")
LABELS = {"baseline": "Phase 2 mask", "clipped": "near-plane clipped mask"}
NEAR = .15
# Corner index = 4*ix + 2*iy + iz in occluder_boxes(); edges join corners that differ in one bit.
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
PHASE1_MASK = g.occlusion_mask


def clipped_mask(projection, native_size, boxes):
    from shapely.geometry import MultiPoint, box as rectangle

    w, h = g.IMAGE_SIZE
    frame = rectangle(-1, -1, w, h)
    scale = np.asarray(g.IMAGE_SIZE) / native_size
    mask = np.zeros((h, w), np.uint8)
    for corners in boxes:
        xyz = corners @ projection[:3, :3].T + projection[:3, 3]
        z = xyz[:, 2]
        points = [xyz[i] for i in range(8) if z[i] > NEAR]
        for a, b in EDGES:
            if (z[a] > NEAR) != (z[b] > NEAR):
                points.append(xyz[a] + (NEAR - z[a]) / (z[b] - z[a]) * (xyz[b] - xyz[a]))
        if len(points) < 3:
            continue
        points = np.asarray(points)
        uv = (points[:, :2] / points[:, 2:3] + .5) * scale - .5
        visible = MultiPoint([tuple(p) for p in uv]).convex_hull.intersection(frame)
        if visible.is_empty or visible.geom_type != "Polygon":
            continue
        hull = np.rint(np.asarray(visible.exterior.coords)).astype(np.int32)
        cv2.fillPoly(mask, [hull], 1)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


MASKS = {"baseline": PHASE1_MASK, "clipped": clipped_mask}


def evidence():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    cv2.setNumThreads(2)
    snapshot = Path(snapshot_download(g.ROAD_MODEL, local_files_only=True))
    rows = {row["tick"]: row for row in read(g.M1 / "stage1_manifest.json")[SCENE]}
    calib = read(g.M1 / f"{SCENE}_calib.json")
    frames = read(g.PHASE1 / "poses" / f"{SCENE}.json")
    processor = SegformerImageProcessor.from_pretrained(snapshot, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(snapshot, local_files_only=True).cuda().half().eval()

    # Same observation as path3_v2_ground.prepare().
    @lru_cache(maxsize=48)
    @torch.inference_mode()
    def observe(file):
        with Image.open(g.DATA / file) as source:
            image = source.convert("RGB")
        x = processor(images=image, size=dict(zip(("width", "height"), g.IMAGE_SIZE)),
                      return_tensors="pt").pixel_values.cuda().half()
        result = model(pixel_values=x).logits.float()
        p = torch.nn.functional.interpolate(result, g.IMAGE_SIZE[::-1], mode="bilinear",
                                            align_corners=False).softmax(1)[0]
        unknown = p[list(g.OCCLUDERS)].sum(0) + p[10]
        unknown = torch.where(unknown >= .45, torch.ones_like(unknown), unknown)
        road = torch.where(unknown >= .99, 0, p[0])
        other = torch.where(unknown >= .99, 0, p[list(g.OTHER_GROUND)].sum(0))
        posterior = torch.stack((road, other, 1 - road - other), dim=-1).cpu().numpy()
        return image.size, np.asarray(image.resize(g.IMAGE_SIZE, Image.Resampling.BILINEAR)), posterior

    ground = g.grid()
    first = rows[min(rows)]
    cameras = [g.camera_grid(calib[cam], observe(file)[0], ground) for cam, file in zip(CAMS, first["files"], strict=True)]
    vectors = Path.cwd() / "runs/v2_phase2/vectors" / SCENE
    stats = {}
    for tick in TICKS:
        row = rows[tick]
        observations = [observe(file) for file in row["files"]]
        boxes = g.occluder_boxes(frames[str(tick)])
        stats[tick] = {}
        for arm in ARMS:
            g.occlusion_mask = MASKS[arm]
            posterior, weight, paint = g.fuse(cameras, observations, boxes)
            root = RUN / arm / f"t{tick:04d}"
            out = root / "evidence" / SCENE
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"t{tick:04d}.npz", posterior=posterior.astype(np.float16),
                                weight=weight.astype(np.float16), paint=paint.astype(np.float16))
            link = root / "vectors" / SCENE
            link.parent.mkdir(exist_ok=True)
            if not link.exists():
                link.symlink_to(vectors)
            masks = [MASKS[arm](projection, size, boxes)
                     for (projection, _, _), (size, _, _) in zip(cameras, observations, strict=True)]
            tiles = []
            for cam, mask, (_, image, _) in zip(CAMS, masks, observations, strict=True):
                tile = image.copy()
                tile[mask > 0] = (.45 * tile[mask > 0] + .55 * np.array([255, 40, 40])).astype(np.uint8)
                tile = cv2.resize(tile, (400, 224), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, cam.replace("CAM_", ""), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                tiles.append(tile)
            strip = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
            Image.fromarray(strip).save(RUN / arm / f"cams_t{tick:04d}.png")
            road = posterior[..., 0]
            near_road = road[np.hypot(*np.moveaxis(ground[..., :2], -1, 0)) <= 20]
            stats[tick][arm] = {
                "masked_fraction": {cam.replace("CAM_", ""): round(float(m.mean()), 4) for cam, m in zip(CAMS, masks)},
                "road_cells_gt_0.6": int((road > .6).sum()),
                "road_cells_gt_0.6_within_20m": int((near_road > .6).sum()),
            }
        g.occlusion_mask = PHASE1_MASK
        print(tick, json.dumps(stats[tick]), flush=True)
    (RUN / "evidence_stats.json").write_text(json.dumps(stats, indent=2))


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def labelled(image, text, size):
    image = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size[0], size[1] + 30), (20, 22, 28))
    canvas.paste(image, (0, 30))
    ImageDraw.Draw(canvas).text((8, 5), text, fill=(240, 240, 240), font=font(18))
    return canvas


def bev(path):
    with np.load(path) as file:
        road = file["posterior"][..., 0].astype(np.float32)
    # Grid rows are +x (forward) and columns +y (left); show forward up and left on the left.
    image = (np.clip(road[::-1, ::-1], 0, 1) * 255).astype(np.uint8)
    image = cv2.applyColorMap(image, cv2.COLORMAP_VIRIDIS)[..., ::-1].copy()
    c = image.shape[0] // 2
    cv2.rectangle(image, (c - 6, c - 14), (c + 6, c + 14), (255, 60, 60), -1)
    return Image.fromarray(image)


def sheets():
    stats = json.loads((RUN / "evidence_stats.json").read_text())
    out = RUN / "sheets"
    out.mkdir(exist_ok=True)
    renders = {}
    paths = []
    for tick in TICKS:
        stem = f"t{tick:04d}"
        rows = []
        cams = [labelled(Image.open(RUN / arm / f"cams_{stem}.png"), f"{LABELS[arm]}: cameras (red = ignored)", (900, 336))
                for arm in ARMS]
        rows.append(np.hstack([np.asarray(c) for c in cams]))
        lower = []
        for arm in ARMS:
            render = RUN / arm / stem / "smoke/renders" / SCENE / f"{stem}.camera.png"
            renders.setdefault(arm, {})[tick] = read(RUN / arm / stem / "smoke/renders" / SCENE / "diagnostics.json")[stem]["camera"] \
                if (render.parent / "diagnostics.json").is_file() else None
            lower.append(labelled(Image.open(render), f"{LABELS[arm]}: 3D chase view", (512, 288)))
        lower.append(labelled(Image.open(g.M1 / "keys" / SCENE / f"{stem}.jpg"), "MetaDrive game key", (512, 288)))
        for arm in ARMS:
            road = stats[str(tick)][arm]["road_cells_gt_0.6_within_20m"]
            lower.append(labelled(bev(RUN / arm / stem / "evidence" / SCENE / f"{stem}.npz"),
                                  f"road map ({road} cells <20 m)", (288, 288)))
        bottom = np.hstack([np.asarray(c) for c in lower])
        width = max(rows[0].shape[1], bottom.shape[1])
        pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1]), (0, 0)), constant_values=20)
        title = Image.new("RGB", (width, 40), (20, 22, 28))
        ImageDraw.Draw(title).text((10, 8), f"{SCENE} | tick {tick}  |  truck beside us: Phase 2 mask vs near-plane clipped",
                                   fill=(255, 255, 255), font=font(22))
        sheet = Image.fromarray(np.vstack([np.asarray(title), pad(rows[0]), pad(bottom)]))
        sheet = sheet.resize((sheet.width // 2 * 2, sheet.height // 2 * 2))
        path = out / f"{SCENE}_{stem}.png"
        sheet.save(path)
        paths.append(path)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "1.5", "-pattern_type", "glob", "-i",
                    str(out / f"{SCENE}_t00*.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    str(out / f"{SCENE}_maskfix.mp4")], check=True)
    summary = {str(t): {arm: dict(stats[str(t)][arm], render=renders[arm][t]) for arm in ARMS} for t in TICKS}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evidence", "sheets"))
    {"evidence": evidence, "sheets": sheets}[parser.parse_args().mode]()
