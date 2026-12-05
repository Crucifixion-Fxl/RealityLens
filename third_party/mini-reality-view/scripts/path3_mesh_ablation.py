"""Score the sealed 2x mesh controls and clean the saved 2k hybrid using camera ground."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
from statistics import mean
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

from mrv.carmap import CROP, H, W
from mrv.nusc import CAMS
from path3_control import road_projection
from path3_mesh_eval import METRICS, RGB_SHA, SCORER_SHA
from path3_metrics import write_json
from path3_panels import open_rgb, sheet
from path3_s2_integrity import json_sha, read, sha256, verify_series

M1 = Path("runs/path3_m1")
RUN = Path("runs/path3_mesh_s2")
HYBRID = RUN / "eval/step-02000"
OUT = RUN / "eval/step-02000-ablation"
VAL_MESH = Path("runs/path3_mesh_val")
DATA = Path("data/nuscenes_full")
STILLS = {"scene-0098": 95, "scene-0560": 100, "scene-0925": 100,
          "scene-0274": 100, "scene-0346": 100}
LABELS = ("2x Raw Mesh", "Hybrid at 2k", "Hybrid + Ground Cleanup", "Game Key")
RING = 8


@lru_cache(maxsize=24)
def green_image(path):
    with Image.open(DATA / path) as image:
        size = image.size
        image.draft("RGB", (400, 224))
        r, g, b = np.asarray(image.convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    green = (g >= 55) & (g - np.maximum(r, b) >= 12) & (g >= 1.12 * np.maximum(r, b))
    return green.astype(np.float32), size


def grass_from_cameras(files, projections):
    """Conservative grass cue on the same finite ground rays as the road projection."""
    grass = np.zeros((H, W), np.float32)
    visible = np.zeros_like(grass)
    for file, (uv, weight) in zip(files, projections, strict=True):
        green, (width, height) = green_image(file)
        x, y = (uv - .5).transpose(2, 0, 1)
        valid = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
        w = weight * valid
        votes = cv2.remap(green, x * (green.shape[1] / width), y * (green.shape[0] / height),
                          cv2.INTER_LINEAR)
        grass += w * votes
        visible += w
    confident = (visible >= .1) & (grass >= .8 * visible)
    return cv2.morphologyEx(confident.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) != 0


def cleanup(raw, matte, hybrid, road, grass):
    ground = matte[..., 3] == 255
    assert np.array_equal(hybrid[matte[..., 3] == 0], raw[matte[..., 3] == 0])
    assert not ground.all()
    ring = distance_transform_edt(ground) <= RING
    observed_road = (road != (76, 78, 80)).any(axis=-1) & (road != (174, 194, 202)).any(axis=-1)
    # The raw render already carries the sealed road texture, clean terrain and the matched AA edges.
    replace = ring | observed_road | grass
    return np.where(replace[..., None], raw, hybrid), (ground & ring, ground & observed_road,
                                                       ground & grass & ~observed_road)


def score(target, scene, rgb_path):
    repo = Path.cwd()
    scripts = repo / "scripts"
    assert sha256(scripts / "score_rgb.py") == RGB_SHA
    temporal = (scripts / "temporal_metrics.py").read_bytes()
    assert hashlib.sha1(temporal).hexdigest()[:12] == SCORER_SHA
    cwd = target / "signed"
    (cwd / "data/sim").mkdir(parents=True, exist_ok=True)
    for dest, source in ((cwd / "scripts", scripts), (cwd / "data/sim/keys_tpv10", (M1 / "keys").absolute())):
        if not dest.is_symlink():
            dest.symlink_to(source, target_is_directory=True)
        assert dest.resolve() == source.resolve()
    output = target / "score.json"
    pending = target / "score.pending.json"
    subprocess.run([sys.executable, "scripts/score_rgb.py", "--rgb", rgb_path.parent.absolute(),
                    "--out", pending.absolute()], cwd=cwd, check=True)
    payload = read(pending)
    baseline = read(M1 / "model_a_signed.json")
    binding = payload["binding"]
    assert binding["score_rgb"] == RGB_SHA and binding["bound_before_scoring"]
    assert binding["temporal_metrics"] == hashlib.sha256(temporal).hexdigest()
    assert binding["weights"] == baseline["binding"]["weights"]
    assert binding["inputs"] == {rgb_path.name: sha256(rgb_path)}
    name = f"{scene}_s0"
    assert set(payload["drives"]) == {name}
    measured, reference = payload["drives"][name], baseline["drives"][name]
    assert measured["scorer_sha"] == reference["scorer_sha"] == SCORER_SHA
    assert all(measured[key] == reference[key] for key in ("ticks", "accepted", "placement_ticks"))
    pending.replace(output)


def build(scene):
    target = OUT / "parts" / scene
    target.mkdir(parents=True, exist_ok=True)
    control = RUN / "val-sealed/controls" / scene
    road_dir = VAL_MESH / "road" / scene
    previous = HYBRID / "parts" / scene
    name = f"{scene}_s0"
    hybrid_rgb_path = previous / "rgb" / f"{name}.pt"
    source_score = read(previous / "score.json")
    assert source_score["binding"]["inputs"][hybrid_rgb_path.name] == sha256(hybrid_rgb_path)
    metadata = torch.load(hybrid_rgb_path, weights_only=True, map_location="cpu")
    full_digest = sha256(previous / "full.pt")
    assert metadata["full_sha256"] == full_digest
    ticks = metadata["ticks"].tolist()
    stems = [f"t{t:04d}" for t in ticks]
    raw_sha = verify_series(control, [f"{stem}{ext}" for stem in stems for ext in (".png", ".matte.png")])
    assert raw_sha == metadata["control_sha256"]
    road_sha = verify_series(road_dir, [f"{stem}.png" for stem in stems])
    road_files = read(road_dir / "ready.json")["files"]
    assert read(control / "input.json")["road"] == [road_files[f"{stem}.png"]["sha256"] for stem in stems]

    hybrid = torch.load(previous / "full.pt", map_location="cpu", weights_only=True).numpy()
    assert hybrid.shape == (len(ticks), H, W, 3) and hybrid.dtype == np.uint8
    assert np.array_equal(hybrid[:, CROP:].transpose(0, 3, 1, 2), metadata["rgb"].numpy())
    rows = read(M1 / "stage1_manifest.json")[scene]
    assert [row["tick"] for row in rows] == ticks
    calibs = read(M1 / f"{scene}_calib.json")
    road_source = read(road_dir / "input.json")
    assert road_source["rows"] == json_sha(rows) and road_source["calibration"] == json_sha(calibs)
    projections = [road_projection(calibs[cam]) for cam in CAMS]
    raw_frames, clean_frames = np.empty_like(hybrid), np.empty_like(hybrid)
    coverage = np.zeros(3, dtype=np.int64)
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for i, (stem, row) in enumerate(zip(stems, rows, strict=True)):
        raw = np.asarray(open_rgb(control / f"{stem}.png"))
        road = np.asarray(open_rgb(road_dir / f"{stem}.png"))
        with Image.open(control / f"{stem}.matte.png") as image:
            assert image.mode == "RGBA"
            matte = np.asarray(image)
        grass = grass_from_cameras(row["files"], projections)
        clean, masks = cleanup(raw, matte, hybrid[i], road, grass)
        raw_frames[i], clean_frames[i] = raw, clean
        coverage += np.count_nonzero(masks, axis=(1, 2))
        if row["tick"] == STILLS[scene]:
            key = open_rgb(M1 / "keys" / scene / f"{stem}.jpg")
            cells = (Image.fromarray(raw), Image.fromarray(hybrid[i]), Image.fromarray(clean), key)
            sheet(cells, scene, row["tick"], True, LABELS, "").save(OUT / "panels" / f"{scene[6:]}_{stem}.png")
        if i % 50 == 0:
            print("COMPOSITE", scene, stem, flush=True)

    sources = {"2x_controls_sha256": raw_sha, "road_canvases_sha256": road_sha, "hybrid_full_sha256": full_digest}
    assert (coverage[:2] > 0).all()
    write_json(target / "composite.json", sources | {
        "frames": len(ticks), "ring_pixels": int(coverage[0]), "observed_road_pixels": int(coverage[1]),
        "observed_grass_pixels": int(coverage[2]),
    })
    scoring_metadata = {key: metadata[key] for key in ("ticks", "ok", "hard", "restart")}
    for variant, frames in (("raw_2x", raw_frames), ("hybrid_cleanup", clean_frames)):
        dest = target / variant
        rgb_path = dest / "rgb" / f"{name}.pt"
        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(scoring_metadata | sources | {"variant": variant, "rgb": torch.from_numpy(
            np.ascontiguousarray(frames[:, CROP:].transpose(0, 3, 1, 2)))}, rgb_path)
        print("SCORE", scene, variant, flush=True)
        score(dest, scene, rgb_path)


def merge():
    raw_1x, hybrid = (read(path / "summary.json") for path in (VAL_MESH, HYBRID))
    reference = read(M1 / "model_a_signed.json")["drives"]
    scenes = read(M1 / "split.json")["scenes"]
    assert len(scenes) == 5 and set(scenes) == set(STILLS)
    drives = {}
    for scene in scenes:
        name = f"{scene}_s0"
        model_a = reference[name]
        raw, polished = raw_1x["drives"][scene], hybrid["drives"][scene]
        target = OUT / "parts" / scene
        entries = {"model_a": model_a, "raw_1x": raw, "hybrid_2k": polished}
        devices = {}
        for variant in ("raw_2x", "hybrid_cleanup"):
            dest = target / variant
            result = read(dest / "score.json")
            assert result["binding"]["inputs"] == {f"{name}.pt": sha256(dest / "rgb" / f"{name}.pt")}
            entries[variant] = result["drives"][name]
            devices[variant] = result["binding"]["device"]
        ticks = model_a["placement_ticks"]
        assert all(row["placement_ticks"] == ticks for row in entries.values())
        drives[scene] = {"placement_ticks": ticks, "accepted": model_a["accepted"], "devices": devices,
                         "coverage": read(target / "composite.json"),
                         **{variant: {key: row[key] for key in METRICS} for variant, row in entries.items()}}
    count = sum(len(row["placement_ticks"]) for row in drives.values())
    assert count == 199
    macro = {variant: {key: mean(row[variant][key] for row in drives.values()) for key in METRICS}
             for variant in entries}
    wins = {variant: sum(row[variant]["car_f1"] > row["model_a"]["car_f1"] for row in drives.values())
            for variant in entries if variant != "model_a"}
    write_json(OUT / "summary.json", {
        "seed": 0, "signed_placement_ticks": count, "top_crop_rows": CROP, "score_rgb_sha256": RGB_SHA,
        "scorer_sha1_prefix": SCORER_SHA, "ring_pixels": RING,
        "cleanup": "Single-frame sealed SegFormer road, projected high-confidence green ground, raw mesh ring fill",
        "macro": macro, "drive_wins_vs_model_a": wins, "drives": drives,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=(*STILLS, "merge"))
    scene = parser.parse_args().scene
    if scene == "merge":
        merge()
    else:
        build(scene)
