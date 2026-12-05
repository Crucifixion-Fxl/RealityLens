"""Composite Phase 1 over the saved 4k backgrounds and evaluate the signed dev grid."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

import path3_s2_fit as base
from path3_empty_fit import frames_from
from path3_mesh_s2 import composite
from path3_metrics import write_json
from path3_s2_integrity import eval_identity, read, sha256

SOURCE = Path("runs/path3_empty_s2")
EMPTY = SOURCE / "unanchored"
BASELINE = SOURCE / "unanchored-smooth"
STEP = 4000
EVAL = Path("eval/step-04000")
LABELS = ("6 Real Cameras", "Phase 1 2x Mesh", "MetaDrive Game Key", "Phase 1 VACE Composite")


def apply_shadows(rgb, ratio):
    value = rgb.astype(np.float32) / 255
    linear = np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)
    shaded = linear * (ratio[..., None].astype(np.float32) / 65535)
    srgb = np.where(shaded <= .0031308, shaded * 12.92, 1.055 * shaded ** (1 / 2.4) - .055)
    return np.where(ratio[..., None] == 65535, rgb, np.rint(srgb * 255).clip(0, 255).astype(np.uint8))


def evaluate(run, scene):
    name = f"{scene}_s0"
    target = run / EVAL / "parts" / scene
    original = EMPTY / EVAL / "parts" / scene
    old = torch.load(original / "rgb" / f"{name}.pt", map_location="cpu", weights_only=True)
    old_identity = eval_identity(EMPTY, STEP, scene)
    assert all(old[key] == value for key, value in old_identity.items())
    empty_sha = sha256(original / "empty.pt")
    assert old["empty_sha256"] == empty_sha
    empty = torch.load(original / "empty.pt", map_location="cpu", weights_only=True).numpy()
    ticks = old["ticks"].tolist()
    assert ticks == list(range(len(empty)))
    identity = eval_identity(run, STEP, scene, check_contents=True)
    assert identity["checkpoint_sha256"] == old_identity["checkpoint_sha256"]

    control = run / "val-sealed/controls"
    raw = frames_from(control, scene, ticks)
    mattes, shadowed = [], []
    shadow_pixels = []
    for tick, background in zip(ticks, empty, strict=True):
        directory = control / scene
        with Image.open(directory / f"t{tick:04d}.matte.png") as image:
            assert image.mode == "RGBA" and image.size == base.SIZE
            mattes.append(np.asarray(image))
        with Image.open(directory / f"t{tick:04d}.shadow.png") as image:
            ratio = np.asarray(image)
            assert ratio.shape == background.shape[:2] and ratio.max() == 65535
        shaded = apply_shadows(background, ratio)
        assert np.array_equal(shaded[:32], background[:32])
        shadowed.append(shaded)
        shadow_pixels.append(int(np.count_nonzero((ratio < 65535) & (mattes[-1][..., 3] > 0))))
    assert min(shadow_pixels) > 0, f"Missing visible cast shadow in {scene}"
    rendered = torch.from_numpy(composite(raw, np.stack(mattes), np.stack(shadowed)))

    target.mkdir(parents=True, exist_ok=True)
    base.vace.atomic_save(rendered, target / "full.pt")
    metadata = {key: old[key] for key in ("ticks", "ok", "hard", "restart")}
    rgb = target / "rgb" / f"{name}.pt"
    rgb.parent.mkdir(parents=True, exist_ok=True)
    base.vace.atomic_save(metadata | identity | {
        "method": "Phase 1 mesh plus linear cast shadow",
        "empty_sha256": empty_sha, "full_sha256": sha256(target / "full.pt"),
        "rgb": rendered[:, base.CROP:].permute(0, 3, 1, 2).contiguous(),
    }, rgb)
    base.score(STEP, scene, run=run)
    base.panels_and_receipt(STEP, scene, run=run, labels=LABELS)
    poses = read(run / "poses" / f"{scene}.json")
    heading = [frame["heading"] for frame in poses.values()]
    support = [frame["heading_inliers"] for frame in poses.values() if frame["heading_inliers"] is not None]
    pedestrian_phases = {}
    for frame in poses.values():
        for asset, *_, track_id, phase, score in frame["poses"]:
            if asset == "pedestrian":
                pedestrian_phases.setdefault(track_id, set()).add(phase)
    write_json(target / "diagnostics.json", {
        "visible_shadow_pixels_min": min(shadow_pixels), "visible_shadow_pixels_max": max(shadow_pixels),
        "unchanged_sky_rows": 32,
        "camera_heading_range_deg": np.degrees(max(heading) - min(heading)).item(),
        "camera_heading_updates": sum(n > 0 for n in support), "camera_heading_holds": support.count(0),
        "pedestrian_tracks": len(pedestrian_phases),
        "animated_pedestrian_tracks": sum(len(phases) > 1 for phases in pedestrian_phases.values()),
    })


def merge(run):
    baseline = read(BASELINE / EVAL / "summary.json")
    assert baseline["step"] == STEP and baseline["seed"] == 0 and baseline["top_crop_rows"] == base.CROP == 32
    assert baseline["score_rgb_sha256"] == base.SCORE_RGB_SHA and baseline["scorer_sha1_prefix"] == base.SCORER_SHA
    drives = {}
    for scene, old in baseline["drives"].items():
        target = run / EVAL / "parts" / scene
        receipt = read(target / "receipt.json")
        assert receipt["input_binding"] == eval_identity(run, STEP, scene)
        base.signed_score(target / "score.json", scene, target / "rgb" / f"{scene}_s0.pt")
        assert receipt["scorer_sha"] == base.SCORER_SHA and receipt["placement_ticks"] == old["placement_ticks"]
        drives[scene] = {"placement_ticks": old["placement_ticks"],
                         "baseline": {metric: old["after"][metric] for metric in base.METRICS},
                         "phase1": {metric: receipt[metric] for metric in base.METRICS},
                         "diagnostics": read(target / "diagnostics.json")}
    assert len(drives) == 5 and sum(len(row["placement_ticks"]) for row in drives.values()) == 199
    macro = {variant: {key: mean(row[variant][key] for row in drives.values()) for key in base.METRICS}
             for variant in ("baseline", "phase1")}
    assert macro["baseline"] == baseline["macro"]["after"]
    macro["delta"] = {key: macro["phase1"][key] - macro["baseline"][key] for key in base.METRICS}
    scene, tick = "scene-0274", 35
    for tag, root in (("before", BASELINE), ("after", run)):
        path = root / EVAL / "parts" / scene
        full = torch.load(path / "full.pt", map_location="cpu", weights_only=True)
        Image.fromarray(full[tick].numpy()).save(run / EVAL / f"{scene}_t{tick:04d}_{tag}.png")
    summary = {
        "step": STEP, "seed": 0, "top_crop_rows": base.CROP, "signed_placement_ticks": 199,
        "score_rgb_sha256": base.SCORE_RGB_SHA, "scorer_sha1_prefix": base.SCORER_SHA,
        "baseline_summary_sha256": sha256(BASELINE / EVAL / "summary.json"),
        "macro": macro, "car_f1_threshold": .678, "car_f1_gate": macro["phase1"]["car_f1"] >= .678,
        "drives": drives,
    }
    write_json(run / EVAL / "summary.json", summary)
    print(macro, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("scene", nargs="?")
    args = parser.parse_args()
    if args.scene:
        evaluate(args.run, args.scene)
    else:
        merge(args.run)
