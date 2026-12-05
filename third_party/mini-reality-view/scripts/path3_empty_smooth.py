"""Evaluate smoothed mesh traffic over the saved unanchored 4k empty-road frames."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

import path3_s2_fit as base
from path3_empty_fit import frames_from
from path3_mesh_ablation import score as score_raw
from path3_mesh_control import VEHICLES, angle_delta, observation_stream, track_frames
from path3_mesh_s2 import composite
from path3_metrics import write_json
from path3_s2_integrity import eval_identity, read, sha256

SOURCE = Path("runs/path3_empty_s2")
RUN = SOURCE / "unanchored-smooth"
BEFORE = SOURCE / "unanchored"
STEP = 4000
EVAL = Path("eval/step-04000")
OUT = RUN / EVAL
LABELS = ("6 Real Cameras", "Smoothed 2x Raw Mesh", "MetaDrive Game Key", "Smoothed VACE Composite")
STABILITY = ("asset_swaps", "one_frame_yaw_flips", "xy_step_m", "yaw_step_deg", "xy_jitter_m", "yaw_jitter_deg")


def stability(scene):
    # Prior poses list detections in BEVFormer order, followed by any coasting poses.
    before = read(SOURCE / "poses" / f"{scene}.json")
    after = read(RUN / "poses" / f"{scene}.json")
    histories = {}
    for tick, tracks, _ in track_frames(observation_stream(scene)):
        old, new = before[str(tick)], after[str(tick)]
        assert len(old) >= len(tracks) and len(new) >= len(tracks)
        for j, track in enumerate(tracks):
            pose = track.pose()
            assert new[j][0] == pose[0] and new[j][4:] == pose[4:]
            assert np.allclose(new[j][1:3], pose[1:3], atol=1e-9, rtol=0), (scene, tick, j, new[j], pose)
            assert abs(angle_delta(new[j][3], pose[3])) <= 1e-9, (scene, tick, j, new[j], pose)
            assert old[j][4:] == new[j][4:]
            if track.detection.asset in VEHICLES:
                histories.setdefault(track.id, []).append((tick, old[j], new[j]))

    stats = {}
    for variant, index in (("before", 1), ("after", 2)):
        totals = dict.fromkeys(STABILITY, 0)
        pairs = triples = 0
        for history in histories.values():
            last_tick, previous, previous_motion = None, None, None
            for row in history:
                tick, pose = row[0], row[index]
                motion = None
                if previous is not None:
                    totals["asset_swaps"] += int(pose[0] != previous[0])
                if last_tick == tick - 1:
                    xy = np.subtract(pose[1:3], previous[1:3])
                    yaw = math.degrees(angle_delta(pose[3], previous[3]))
                    motion = xy, yaw
                    pairs += 1
                    totals["xy_step_m"] += float(np.linalg.norm(xy))
                    totals["yaw_step_deg"] += abs(yaw)
                    if previous_motion is not None:
                        previous_xy, previous_yaw = previous_motion
                        triples += 1
                        totals["xy_jitter_m"] += float(np.linalg.norm(xy - previous_xy))
                        totals["yaw_jitter_deg"] += abs(yaw - previous_yaw)
                        totals["one_frame_yaw_flips"] += int(
                            min(abs(yaw), abs(previous_yaw)) > 120
                            and abs(math.remainder(yaw + previous_yaw, 360)) <= 30)
                last_tick, previous, previous_motion = tick, pose, motion
        stats[variant] = totals | {"pairs": pairs, "triples": triples}
    return stats


def build_composite(scene, part, name):
    original = BEFORE / EVAL / "parts" / scene
    old = torch.load(original / "rgb" / f"{name}.pt", map_location="cpu", weights_only=True)
    old_identity = eval_identity(BEFORE, STEP, scene)
    assert all(old[key] == value for key, value in old_identity.items())
    empty_sha = sha256(original / "empty.pt")
    assert old["empty_sha256"] == empty_sha
    empty = torch.load(original / "empty.pt", map_location="cpu", weights_only=True).numpy()
    ticks = old["ticks"].tolist()
    assert ticks == list(range(len(empty)))
    identity = eval_identity(RUN, STEP, scene, check_contents=True)
    assert identity["checkpoint_sha256"] == old_identity["checkpoint_sha256"]

    control = RUN / "val-sealed/controls"
    raw = frames_from(control, scene, ticks)
    mattes = []
    for tick in ticks:
        with Image.open(control / scene / f"t{tick:04d}.matte.png") as image:
            assert image.mode == "RGBA" and image.size == base.SIZE
            mattes.append(np.asarray(image))
    rendered = torch.from_numpy(composite(raw, np.stack(mattes), empty))
    metadata = {key: old[key] for key in ("ticks", "ok", "hard", "restart")}
    part.mkdir(parents=True, exist_ok=True)
    base.vace.atomic_save(rendered, part / "full.pt")
    for dest, frames, method in ((part, rendered, "Smoothed VACE composite"),
                                 (part / "raw", torch.from_numpy(raw), "Smoothed 2x raw mesh")):
        rgb = dest / "rgb" / f"{name}.pt"
        rgb.parent.mkdir(parents=True, exist_ok=True)
        provenance = {"method": method}
        if dest == part:
            provenance |= {"empty_sha256": empty_sha, "full_sha256": sha256(part / "full.pt")}
        base.vace.atomic_save(metadata | identity | provenance |
                              {"rgb": frames[:, base.CROP:].permute(0, 3, 1, 2).contiguous()}, rgb)
    base.score(STEP, scene, run=RUN)
    base.panels_and_receipt(STEP, scene, run=RUN, labels=LABELS)


def evaluate(scene):
    part = OUT / "parts" / scene
    name = f"{scene}_s0"
    if (part / "receipt.json").is_file():
        receipt = read(part / "receipt.json")
        assert receipt["input_binding"] == eval_identity(RUN, STEP, scene)
        base.signed_score(part / "score.json", scene, part / "rgb" / f"{name}.pt")
    else:
        build_composite(scene, part, name)
    write_json(part / "stability.json", stability(scene))
    if not (part / "raw/score.json").is_file():
        score_raw(part / "raw", scene, part / "raw/rgb" / f"{name}.pt")


def summarize_stability(rows):
    result = {}
    for variant in ("before", "after"):
        totals = {key: sum(row[variant][key] for row in rows.values()) for key in (*STABILITY, "pairs", "triples")}
        for metric, denominator in (("xy_step_m", "pairs"), ("yaw_step_deg", "pairs"),
                                    ("xy_jitter_m", "triples"), ("yaw_jitter_deg", "triples")):
            totals[metric] /= totals[denominator]
        result[variant] = totals
    return result


def merge():
    baseline = read(BEFORE / EVAL / "summary.json")
    assert baseline["step"] == STEP and baseline["seed"] == 0 and baseline["top_crop_rows"] == base.CROP == 32
    assert baseline["score_rgb_sha256"] == base.SCORE_RGB_SHA and baseline["scorer_sha1_prefix"] == base.SCORER_SHA
    drives, stats = {}, {}
    for scene, old in baseline["drives"].items():
        part = OUT / "parts" / scene
        receipt = read(part / "receipt.json")
        assert receipt["input_binding"] == eval_identity(RUN, STEP, scene)
        raw = read(part / "raw/score.json")["drives"][f"{scene}_s0"]
        assert receipt["scorer_sha"] == raw["scorer_sha"] == base.SCORER_SHA
        assert receipt["placement_ticks"] == raw["placement_ticks"] == old["placement_ticks"]
        drives[scene] = {"placement_ticks": old["placement_ticks"],
                         **{variant: {key: row[key] for key in base.METRICS}
                            for variant, row in (("before", old), ("after", receipt), ("smoothed_raw", raw))}}
        stats[scene] = read(part / "stability.json")
    assert len(drives) == 5 and sum(len(row["placement_ticks"]) for row in drives.values()) == 199
    macro = {variant: {key: mean(row[variant][key] for row in drives.values()) for key in base.METRICS}
             for variant in ("before", "after", "smoothed_raw")}
    stability_macro = summarize_stability(stats)
    write_json(OUT / "stability.json", {
        "method": "Same vehicle observations grouped by patched tracker ID in both outputs. "
                  "Asset switches count across re-links. Coasting samples are excluded. "
                  "Jitter is the magnitude of change between consecutive per-tick XY or wrapped heading steps.",
        "aggregate": stability_macro, "drives": {scene: summarize_stability({scene: row})
                                                 for scene, row in stats.items()},
    })
    write_json(OUT / "summary.json", {"step": STEP, "seed": 0, "top_crop_rows": base.CROP,
                                      "signed_placement_ticks": 199, "score_rgb_sha256": base.SCORE_RGB_SHA,
                                      "scorer_sha1_prefix": base.SCORER_SHA, "macro": macro,
                                      "car_f1_gate": macro["after"]["car_f1"] >= .67, "drives": drives})
    print(json.dumps({"metrics": macro, "stability": stability_macro}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?")
    args = parser.parse_args()
    if args.scene:
        evaluate(args.scene)
    else:
        merge()
