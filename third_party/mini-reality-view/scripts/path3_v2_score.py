"""Sign and compare the two pure-3D variants against archived V1 RGB."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np
from PIL import Image
import torch

from mrv.carmap import CROP, H, W
from path3_mesh_ablation import METRICS, RGB_SHA, SCORER_SHA, score
from path3_metrics import write_json
from path3_panels import open_rgb, sheet
from path3_s2_integrity import read, sha256, verify_series

M1 = Path("runs/path3_m1")
ARCHIVE = Path("runs/path3_empty_s2/unanchored-smooth/eval/step-04000")
PHASE1 = Path("runs/v2_phase1/eval/step-04000")
VARIANTS = ("camera", "maptr")
COMPARE = {"scene-0274": 35, "scene-0098": 95}
LABELS = ("Archived V1 VACE 4k", "3D camera-only road", "3D MapTRv2 + cameras", "MetaDrive game key")


def verified_score(root, scene):
    score_path = root / "score.json"
    payload = read(score_path)
    binding = payload["binding"]
    name = f"{scene}_s0"
    rgb = root / "rgb" / f"{name}.pt"
    assert binding["score_rgb"] == RGB_SHA and binding["bound_before_scoring"]
    assert binding["inputs"] == {rgb.name: sha256(rgb)}
    assert binding["weights"] == read(M1 / "model_a_signed.json")["binding"]["weights"]
    reference = payload["drives"][name]
    assert reference["scorer_sha"] == SCORER_SHA
    return reference, rgb


def panels(run, scene, ticks, archive, renders, placements):
    out = run / "artifacts"
    out.mkdir(exist_ok=True)
    temporary = out / f".{scene}.{os.getpid()}.mp4"
    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", "1024x578", "-r", "10", "-i", "-", "-threads", "2", "-c:v", "libx264",
              "-pix_fmt", "yuv420p", "-crf", "19", str(temporary)]
    stills = {placements[int(q * len(placements))] for q in (.2, .5, .8)}
    assert len(stills) == 3
    with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as process:
        try:
            for i, tick in enumerate(ticks):
                stem = f"t{tick:04d}"
                cells = [Image.fromarray(frames[i]) for frames in (archive, *renders)]
                key = open_rgb(M1 / "keys" / scene / f"{stem}.jpg")
                panel = sheet((*cells, key), scene, tick, True, LABELS, "")
                process.stdin.write(panel.tobytes())
                if tick in stills:
                    panel.save(out / f"{scene}_{stem}.png")
                if tick == COMPARE.get(scene):
                    panel.save(out / f"{scene}_{stem}_comparison.png")
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Encoding failed for {scene}")
    stream, = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(temporary)]))["streams"]
    assert (stream["width"], stream["height"], stream["avg_frame_rate"], int(stream["nb_frames"])) == (
        1024, 578, "10/1", len(ticks))
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", temporary, "-f", "null", "-"], check=True)
    temporary.replace(out / f"{scene}.mp4")


def evaluate(run, scene):
    archive_dir = ARCHIVE / "parts" / scene
    archived_score, archived_rgb = verified_score(archive_dir, scene)
    reference = torch.load(archived_rgb, map_location="cpu", weights_only=True)
    assert reference["full_sha256"] == sha256(archive_dir / "full.pt")
    archived = torch.load(archive_dir / "full.pt", map_location="cpu", weights_only=True).numpy()
    ticks = reference["ticks"].tolist()
    rows = read(M1 / "stage1_manifest.json")[scene]
    assert ticks == [row["tick"] for row in rows]
    assert archived.shape == (len(ticks), H, W, 3) and archived.dtype == np.uint8
    assert np.array_equal(archived[:, CROP:].transpose(0, 3, 1, 2), reference["rgb"].numpy())

    source = run / "renders" / scene
    names = {name: [f"t{tick:04d}.{name}.png" for tick in ticks] for name in VARIANTS}
    render_sha = verify_series(source, [p for values in names.values() for p in values] + ["diagnostics.json"])
    pose_sha = read(source / "input.json")["poses"]
    assert pose_sha == sha256(Path("runs/v2_phase1/poses") / f"{scene}.json")
    frames = []
    part = run / "scores" / scene
    result = {"poses_sha256": pose_sha, "render_sha256": render_sha,
              "archived_v1": {key: archived_score[key] for key in METRICS},
              "placement_ticks": archived_score["placement_ticks"], "accepted": archived_score["accepted"],
              "causal_frames": len(ticks)}
    for variant in VARIANTS:
        target = part / variant
        rgb = target / "rgb" / f"{scene}_s0.pt"
        variant_frames = np.stack([np.asarray(open_rgb(source / p)) for p in names[variant]])
        assert variant_frames.shape == (len(ticks), H, W, 3) and variant_frames.dtype == np.uint8
        frames.append(variant_frames)
        rgb.parent.mkdir(parents=True, exist_ok=True)
        record = {key: reference[key] for key in ("ticks", "ok", "hard", "restart")}
        pending = rgb.with_suffix(".partial")
        torch.save(record | {"method": f"Pure 3D {variant}", "render_sha256": render_sha,
                             "rgb": torch.from_numpy(variant_frames[:, CROP:].transpose(0, 3, 1, 2).copy())}, pending)
        pending.replace(rgb)
        score(target, scene, rgb)
        signed, _ = verified_score(target, scene)
        for key in ("ticks", "placement_ticks", "accepted"):
            assert signed[key] == archived_score[key], (scene, variant, key)
        result[variant] = {key: signed[key] for key in METRICS}
    actor_reference, _ = verified_score(PHASE1 / "parts" / scene, scene)
    assert actor_reference["placement_ticks"] == archived_score["placement_ticks"]
    result["archived_phase1_actor_reference"] = {key: actor_reference[key] for key in METRICS}
    panels(run, scene, ticks, archived, frames, result["placement_ticks"])
    write_json(part / "receipt.json", result)
    print(scene, {k: result[k] for k in VARIANTS}, flush=True)


def merge(run):
    original = read(ARCHIVE / "summary.json")
    assert original["score_rgb_sha256"] == RGB_SHA and original["scorer_sha1_prefix"] == SCORER_SHA
    assert original["seed"] == 0 and original["top_crop_rows"] == CROP == 32
    drives = {scene: read(run / "scores" / scene / "receipt.json") for scene in original["drives"]}
    assert len(drives) == 5 and sum(len(row["placement_ticks"]) for row in drives.values()) == 199
    for scene, row in drives.items():
        assert row["placement_ticks"] == original["drives"][scene]["placement_ticks"]
        for variant in VARIANTS:
            signed, _ = verified_score(run / "scores" / scene / variant, scene)
            assert row[variant] == {key: signed[key] for key in METRICS}
    macro = {variant: {key: mean(row[variant][key] for row in drives.values()) for key in METRICS}
             for variant in ("archived_v1", *VARIANTS, "archived_phase1_actor_reference")}
    assert macro["archived_v1"] == original["macro"]["after"]
    out = run / "artifacts"
    assert len(list(out.glob("*.mp4"))) == 5
    assert len(list(out.glob("*_t????.png"))) == 15
    assert len(list(out.glob("*_comparison.png"))) == 2
    thresholds = {"car_f1": .678, "road_iou": .85}
    write_json(out / "summary.json", {
        "seed": 0, "source_resolution": [W, H], "top_crop_rows": CROP,
        "signed_placement_ticks": 199, "score_rgb_sha256": RGB_SHA, "scorer_sha1_prefix": SCORER_SHA,
        "baseline_summary_sha256": sha256(ARCHIVE / "summary.json"), "macro": macro,
        "thresholds": thresholds, "passes": {variant: {key: macro[variant][key] >= value for key, value in thresholds.items()}
                                             for variant in VARIANTS},
        "actor_control": "Both pure-3D variants use the same Phase 1 actors, poses, chase camera and light. "
                         "The archived V1 VACE 4k reference shares the smoothed vehicle poses and predates the barrier, "
                         "pedestrian and shadow changes. The archived Phase 1 VACE score supplies the actor-matched reference.",
        "marking_default": "Unobservable divider paint defaults to white, 3 m on / 3 m off in ego axes. "
                           "Unobservable crossing direction follows the long axis of the predicted polygon.",
        "drives": drives,
    })
    print(json.dumps(macro), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("scene", nargs="?")
    args = cli.parse_args()
    if args.scene:
        evaluate(args.run, args.scene)
    else:
        merge(args.run)
