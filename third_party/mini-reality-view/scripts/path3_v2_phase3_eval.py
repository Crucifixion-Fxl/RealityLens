"""Run the fixed Phase 1 tracker/renderer and pair the signed Phase 3 scores."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import subprocess

from PIL import Image
import torch

import path3_mesh_control as mesh
import path3_v2_eval as phase1
import path3_v2_poses as poses
from path3_metrics import write_json
from path3_panels import open_rgb, sheet
from path3_s2_integrity import eval_identity, read, sha256
from path3_v2_vo_diagnostics import REGIMES, describe, measure

PHASE1 = Path("runs/v2_phase1")
FIT = Path("runs/path3_empty_s2/fit").absolute()
BASE = phase1.base
STEP = phase1.STEP
EVAL = phase1.EVAL


def evaluate(run, scene):
    rows = read(mesh.SEALED / "stage1_manifest.json")[scene]
    light_path = PHASE1 / "poses" / f"{scene}.json"
    lighting = read(light_path)
    old_input = mesh.M1
    for name in REGIMES:
        root = run / name
        ready = root / EVAL / "parts" / scene / "receipt.json"
        box_path = root / f"{scene}-boxes.json"
        input_path = root / "poses" / f"{scene}.input.json"
        identity = {"boxes_sha256": sha256(box_path), "lighting_sha256": sha256(light_path)}
        if input_path.is_file():
            assert read(input_path) == identity, (scene, name)
        if ready.is_file():
            signed(root, scene)
            continue
        (root / "poses").mkdir(exist_ok=True)
        try:
            (root / "fit").symlink_to(FIT, target_is_directory=True)
        except FileExistsError:
            assert (root / "fit").resolve() == FIT.resolve()
        # The frozen observer takes its box directory from mesh.M1.
        mesh.M1 = root
        try:
            frames = {tick: dict(lighting[str(tick)], poses=value)
                      for tick, value in poses.pose_frames(poses.observations(scene, rows))}
        finally:
            mesh.M1 = old_input
        assert len(frames) == len(lighting) == len(rows)
        write_json(root / "poses" / f"{scene}.json", frames)
        write_json(input_path, identity)
        subprocess.run(["envs/sim/bin/python", str(PHASE1 / "code/path3_v2_render.py"), scene, str(root)], check=True)
        phase1.evaluate(root, scene)


def signed(root, scene):
    target = root / EVAL / "parts" / scene
    receipt = read(target / "receipt.json")
    assert receipt["input_binding"] == eval_identity(root, STEP, scene)
    inputs = read(root / "poses" / f"{scene}.input.json")
    assert inputs["boxes_sha256"] == sha256(root / f"{scene}-boxes.json")
    assert inputs["lighting_sha256"] == sha256(PHASE1 / "poses" / f"{scene}.json")
    payload = BASE.signed_score(target / "score.json", scene, target / "rgb" / f"{scene}_s0.pt")
    result = payload["drives"][f"{scene}_s0"]
    assert all(receipt[key] == result[key] for key in (*BASE.METRICS, "placement_ticks", "accepted", "scorer_sha"))
    return receipt


def comparison(run, output, scene, ticks):
    full = [torch.load(run / name / EVAL / "parts" / scene / "full.pt", map_location="cpu",
                       weights_only=True).numpy() for name in REGIMES]
    length = len(full[0])
    stills = {ticks[int(q * len(ticks))] for q in (.2, .5, .8)}
    output.mkdir(exist_ok=True)
    mp4 = output / f"{scene}.mp4"
    pending = mp4.with_suffix(".pending.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1024x578", "-r", "10", "-i", "-", "-threads", "2", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "19", str(pending)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        with video.stdin:
            for tick, images in enumerate(zip(*full, strict=True)):
                stem = f"t{tick:04d}"
                key = open_rgb(mesh.M1 / "keys" / scene / f"{stem}.jpg")
                panel = sheet((key, *(Image.fromarray(image) for image in images)), scene, tick, True,
                              ("MetaDrive Game Key", "Single Frame", "Camera VO · 0.1 s History",
                               "Camera VO · 0.5 s History"), " · 4k background, seed 0")
                video.stdin.write(panel.tobytes())
                if tick in stills:
                    panel.save(output / f"{scene}_{stem}.png")
        assert video.wait() == 0
    n_frames = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                        "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(pending)])
    assert int(n_frames) == length
    pending.replace(mp4)


def diagnostic_inputs(run, scene):
    return {"odometry": run / "odometry" / f"{scene}.json",
            **{name: run / name / f"{scene}-boxes.json" for name in REGIMES}}


def diagnose(run):
    from nuscenes.nuscenes import NuScenes

    path = run / "export/vo"
    path.mkdir(parents=True, exist_ok=True)
    nusc = NuScenes("v1.0-trainval", "data/nuscenes_full", verbose=False)
    manifest = read(mesh.SEALED / "stage1_manifest.json")
    for scene in read(mesh.M1 / "split.json")["scenes"]:
        rows = manifest[scene]
        inputs = diagnostic_inputs(run, scene)
        vo = read(inputs["odometry"])
        verify_histories(vo["rows"], rows)
        report = measure(nusc, scene, rows, vo, {name: read(inputs[name]) for name in REGIMES})
        report["input_sha256"] = {name: sha256(file) for name, file in inputs.items()}
        write_json(path / f"{scene}.json", report)
        print(scene, report["accuracy"]["gates"], report["accuracy"]["rpe"], flush=True)


def merge(run):
    baseline = read(PHASE1 / EVAL / "summary.json")
    assert baseline["seed"] == 0 and baseline["top_crop_rows"] == BASE.CROP == 32
    assert baseline["step"] == STEP and baseline["score_rgb_sha256"] == BASE.SCORE_RGB_SHA
    assert baseline["scorer_sha1_prefix"] == BASE.SCORER_SHA
    output = run / "export"
    diagnostics = output / "vo"
    manifest = read(mesh.SEALED / "stage1_manifest.json")
    if not all((diagnostics / f"{scene}.json").is_file() for scene in baseline["drives"]):
        diagnose(run)
    drives, reports = {}, {}
    hashes = set()
    for scene, old in baseline["drives"].items():
        results = {name: signed(run / name, scene) for name in REGIMES}
        assert all(r["placement_ticks"] == old["placement_ticks"] for r in results.values())
        assert all(r["accepted"] == results["single"]["accepted"] for r in results.values())
        inputs = diagnostic_inputs(run, scene)
        frames = read(inputs["single"])
        original = read(mesh.M1 / f"{scene}-boxes.json")
        assert set(original) == set(frames)
        report = read(diagnostics / f"{scene}.json")
        assert report["input_sha256"] == {name: sha256(file) for name, file in inputs.items()}
        reports[scene] = report
        vo = report["inference"]
        hashes.add((vo["checkpoint_sha256"], vo["config_sha256"]))
        rates = {name: vo["forward_ticks"] / vo["forward_seconds"][name] for name in REGIMES}
        metrics = {name: {k: r[k] for k in BASE.METRICS} for name, r in results.items()}
        drives[scene] = {
            "placement_ticks": old["placement_ticks"], "accepted_ticks": results["single"]["accepted"],
            "metrics": metrics, "delta_from_single": differences(metrics),
            "delta_from_previous_phase1": {k: metrics["single"][k] - old["phase1"][k] for k in BASE.METRICS},
            "identical_saved_baseline_box_frames": sum(original[key] == v for key, v in frames.items()),
            "inference_ticks": len(manifest[scene]), "forward_fps": rates,
            "history_updates": {name: sum(row["history"][name] is not None for row in vo["rows"]) for name in REGIMES[1:]},
            "gpu": vo["gpu"], "vo_accuracy": {k: v for k, v in report["accuracy"].items() if k != "rpe_samples"},
        }
    assert len(hashes) == 1
    ckpt, config = hashes.pop()
    assert len(drives) == 5 and sum(len(row["placement_ticks"]) for row in drives.values()) == 199
    macro = {name: {k: mean(row["metrics"][name][k] for row in drives.values()) for k in BASE.METRICS}
             for name in REGIMES}
    all_vo = [r["inference"] for r in reports.values()]
    timed_ticks = sum(vo["forward_ticks"] for vo in all_vo)
    gates = Counter(row["gate"] for vo in all_vo for row in vo["rows"])
    summary = {
        "step": STEP, "seed": 0, "signed_placement_ticks": 199, "top_crop_rows": BASE.CROP,
        "score_rgb_sha256": BASE.SCORE_RGB_SHA, "scorer_sha1_prefix": BASE.SCORER_SHA,
        "bevformer_checkpoint_sha256": ckpt, "bevformer_config_sha256": config,
        "previous_phase1_summary_sha256": sha256(PHASE1 / EVAL / "summary.json"),
        "phase1_renderer_sha256": {name: sha256(PHASE1 / "code" / f"{name}.py") for name in
                                   ("path3_mesh_control", "path3_v2_poses", "path3_v2_render", "path3_v2_shadow")},
        "macro": macro, "paired_delta_from_single": differences(macro),
        "drives": drives, "slices": summarize_slices(reports),
        "gpu_forward_fps": {name: timed_ticks / sum(vo["forward_seconds"][name] for vo in all_vo) for name in REGIMES},
        "gpu_throughput_note": "Batch-1 synchronized forward and decode, after the first tick of each drive. Excludes image loading, VO and renderer.",
        "inference_triplet_and_vo_wall_seconds": sum(vo["total_pipeline_seconds"] for vo in all_vo),
        "measured_triplet_and_vo_fps": sum(row["inference_ticks"] for row in drives.values()) /
                                         sum(vo["total_pipeline_seconds"] for vo in all_vo),
        "vo_mask_note": "Both temporal regimes share the same per-tick single-frame camera detections for dynamic masks.",
        "vo_gates": dict(gates),
        "vo_rpe": {span: {key: describe([value for r in reports.values()
                                        for value in r["accuracy"]["rpe_samples"][span][key]])
                          for key in ("position_m", "yaw_deg")} for span in ("1", "5")},
        "vo_cpu_seconds_per_tick": describe([row["cpu_seconds"] for vo in all_vo for row in vo["rows"]]),
        "inference_inputs": "Six causal RGB views, fixed intrinsics and extrinsics, ticks/timestamps. "
                            "Pose and CAN tables were absent from the inference working directory. "
                            "GT pose and annotation diagnostics ran separately after inference.",
        "vo_heading": "Scene-local heading, unwrapped radians. The last CAN slot is unwrapped degrees, "
                      "differenced by BEVFormer against the cached anchor. Other telemetry is zero.",
    }
    best = max(REGIMES, key=lambda name: macro[name]["car_f1"])
    summary["comparison_panels"] = best != "single"
    if summary["comparison_panels"]:
        for scene, row in drives.items():
            comparison(run, output / "panels", scene, row["placement_ticks"])
    write_json(output / "summary.json", summary)
    print(summary["macro"], summary["paired_delta_from_single"], flush=True)


def verify_histories(rows, manifest):
    assert [(row["tick"], row["t_us"]) for row in rows] == [(row["tick"], row["t_us"]) for row in manifest]
    for index, row in enumerate(rows):
        for name, spacing in zip(REGIMES[1:], (1, 5), strict=True):
            old = index - spacing
            expected = None
            if old >= 0 and all(r["gate"] == "ok" for r in rows[old + 1:index + 1]):
                if abs(row["t_us"] - rows[old]["t_us"] - spacing * 100_000) <= 20_000:
                    expected = rows[old]["tick"]
            assert row["history"][name] == expected, (index, name, row["history"][name], expected)


def differences(metrics):
    return {name: {key: value - metrics["single"][key] for key, value in metrics[name].items()}
            for name in REGIMES[1:]}


def summarize_slices(reports):
    definitions = {
        "first_sight_beyond_40m": "First ≥60%-visible car annotation within 50 m, and strictly beyond 40 m. Excludes scene-start observations.",
        "short_occlusion_reappearance": "A ≥60%-visible car in range after one or two consecutive ≤60%-visible keyframes, with a visible prior anchor.",
        "range_exit_false_persistence": "Car crosses 50 m and stays outside for five ticks. Count unmatched in-range car detections within 4 m of its last in-range world position.",
    }
    output = {}
    for key, definition in definitions.items():
        events = [event for report in reports.values() for event in report["detections"][key]]
        variants = {}
        for name in REGIMES:
            if key == "range_exit_false_persistence":
                values = [row["unmatched_ticks_of_next_five"][name] for row in events]
                variants[name] = {"events_with_ghost": sum(n > 0 for n in values), "ghost_ticks": sum(values)}
            else:
                values = [row["latency_ticks"][name] for row in events]
                variants[name] = {"on_event_tick": values.count(0), "within_three_ticks": sum(v is not None for v in values)}
        output[key] = {"events": len(events), "definition": definition, "results": variants}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("mode", choices=("evaluate", "diagnose", "merge"))
    parser.add_argument("scene")
    args = parser.parse_args()
    if args.mode == "evaluate":
        evaluate(args.run, args.scene)
    elif args.mode == "diagnose":
        diagnose(args.run)
    else:
        merge(args.run)
