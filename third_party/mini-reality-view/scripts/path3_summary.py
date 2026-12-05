"""Assemble the five-drive Path 3 audit after all evaluation jobs finish."""
import argparse
import json
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess

from mrv.wan_plan import weights_resolved
from path3_metrics import aggregate, phases, ratios, write_json


def read(path):
    return json.loads(path.read_text())


def main(root):
    split = read(root / "split.json")
    scenes = split["scenes"]
    signed = read(root / "model_a_signed.json")
    assert set(signed["drives"]) == {f"{scene}_s0" for scene in scenes}
    assert signed["binding"]["bound_before_scoring"] and signed["binding"]["from_lat"]
    assert signed["binding"]["score_rgb"] == "a99309e3d39ae08f9bc8d567a3c318974f9b4bfd14638e2ccfeea52b714a6d7f"
    assert weights_resolved(signed["binding"]["weights"])
    manifest = read(root / "stage1_manifest.json")
    drives = {}
    all_rows = []
    for scene in scenes:
        stage, baseline = read(root / f"{scene}-judge.json"), signed["drives"][f"{scene}_s0"]
        assert baseline["scorer_sha"] == "764dd3ec95db" and baseline["placement_ticks"]
        all_rows.extend(stage["ticks"])
        common = aggregate([r for r in stage["ticks"] if r["tick"] in baseline["placement_ticks"]])
        panels = sorted((root / "panels").glob(f"{scene}_t*.png"))
        overlays = sorted((root / "overlays").glob(f"{scene}_t*.png"))
        assert len(panels) == len(overlays) == 3
        mp4 = root / "panels" / f"{scene}.mp4"
        video = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,duration,nb_frames", "-of", "json", str(mp4),
        ]))["streams"][0]
        assert (video["width"], video["height"], video["avg_frame_rate"]) == (1024, 578, "10/1")
        assert float(video["duration"]) >= 10 and int(video["nb_frames"]) == len(stage["ticks"])
        assert len(list((root / "controls" / scene).glob("t*.png"))) == len(stage["ticks"])
        age = [-min(r["off_ms"]) for r in manifest[scene]]
        drives[scene] = {
            "stage1": stage["phases"], "stage1_at_signed_placement_ticks": common,
            "phase_gate": stage["intermediate_gate"], "box_3d_keyframes": stage["box_3d"],
            "stage1_camera_oldest_exposure_ms": {"median": median(age),
                                                  "p95": quantiles(age, n=20, method="inclusive")[18], "max": max(age)},
            "model_a_signed": {k: baseline[k] for k in
                               ("car_f1", "road_iou", "recall", "ghosts", "scorer_sha",
                                "accepted", "placement_ticks", "ticks")},
            "panels": [str(p.relative_to(root)) for p in panels],
            "overlays": [str(p.relative_to(root)) for p in overlays],
            "video": {"path": str(mp4.relative_to(root)), **video},
        }
    overall = phases(all_rows)
    mean_fields = ("f1", "hull_iou", "near_car_recall")
    macro = {phase: {k: mean(v) if (v := [d["stage1"][phase][k] for d in drives.values()
                                          if d["stage1"][phase][k] is not None]) else None
                     for k in mean_fields} for phase in overall}
    box_3d = {label: ratios(*(sum(d["box_3d_keyframes"][label][k] for d in drives.values())
                             for k in ("tp", "fp", "fn")))
              for label in drives[scenes[0]]["box_3d_keyframes"]}
    write_json(root / "summary.json", {
        "split": split, "per_drive": drives, "stage1_pooled": overall, "stage1_drive_mean": macro,
        "box_3d_keyframes_pooled": box_3d,
        "model_a_signed_mean_car_f1": mean(d["model_a_signed"]["car_f1"] for d in drives.values()),
        "stage1_mean_f1_at_signed_placement_ticks": mean(d["stage1_at_signed_placement_ticks"]["f1"] for d in drives.values()),
        "model_a_scorer_binding": signed["binding"],
        "model_a": {"checkpoint": "runs/longA/ckpt_20000.pt", "method": "independent", "seed": 0,
                    "precision": "fp16", "batch": 5, "camera_timing": "signed baseline nearest exposures"},
        "stage1_protocol": {
            "checkpoint": "bevformer_r101_dcn_24ep.pth", "score_threshold": .3, "frame": [512, 288],
            "fixed_calib": True, "zero_canbus": True, "previous_bev": False,
            "camera_timing": "latest preceding exposure from each camera, no warmup data when the six-view rig is incomplete",
            "car_matching": "Hungarian mask IoU >= 0.3, visible box height >= 8px, ego excluded",
            "hull_iou": "pooled car-pixel intersection over union",
            "near_car": "within 15m of ego by ground intersection of the game's visible car-mask bottom",
            "box_3d": "keyframes, within 50m of ego, greedy class-specific centre distance <= 2m against annotated boxes with lidar points",
        },
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root)
