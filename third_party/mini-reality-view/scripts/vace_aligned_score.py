"""Run the signed RGB scorer and verify the matched aligned-VACE comparisons."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import torch

from vace_aligned import ALPHA_THRESHOLD, RAW
from mrv.guide import CROP, KW

METRICS = ("car_f1", "recall", "road_iou", "ghosts")


def read(path):
    return json.loads(path.read_text())


def score(directory, output):
    subprocess.run([sys.executable, "scripts/score_rgb.py", "--rgb", str(directory), "--out", str(output)], check=True)
    return read(output)


def matched(scores, reference):
    actual_runs = scores["drives"]
    signed_runs = reference["drives"]
    if "binding" in reference:
        for field in ("temporal_metrics", "weights"):
            if scores["binding"][field] != reference["binding"][field]:
                raise ValueError(f"Signed scorer differs at {field}")
    if actual_runs.keys() != signed_runs.keys():
        raise ValueError("Compared drive sets differ")
    for key, actual in actual_runs.items():
        signed = signed_runs[key]
        for field in ("scorer_sha", "ticks", "accepted", "placement_ticks"):
            if actual[field] != signed[field]:
                raise ValueError(f"{key}: mismatched {field}")
        if actual["ghost_per_tick"].keys() != signed["ghost_per_tick"].keys():
            raise ValueError(f"{key}: accepted tick sets differ")


def coverage_counts(directory, name, record):
    scene = name.rsplit("_s", 1)[0]
    run = torch.load(directory / "rgb" / f"{name}.pt", map_location="cpu", weights_only=True)
    index = {tick: i for i, tick in enumerate(run["ticks"].tolist())}
    counts = {"covered": 0, "uncovered": 0}
    for tick in record["placement_ticks"]:
        alpha = run["alpha"][index[tick], CROP:].numpy()
        path = Path("runs/judge/keycache10_m2f") / f"{scene}_t{tick:04d}.npz"
        with np.load(path) as masks:
            cars = np.unpackbits(masks["cars"], axis=-1)[..., :KW].astype(bool)
        for car in cars:
            covered = (alpha[car] >= ALPHA_THRESHOLD).mean() >= 0.5
            counts["covered" if covered else "uncovered"] += 1
    return counts


def sim_summary(out):
    aligned = score(out / "aligned", out / "aligned.json")
    wrong = score(out / "wrong", out / "wrong.json")
    sixview = read(Path("runs/vace_sixview/eval/step-03000/sixview.json"))
    matched(aligned, sixview)
    matched(wrong, aligned)
    return {
        name: {
            arm: {field: scores["drives"][name][field] for field in METRICS}
            for arm, scores in (("aligned", aligned), ("wrong", wrong))
        } | {field: rec[field] for field in ("accepted", "placement_ticks")}
        for name, rec in aligned["drives"].items()
    }


def real_summary(out, ffgs, aligned=None):
    if aligned is None:
        aligned = score(out / "rgb", out / "score.json")
    raw = read(RAW / "score.json")
    difix = read(Path("runs/ffgs/difix-3763008/difix/score.json"))
    signed = read(Path("runs/troll/m_A20k_indep_dev.json"))
    a20k = {"drives": {key: signed["drives"][key] for key in raw["drives"]}}
    arms = {"aligned": aligned, "raw": raw, "difix": difix, "A20k": a20k}
    for scores in arms.values():
        matched(aligned, scores)
    rows = aligned["drives"]
    if sum(rec["accepted"] for rec in rows.values()) != 796 or sum(len(rec["placement_ticks"]) for rec in rows.values()) != 173:
        raise ValueError("Expected 796 accepted frames and 173 placement ticks")
    drives = {
        name: {arm: {field: data["drives"][name][field] for field in METRICS} for arm, data in arms.items()}
        | {"accepted": record["accepted"], "placement_ticks": len(record["placement_ticks"]),
           "game_key_cars": coverage_counts(ffgs, name, record)}
        for name, record in rows.items()
    }
    means = {arm: {field: statistics.mean(rec[arm][field] for rec in drives.values()) for field in METRICS}
             for arm in arms}
    return {"drives": drives, "mean": means, "covered_definition": "At least half of the signed key car mask has opacity >= 0.10"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ffgs", type=Path)
    args = parser.parse_args()
    result = real_summary(args.out, args.ffgs) if args.ffgs else sim_summary(args.out)
    summary = json.dumps(result, indent=2) + "\n"
    (args.out / "summary.json").write_text(summary)
    print(summary, flush=True)
