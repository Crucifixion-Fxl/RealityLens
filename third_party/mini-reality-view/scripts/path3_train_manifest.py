"""Build and validate the Path 3 10 Hz manifests for the frozen training drives."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from path3_metrics import write_json

ROOT = Path("runs/path3_train")
DENSE = Path("runs/vace_aligned/big")


def build(weights):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import train
    from temporal_manifest import scene_rows

    names = (DENSE / "train_scenes.txt").read_text().split()
    if len(names) != 144 or len(set(names)) != 144 or set(names) - set(train):
        raise ValueError("Expected 144 distinct official train drives")
    schedule = {}
    for path in sorted((DENSE / "shards").glob("*.json")):
        shard = json.loads(path.read_text())
        if schedule.keys() & shard.keys():
            raise ValueError(f"Repeated drives in {path}")
        schedule.update(shard)
    if set(schedule) != set(names):
        raise ValueError("Dense shard membership differs from the frozen train list")

    nusc = NuScenes("v1.0-trainval", "data/nuscenes_full", verbose=False)
    scenes = {scene["name"]: scene for scene in nusc.scene}
    manifest = {}
    missing_ticks = {}
    for name in names:
        scene = scenes[name]
        anchors = []
        token = scene["first_sample_token"]
        while token:
            anchors.append(token)
            token = nusc.get("sample", token)["next"]
        dense_ticks = list(range(5 * (len(anchors) - 1) + 1))
        if schedule[name] != dense_ticks:
            raise ValueError(f"{name}: dense train ticks differ from the nuScenes timeline")
        ticks = {str(t): anchors[t // 5] if t % 5 == 0 else None for t in dense_ticks}
        rows = scene_rows(nusc, scene, ticks, causal=True)
        if not rows:
            raise ValueError(f"{name}: no complete causal rig")
        covered = {row["tick"] for row in rows}
        missing = sorted(set(dense_ticks) - covered)
        if missing:
            missing_ticks[name] = missing
            print(f"{name}: no complete causal rig for ticks {missing}", flush=True)
        for row in rows:
            row["anchor_token"] = anchors[row["tick"] // 5]
        manifest[name] = rows

    shards = [[] for _ in weights]
    loads = [0 for _ in weights]
    for name in sorted(names, key=lambda name: (-len(manifest[name]), name)):
        shard = min(range(len(weights)), key=lambda i: (loads[i] + len(manifest[name])) / weights[i])
        shards[shard].append(name)
        loads[shard] += len(manifest[name])
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "stage1_manifest.json", manifest)
    write_json(ROOT / "coverage.json", {"dense_ticks": sum(map(len, schedule.values())),
                                        "causal_ticks": sum(loads), "missing_ticks": missing_ticks})
    for index, shard in enumerate(shards):
        path = ROOT / f"shard-{index:02d}.txt"
        tmp = path.with_suffix(".partial")
        tmp.write_text("".join(f"{scene}\n" for scene in sorted(shard)))
        tmp.replace(path)
        print(f"shard-{index:02d}: {len(shard)} drives, {loads[index]} ticks, first {min(shard)}")
    print(f"MANIFEST {len(names)} official train drives, {sum(loads)} causal ticks", flush=True)


def vector(values, size):
    return isinstance(values, list) and len(values) == size and all(
        type(value) in (float, int) and math.isfinite(value) for value in values
    )


def validate(path, scene, rows):
    frames = json.loads(path.read_text())
    if set(frames) != {f"{scene}/t{row['tick']:04d}" for row in rows}:
        raise ValueError("tick keys do not match the dense sweep manifest")
    labels = Counter()
    scores = []
    for row in rows:
        frame = frames[f"{scene}/t{row['tick']:04d}"]
        if (frame["scene"], frame["tick"], frame["t_us"], frame["sample_token"]) != (
            scene, row["tick"], row["t_us"], row["token"]
        ):
            raise ValueError(f"tick {row['tick']} metadata mismatch")
        if not vector(frame["lidar2ego_t"], 3) or not vector(frame["lidar2ego_r"], 4):
            raise ValueError(f"tick {row['tick']} invalid lidar2ego")
        if not all(isinstance(frame[key], list) for key in ("boxes", "scores", "labels")):
            raise ValueError(f"tick {row['tick']} invalid detection lists")
        for box, score, label in zip(frame["boxes"], frame["scores"], frame["labels"], strict=True):
            if (not vector(box, 9) or type(score) not in (float, int) or not 0.2 <= score <= 1
                    or not isinstance(label, str) or not label):
                raise ValueError(f"tick {row['tick']} invalid detection")
            labels[label] += 1
            scores.append(score)
    return {"ticks": len(rows), "boxes": len(scores), "classes": dict(labels),
            "score_range": [min(scores), max(scores)] if scores else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planner = commands.add_parser("build")
    planner.add_argument("weights", nargs="+", type=float)
    checker = commands.add_parser("check")
    checker.add_argument("root", type=Path)
    checker.add_argument("scenes", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        if len(args.weights) > 144 or any(not math.isfinite(w) or w < 1 for w in args.weights):
            parser.error("provide up to 144 finite worker weights of at least 1")
        build(args.weights)
        return
    manifest = json.loads((args.root / "stage1_manifest.json").read_text())
    for scene in args.scenes.read_text().split():
        try:
            stats = validate(args.root / f"{scene}-boxes.json", scene, manifest[scene])
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"{scene}: {error}", file=sys.stderr)
            print(scene)
        else:
            print(f"{scene}: {json.dumps(stats, sort_keys=True)}", file=sys.stderr)


if __name__ == "__main__":
    main()
