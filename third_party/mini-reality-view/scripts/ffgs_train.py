"""Render full-resolution real TPV controls for the frozen dense sim train split."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes

from ffgs_chase import KH, KW, PIN, SceneIndex, SingleFrame, tick_geometry
from temporal_manifest import scene_rows

BIG = Path("runs/vace_aligned/big")
RUN = Path("runs/vace_mix")
DATA = Path("data/nuscenes_full")
REPO = Path("ext/DrivingForward")


def publish(path, obj):
    staged = path.with_suffix(".partial")
    staged.write_text(json.dumps(obj) + "\n")
    staged.replace(path)


def plans():
    scenes = (BIG / "train_scenes.txt").read_text().splitlines()
    split = json.loads(Path("data/temporal_lists.json").read_text())
    holdout = set().union(*(split[key] for key in ("dev", "decision", "final")))
    if len(scenes) != 144 or sorted(split["train"]) != sorted(scenes) or set(scenes) & holdout:
        raise ValueError("Expected the frozen 144 training scenes")
    shards = {p.stem: json.loads(p.read_text()) for p in sorted((BIG / "shards").glob("[0-9][0-9].json"))}
    if sorted(scene for shard in shards.values() for scene in shard) != sorted(scenes):
        raise ValueError("Shard plans must cover each training scene once")
    return shards


@torch.inference_mode()
def render(shard):
    plan = plans()[shard]
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise ValueError(f"Expected DrivingForward {PIN}, found {revision}")
    weights = REPO / "weights_SF"
    identity = {"revision": revision, "tpv_wh": [KW, KH], "weights": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (weights / "depth_net.pth", weights / "gs_net.pth")
    }}
    provenance = RUN / "shards" / f"{shard}.model.json"
    if provenance.exists() and json.loads(provenance.read_text()) != identity:
        raise ValueError(f"{shard}: existing controls have different model weights")
    publish(provenance, identity)

    print(f"LOADING_NUSCENES {torch.cuda.get_device_name(0)}", flush=True)
    nusc = NuScenes("v1.0-trainval", str(DATA), verbose=False)
    by_name = {row["name"]: row for row in nusc.scene}
    model = SingleFrame(REPO.resolve(), weights, "tpv")
    counts, total_bytes = {}, 0
    digest = hashlib.sha256(provenance.read_bytes())
    started = perf_counter()
    for scene, ticks in plan.items():
        keys = BIG / "train" / "keys" / scene
        manifest = json.loads((keys / "ticks.json").read_text())
        if not (keys / "DONE").is_file() or not manifest["complete"] or sorted(map(int, manifest["ticks"])) != ticks:
            raise ValueError(f"{scene}: dense game key plan is incomplete")
        index = SceneIndex(nusc, scene)
        if any(manifest["ticks"][str(tick)] != index.samples[tick // 5] for tick in ticks[::5]):
            raise ValueError(f"{scene}: keyframe tokens differ from nuScenes")
        rows = scene_rows(nusc, by_name[scene], manifest["ticks"])
        out = RUN / "control" / scene
        out.mkdir(parents=True, exist_ok=True)
        mapping = out / "rig.json"
        if mapping.exists() and rows != json.loads(mapping.read_text()):
            raise ValueError(f"{scene}: resumed controls have a different rig mapping")
        publish(mapping, rows)
        digest.update(mapping.read_bytes())
        for row in rows:
            tick = row["tick"]
            stem = f"t{tick:04d}"
            if not (keys / f"{stem}.jpg").is_file():
                raise FileNotFoundError(f"{scene}/{stem}: missing game key")
            path = out / f"{stem}.npz"
            if not path.exists():
                inputs = model.batch(DATA, *tick_geometry(index, row))
                rgb, _, alpha = model.chase_frame(inputs, coverage=True, crop_top=0)
                with path.with_suffix(".partial").open("wb") as stream:
                    np.savez(stream, rgb=rgb.permute(1, 2, 0).contiguous().numpy(), alpha=alpha.numpy())
                path.with_suffix(".partial").replace(path)
            payload = path.read_bytes()
            total_bytes += len(payload)
            digest.update(f"{scene}/{path.name}".encode())
            digest.update(hashlib.sha256(payload).digest())
        counts[scene] = len(rows)
        print(f"REAL_CONTROLS {scene} {len(rows)} ticks, {sum(counts.values())} done in "
              f"{perf_counter() - started:.1f}s", flush=True)
    publish(RUN / "shards" / f"{shard}.done", {
        "counts": counts, "bytes": total_bytes, "sha256": digest.hexdigest(), "model": identity,
    })


def verify():
    from mrv.vace_windows import FRAMES

    windows = json.loads((BIG / "windows.json").read_text())
    total_bytes, total_ticks = 0, 0
    expected_windows, digests = [], []
    model = None
    for name, plan in plans().items():
        record = json.loads((RUN / "shards" / f"{name}.done").read_text())
        if record["counts"] != {scene: len(ticks) for scene, ticks in plan.items()}:
            raise ValueError(f"{name}: shard tick counts differ from the dense keys")
        if model is not None and record["model"] != model:
            raise ValueError(f"{name}: shard used different model weights")
        model = record["model"]
        for scene, ticks in plan.items():
            out = RUN / "control" / scene
            if sorted(path.name for path in out.glob("t*.npz")) != [f"t{tick:04d}.npz" for tick in ticks]:
                raise ValueError(f"{scene}: incomplete real controls")
            expected_windows.extend([scene, first] for first in range(5, len(ticks) - FRAMES + 1, 8))
        digests.append(record["sha256"])
        total_bytes += record["bytes"]
        total_ticks += sum(record["counts"].values())
    if windows["frames"] != FRAMES or windows["windows"] != sorted(expected_windows):
        raise ValueError("Real and sim windows differ")
    result = {**windows, "dataset_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(),
              "ticks": total_ticks, "bytes": total_bytes}
    publish(RUN / "windows.json", result)
    print(f"VERIFIED_REAL {total_ticks} ticks, {total_bytes} bytes, {len(expected_windows)} windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", help="Dense train shard ID, or verify")
    args = parser.parse_args()
    verify() if args.shard == "verify" else render(args.shard)
