"""Freeze disjoint official-val scenes and build camera-only Path 3 rig manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

from mrv.nusc import CAMS
from path3_metrics import write_json
from temporal_manifest import scene_rows


def main():
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import train, val

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/path3_m1"))
    p.add_argument("--scenes", nargs=5)
    p.add_argument("--dataroot", default="data/nuscenes_full")
    args = p.parse_args()
    source = {
        "model_a_dense_train": Path("data/temporal_lists.json"),
        "vace_train": Path("runs/vace_aligned/big/train_scenes.txt"),
        "detector_calibration": Path("tmp/bev_otherval84.txt"),
    }
    raw = {name: path.read_bytes() for name, path in source.items()}
    blocked = {name: set(json.loads(data)["train"] if name == "model_a_dense_train" else data.decode().split())
               for name, data in raw.items()}
    blocked["model_a_keyframe_train_and_init"] = set(train)
    assert len(blocked["detector_calibration"]) == 84
    assert len(blocked["model_a_dense_train"]) == len(blocked["vace_train"]) == 144
    scenario_dirs = {}
    for directory in sorted(Path("data/scn_val").glob("scn_val*")):
        for file in pickle.loads((directory / "dataset_summary.pkl").read_bytes()):
            scenario_dirs[Path(file).stem.split("_")[-1]] = str(directory)
    eligible = (set(val) & scenario_dirs.keys()) - set.union(*blocked.values())
    if not args.scenes:
        root = Path(args.dataroot) / "v1.0-trainval"
        logs = {log["token"]: log["location"] for log in json.loads((root / "log.json").read_text())}
        for s in json.loads((root / "scene.json").read_text()):
            if s["name"] in eligible:
                print(s["name"], s["nbr_samples"], logs[s["log_token"]], s["description"], sep=" | ")
        return

    assert len(set(args.scenes)) == 5 and set(args.scenes) <= eligible, "scene list is not disjoint official validation"
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "split.json").exists(), "the scene list is already frozen"
    nusc = NuScenes("v1.0-trainval", args.dataroot, verbose=False)
    scenes = {s["name"]: s for s in nusc.scene}
    nearest, stage1, proof = {}, {}, {}
    for name in args.scenes:
        scene = scenes[name]
        sample_token = scene["first_sample_token"]
        tokens = []
        while sample_token:
            tokens.append(sample_token)
            sample_token = nusc.get("sample", sample_token)["next"]
        ticks = {str(t): tokens[t // 5] if t % 5 == 0 else None for t in range(5 * (len(tokens) - 1) + 1)}
        nearest[name] = scene_rows(nusc, scene, ticks)
        stage1[name] = scene_rows(nusc, scene, ticks, causal=True)
        for row in stage1[name]:
            row["anchor_token"] = tokens[row["tick"] // 5]
        first = nusc.get("sample", tokens[0])
        calibs = {camera: nusc.get("calibrated_sensor", nusc.get("sample_data", first["data"][camera])["calibrated_sensor_token"])
                  for camera in CAMS + ["LIDAR_TOP"]}
        write_json(args.out / f"{name}_calib.json", calibs)
        missing = {f for row in nearest[name] + stage1[name] for f in row["files"]
                   if not (Path(args.dataroot) / f).is_file()}
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} missing camera exposures, including {min(missing)}")
        proof[name] = {
            "official_val": name in val, "excluded_from": sorted(blocked), "scenario_dir": scenario_dirs[name],
            "location": nusc.get("log", scene["log_token"])["location"], "description": scene["description"],
            "scene_token": scene["token"], "ticks": len(ticks), "model_a_usable_ticks": sum(r["ok"] for r in nearest[name]),
            "stage1_ticks": len(stage1[name]),
            "stage1_offsets_ms": [min(min(r["off_ms"]) for r in stage1[name]), max(max(r["off_ms"]) for r in stage1[name])],
        }
    write_json(args.out / "stage1_manifest.json", stage1)
    write_json(args.out / "model_a_manifest.json", nearest)
    write_json(args.out / "model_a_lists.json", {"dev": args.scenes})
    write_json(args.out / "split.json", {
        "scenes": args.scenes, "per_drive": proof, "official_val_count": len(val),
        "official_val_sha256": hashlib.sha256("\n".join(sorted(val)).encode()).hexdigest(),
        "exclusion_lists": {key: {"path": str(path), "count": len(blocked[key]),
                                  "sha256": hashlib.sha256(raw[key]).hexdigest()}
                            for key, path in source.items()},
        "model_a_keyframe_training_and_initialization": "restricted to the official nuScenes train split",
    })
    print("FROZEN", *args.scenes, flush=True)


if __name__ == "__main__":
    main()
