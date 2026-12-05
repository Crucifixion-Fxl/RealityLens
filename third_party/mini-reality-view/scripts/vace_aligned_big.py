"""Plan and verify the dense aligned VACE training export."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle

from mrv.vace_windows import FRAMES, scene_windows
from mrv.wan_plan import CANON_LISTS, check_lists, check_split_membership

RUN = Path("runs/vace_aligned/big")
SCENARIOS = Path("data/scn_8k")
NUSCENES = Path("data/nuscenes_full/v1.0-trainval")
CAMS = (
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
)


def atomic_write(path, content):
    staged = path.with_suffix(path.suffix + ".partial")
    staged.write_text(content)
    staged.replace(path)


def plan(shards):
    splits = json.loads(Path(CANON_LISTS).read_text())
    ok, reason = check_lists(splits["train"], splits["dev"], splits, "full")
    if not ok:
        raise ValueError(reason)
    if any(not splits[split] for split in ("dev", "decision", "final")):
        raise ValueError("Missing holdout split")
    check_split_membership(splits["train"], splits, allowed=("train",))
    if set(splits["train"]) & set(splits["dev"]):
        raise ValueError("Dev scenes in the train split")
    with (SCENARIOS / "dataset_summary.pkl").open("rb") as stream:
        summary = pickle.load(stream)
    with (SCENARIOS / "dataset_mapping.pkl").open("rb") as stream:
        mapping = pickle.load(stream)
    present = {row["id"]: len(row["ts"]) for name, row in summary.items()
               if (SCENARIOS / mapping[name] / name).is_file()}
    scenes = sorted(set(splits["train"]) & present.keys())
    if not 0 < shards <= len(scenes):
        raise ValueError("Shard count exceeds available training scenes")

    records = {row["name"]: row for row in json.loads((NUSCENES / "scene.json").read_text())}
    counts = {scene: (records[scene]["nbr_samples"] - 1) * 5 + 1 for scene in scenes}
    if any(present[scene] != counts[scene] for scene in scenes):
        raise ValueError("ScenarioNet and nuScenes disagree on dense replay length")
    batches = [{} for _ in range(shards)]
    totals = [0] * shards
    for scene in sorted(scenes, key=lambda scene: (-counts[scene], scene)):
        shard = min(range(shards), key=totals.__getitem__)
        batches[shard][scene] = list(range(counts[scene]))
        totals[shard] += counts[scene]

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "shards").mkdir(exist_ok=True)
    files = {RUN / "train_scenes.txt": "\n".join(scenes) + "\n"}
    for shard, batch in enumerate(batches):
        files[RUN / "shards" / f"{shard:02d}.json"] = json.dumps(batch, sort_keys=True) + "\n"
    for path, content in files.items():
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Existing export has a different plan: {path}")
    for path, content in files.items():
        atomic_write(path, content)
    print(f"Frozen train={len(splits['train'])} dev={len(splits['dev'])} "
          f"decision={len(splits['decision'])} final={len(splits['final'])}")
    print(f"Present train={len(scenes)} ticks={sum(totals)} stride=1 shard_ticks={totals}")


def verify(shards):
    import numpy as np
    from PIL import Image

    def image(path, mode, size, digest=None):
        payload = path.read_bytes()
        with Image.open(BytesIO(payload)) as frame:
            frame.load()
            if frame.mode != mode or frame.size != size:
                raise ValueError(f"Unexpected mode or dimensions: {path}")
            if mode == "RGBA":
                alpha = frame.getchannel("A").histogram()
                if not alpha[255] or any(alpha[1:255]):
                    raise ValueError(f"Invalid coverage: {path}")
        if digest is not None:
            digest.update(path.relative_to(RUN).as_posix().encode())
            digest.update(hashlib.sha256(payload).digest())

    scenes = (RUN / "train_scenes.txt").read_text().splitlines()
    requested = {}
    for shard in range(shards):
        batch = json.loads((RUN / "shards" / f"{shard:02d}.json").read_text())
        if requested.keys() & batch.keys():
            raise ValueError("Scene assigned to multiple shards")
        requested.update(batch)
    if sorted(requested) != scenes:
        raise ValueError("Shard manifests do not match the frozen train intersection")
    splits = json.loads(Path(CANON_LISTS).read_text())
    check_split_membership(scenes, splits, allowed=("train",))
    if set(scenes) & set(splits["dev"]):
        raise ValueError("Dev scenes in the train export")

    root = RUN / "train"
    uses = {path.name for path in (root / "keys").iterdir() if path.is_dir()}
    if uses != set(scenes):
        raise ValueError("Exported scene directories do not match the plan")
    counts = {}
    targets, controls = hashlib.sha256(), hashlib.sha256()
    for scene in scenes:
        keys = root / "keys" / scene
        ticks = json.loads((keys / "ticks.json").read_text())
        if (not (keys / "DONE").is_file() or not ticks["complete"] or
                sorted(map(int, ticks["ticks"])) != requested[scene]):
            raise ValueError(f"Incomplete aligned export: {scene}")
        for tick in requested[scene]:
            stem = f"t{tick:04d}"
            image(keys / f"{stem}.jpg", "RGB", (512, 288), targets)
            image(root / "control" / scene / f"{stem}.png", "RGBA", (512, 288), controls)
            for cam in CAMS:
                path = root / "cams" / scene / f"{stem}_{cam}"
                image(path.with_suffix(".jpg"), "RGB", (448, 252))
                depth = np.load(path.with_suffix(".depth.npy"), allow_pickle=False)
                if depth.shape != (252, 448) or depth.dtype != np.float32 or not np.isfinite(depth).all() or depth.min() < 0:
                    raise ValueError(f"Invalid metric depth: {path}.depth.npy")
        counts[scene] = len(requested[scene])
        print(f"Verified {scene} {counts[scene]} ticks", flush=True)

    windows = scene_windows(root, scenes)
    if {scene for scene, _ in windows} != set(scenes):
        raise ValueError("Missing valid training windows")
    identity = hashlib.sha256(targets.digest() + controls.digest()).hexdigest()
    result = {"frames": FRAMES, "dataset_sha256": identity, "windows": windows}
    atomic_write(RUN / "tick_counts.json", json.dumps(counts, indent=2) + "\n")
    atomic_write(RUN / "control.sha256", controls.hexdigest() + "\n")
    atomic_write(RUN / "windows.json", json.dumps(result, indent=2) + "\n")
    print(f"VERIFIED {len(scenes)} scenes {sum(counts.values())} ticks {len(windows)} windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "verify"))
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    (plan if args.mode == "plan" else verify)(args.shards)
