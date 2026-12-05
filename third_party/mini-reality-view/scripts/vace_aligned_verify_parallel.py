"""Same checks and same output files as vace_aligned_big.py verify, but scenes are checked in parallel.

Each worker runs the full per-scene checks and returns the ordered (relpath, sha256) pairs; the parent feeds them
into the two digests in the original scene / tick order, so control.sha256 and windows.json are byte-identical.
"""

import hashlib
from io import BytesIO
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vace_aligned_big as big  # noqa: E402
from mrv.vace_windows import FRAMES, scene_windows  # noqa: E402
from mrv.wan_plan import CANON_LISTS, check_split_membership  # noqa: E402

RUN, CAMS = big.RUN, big.CAMS
ROOT = RUN / "train"


def image(path, mode, size, out=None):
    payload = path.read_bytes()
    with Image.open(BytesIO(payload)) as frame:
        frame.load()
        if frame.mode != mode or frame.size != size:
            raise ValueError(f"Unexpected mode or dimensions: {path}")
        if mode == "RGBA":
            alpha = frame.getchannel("A").histogram()
            if not alpha[255] or any(alpha[1:255]):
                raise ValueError(f"Invalid coverage: {path}")
    if out is not None:
        out.append((path.relative_to(RUN).as_posix().encode(), hashlib.sha256(payload).digest()))


def check_scene(job):
    scene, ticks_wanted = job
    keys = ROOT / "keys" / scene
    ticks = json.loads((keys / "ticks.json").read_text())
    if (not (keys / "DONE").is_file() or not ticks["complete"] or
            sorted(map(int, ticks["ticks"])) != ticks_wanted):
        raise ValueError(f"Incomplete aligned export: {scene}")
    targets, controls = [], []
    for tick in ticks_wanted:
        stem = f"t{tick:04d}"
        image(keys / f"{stem}.jpg", "RGB", (512, 288), targets)
        image(ROOT / "control" / scene / f"{stem}.png", "RGBA", (512, 288), controls)
        for cam in CAMS:
            path = ROOT / "cams" / scene / f"{stem}_{cam}"
            image(path.with_suffix(".jpg"), "RGB", (448, 252))
            depth = np.load(path.with_suffix(".depth.npy"), allow_pickle=False)
            if depth.shape != (252, 448) or depth.dtype != np.float32 or not np.isfinite(depth).all() or depth.min() < 0:
                raise ValueError(f"Invalid metric depth: {path}.depth.npy")
    return scene, targets, controls


def main(shards, workers):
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
    uses = {path.name for path in (ROOT / "keys").iterdir() if path.is_dir()}
    if uses != set(scenes):
        raise ValueError("Exported scene directories do not match the plan")

    results = {}
    with Pool(workers) as pool:
        for scene, t, c in pool.imap_unordered(check_scene, [(s, requested[s]) for s in scenes]):
            results[scene] = (t, c)
            print(f"Verified {scene} {len(requested[scene])} ticks ({len(results)}/{len(scenes)})", flush=True)
    targets, controls = hashlib.sha256(), hashlib.sha256()
    counts = {}
    for scene in scenes:
        t, c = results[scene]
        for rel, sha in t:
            targets.update(rel)
            targets.update(sha)
        for rel, sha in c:
            controls.update(rel)
            controls.update(sha)
        counts[scene] = len(requested[scene])

    windows = scene_windows(ROOT, scenes)
    if {scene for scene, _ in windows} != set(scenes):
        raise ValueError("Missing valid training windows")
    identity = hashlib.sha256(targets.digest() + controls.digest()).hexdigest()
    result = {"frames": FRAMES, "dataset_sha256": identity, "windows": windows}
    big.atomic_write(RUN / "tick_counts.json", json.dumps(counts, indent=2) + "\n")
    big.atomic_write(RUN / "control.sha256", controls.hexdigest() + "\n")
    big.atomic_write(RUN / "windows.json", json.dumps(result, indent=2) + "\n")
    print(f"VERIFIED {len(scenes)} scenes {sum(counts.values())} ticks {len(windows)} windows", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
