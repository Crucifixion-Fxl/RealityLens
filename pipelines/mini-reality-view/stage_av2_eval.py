"""Stage fixed development and final-evaluation routes from the official AV2 Sensor validation split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from stage_av2_train import atomic_write, dump_json, fetch_log, select_pairs

# Chosen using map city and ego motion before running either model. The pilot turn is a development route.
ROUTES = {
    "val": {
        "a7636fca-4d9e-3052-bef2-af0ce5d1df74": "PIT",
        "ecbe6def-7560-352c-8822-b2b92613e1e4": "DTW",
        "02a00399-3857-444e-8db3-a8f58489c394": "MIA",
        "9e9bcfb7-601d-3d80-bc12-ef7025174beb": "PIT",
        "1da4a0aa-22ae-3958-856d-05303de1f576": "WDC",
    },
    "test": {
        "182ba3f7-b89a-36cc-ae40-32a341b0d3e9": "MIA",
        "20dd185d-b4eb-3024-a17a-b4e5d8b15b65": "DTW",
        "05fa5048-f355-3274-b565-c0ddc547b315": "PIT",
    },
}


# The default last WDC window has no unmasked pixels. Use the middle candidate of the
# three-window plan instead; both retained windows have supervision in the AV2 cuboids.
WDC_LOG = "1da4a0aa-22ae-3958-856d-05303de1f576"


def wdc_pairs(stamps, pose_ts, xy, count):
    candidates = select_pairs(stamps, pose_ts, xy, count=3)
    if [p["start_index"] for p in candidates] != [0, 128, 244] or count != 2:
        raise ValueError("Unexpected WDC window plan")
    return candidates[:2]


def stage_route(root, log, workers):
    selector = wdc_pairs if log == WDC_LOG else select_pairs
    pairs = fetch_log(root, log, count=2, workers=workers, split="val", min_clips=2, pair_selector=selector)
    if len(pairs) != 2:
        raise ValueError(f"{log} does not have two paired clips")


def write_split(root):
    if set(ROUTES["val"]) & set(ROUTES["test"]):
        raise ValueError("Development and final-evaluation routes overlap")
    dump_json(root / "eval-split.json", {
        "dataset": "Argoverse 2 Sensor", "official_split": "val", "clips_per_log": 2, "routes": ROUTES,
        "clip_plan_overrides": {WDC_LOG: {"target_start_indices": [0, 128], "fully_masked_start": 244}},
    })


def archive_superseded(root):
    # Migrate a cache produced from the first plan without disturbing any other outputs.
    stem = f"{WDC_LOG}_315971516799927213"
    for kind, extension in (("pairs", ".npz"), ("cache", ".pt")):
        old = root / kind / "val" / (stem + extension)
        if old.exists():
            dest = root / "eval-selection/rejected" / old.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest = dest.with_name(f"{stem}-{time.time_ns()}{extension}")
            old.replace(dest)


def main(args):
    write_split(args.root)
    logs = [log for partition in ROUTES.values() for log in partition]

    def stage(log):
        stage_route(args.root, log, args.workers)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(stage, logs))
    archive_superseded(args.root)
    for split, routes in ROUTES.items():
        atomic_write(args.root / f"{split}-logs.txt", ("\n".join(routes) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("tmp/mini-reality-view-av2/scaled"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=14, help="HTTP workers per route")
    main(parser.parse_args())
