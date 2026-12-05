"""Pair 10 Hz game keys with the nearest real exposure from each camera in the scene.

  python scripts/temporal_manifest.py --keys data/sim/keys_tpv10 --out data/temporal_manifest.json

Tick 5k takes nuScenes sample k's timestamp. Intermediate ticks interpolate the
adjacent sample times. Ties go to the earlier exposure. By default a tick is
marked unusable if any camera is over 50 ms away or its rig bundle repeats.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrv.nusc import CAMS


def scene_rows(nusc, scene, ticks, max_ms=50.0, causal=False):
    samples = []
    token = scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]
    times = [sample["timestamp"] for sample in samples]
    chains = {}
    for camera in CAMS:
        sweep = nusc.get("sample_data", samples[0]["data"][camera])
        while sweep["prev"]:
            sweep = nusc.get("sample_data", sweep["prev"])
        timestamps, filenames = [], []
        while True:
            timestamps.append(sweep["timestamp"])
            filenames.append(sweep["filename"])
            if not sweep["next"]:
                break
            sweep = nusc.get("sample_data", sweep["next"])
        chains[camera] = (np.array(timestamps), filenames)

    rows, previous, seq = [], None, 0
    for tick in sorted(map(int, ticks)):
        key, remainder = divmod(tick, 5)
        time_us = times[key]
        if key + 1 < len(times):
            time_us += (remainder / 5) * (times[key + 1] - time_us)
        files, offsets = [], []
        for timestamps, filenames in chains.values():
            if causal:
                j = int(np.searchsorted(timestamps, time_us, side="right") - 1)
                if j < 0:
                    break
            else:
                j = int(np.argmin(np.abs(timestamps - time_us)))
            files.append(filenames[j])
            offsets.append(float(round((timestamps[j] - time_us) / 1000, 1)))
        if len(files) != len(CAMS):
            continue  # the first complete rig is available only after all six initial exposures
        ok = max(abs(offset) for offset in offsets) <= max_ms and files != previous
        if not ok or (rows and not rows[-1]["ok"]):
            seq += 1
        rows.append({"tick": tick, "t_us": int(time_us), "files": files, "off_ms": offsets,
                     "ok": ok, "seq": seq, "token": ticks[str(tick)]})
        previous = files
    return rows


def main():
    from nuscenes.nuscenes import NuScenes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=Path, default=Path("data/sim/keys_tpv10"))
    parser.add_argument("--dataroot", default="data/nuscenes_full")
    parser.add_argument("--out", type=Path, default=Path("data/temporal_manifest.json"))
    parser.add_argument("--max_ms", type=float, default=50.0)
    args = parser.parse_args()
    nusc = NuScenes("v1.0-trainval", args.dataroot, verbose=False)
    scenes = {scene["name"]: scene for scene in nusc.scene}
    manifest, stats = {}, []
    for path in sorted(args.keys.glob("*/ticks.json")):
        name = path.parent.name
        rows = scene_rows(nusc, scenes[name], json.loads(path.read_text())["ticks"], args.max_ms)
        manifest[name] = rows
        stats.append((name, len(rows), sum(row["ok"] for row in rows)))
    args.out.write_text(json.dumps(manifest))
    n, g = sum(row[1] for row in stats), sum(row[2] for row in stats)
    print(f"MANIFEST {len(stats)} drives, {n} ticks, {g} usable ({100 * g / max(1, n):.1f}%), {g / 10 / 60:.1f} usable minutes")
    for name, count, good in stats[:10]:
        print(name, count, good)


if __name__ == "__main__":
    main()
