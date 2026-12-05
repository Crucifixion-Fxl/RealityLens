"""Select and stage a reproducible expanded subset of the official AV2 Sensor train split."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import numpy as np
from stage_av2_train import (METADATA, S3, TRAIN_LOGS, atomic_write, camera_timestamps, catalog,
                             dump_json, fetch_log, get, read_poses, select_pairs)


PREFIX = "datasets/av2/sensor/train/"


def official_ids(root):
    cache = root / "scaled/train-prefixes.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    params = {"list-type": 2, "delimiter": "/", "prefix": PREFIX}
    ids = []
    while True:
        resp = ET.fromstring(get(S3, params=params).content)
        ids.extend(p.findtext("{*}Prefix").rstrip("/").split("/")[-1]
                   for p in resp.findall("{*}CommonPrefixes"))
        token = resp.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token
    if not set(TRAIN_LOGS) <= set(ids):
        raise ValueError("AV2 official train directory listing is incomplete")
    ids = sorted(set(ids))
    dump_json(cache, ids)
    return ids


def plan(root, log, count):
    """Reject unsuitable motion cheaply, then test real seven-camera exposure times for a complete plan."""
    prefix = PREFIX + log + "/"
    pose = root / "selection" / (log + ".feather")
    if not pose.exists():
        atomic_write(pose, get(S3 + prefix + METADATA[0]).content)
    stamps, xy = read_poses(pose)
    # At each nominal AV2 10Hz tick, the 1.7-3s time shift should yield a 3-14m displacement.
    # This approximate motion-only filter saves catalog requests; the actual camera clocks decide eligibility.
    ts = np.arange(stamps[0], stamps[-1], 100_000_000)
    traj = np.stack([np.interp(ts, stamps, xy[:, axis]) for axis in range(2)], axis=1)
    if len(traj) < 65:
        return False
    gap = np.linalg.norm(traj[17:len(ts)-13] - traj[:-30], axis=1)
    far = np.linalg.norm(traj[30:] - traj[:-30], axis=1)
    if np.count_nonzero((gap < 15) & (far > 2.5)) < count * 14:
        return False
    records = catalog(prefix, root / "selection" / (log + ".objects.json"))
    if md5(pose.read_bytes()).hexdigest() != records[METADATA[0]][1]:
        raise ValueError(f"Pose ETag mismatch for train/{log}")
    return len(select_pairs(camera_timestamps(records), stamps, xy, count)) == count


def list_file(path, values):
    atomic_write(path, ("\n".join(values) + "\n").encode())


def download_one(root, log, count, workers):
    pairs = fetch_log(root, log, count, workers, min_clips=count)
    if len(pairs) != count:
        raise ValueError(f"Frozen train selection no longer produces {count} pairs: {log}")
    return log



def inventory(root, ids, clips_per_log):
    rows = []
    for log in ids:
        directory = root / "train" / log
        provenance = json.loads((directory / "provenance.json").read_text())
        pairs = json.loads((directory / "pairs.json").read_text())
        if len(pairs) != clips_per_log or provenance["prefix"] != S3 + PREFIX + log + "/":
            raise ValueError(f"Invalid train provenance or clip count for {log}")
        def check(item):
            key, (size, digest) = item
            path = directory / key
            if path.stat().st_size != size or md5(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Final byte verification failed for {path}")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, provenance["files"].items()))
        records = json.loads((root / "selection" / (log + ".objects.json")).read_text())
        cities = [Path(k).stem.split("____")[-1] for k in records if "_ground_height_surface____" in k]
        distances = [d for pair in pairs for d in pair["baseline_m"]]
        rows.append(dict(log=log, city=",".join(sorted(set(cities))) or "unknown", clips=len(pairs),
                         photos=sum(k.endswith(".jpg") for k in provenance["files"]),
                         bytes=sum(v[0] for v in provenance["files"].values()),
                         min_distance_m=min(distances), max_distance_m=max(distances),
                         manifest_sha256=sha256((directory / "provenance.json").read_bytes()).hexdigest()))
    return dict(split="train", source=S3 + PREFIX, logs=len(rows), cities=dict(Counter(v["city"] for v in rows)),
                clips=sum(v["clips"] for v in rows), jpeg_count=sum(v["photos"] for v in rows),
                bytes=sum(v["bytes"] for v in rows), log_inventory=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--logs", type=int, default=64)
    p.add_argument("--clips", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--parallel-logs", type=int, default=6)
    p.add_argument("--workers", type=int, default=24, help="Download workers per active log")
    args = p.parse_args()
    if args.logs < len(TRAIN_LOGS) or min(args.clips, args.parallel_logs, args.workers) < 1:
        p.error("Requested log count must cover the pilot and worker/clip counts must be positive")
    root = args.root
    scaled = root / "scaled"
    official = official_ids(root)
    candidates = sorted(set(official) - set(TRAIN_LOGS))
    random.Random(args.seed).shuffle(candidates)
    ids = list(TRAIN_LOGS)
    config = dict(split="train", seed=args.seed, logs=args.logs, clips=args.clips,
                  official_source=S3 + PREFIX, official_log_count=len(official))
    settings = scaled / "selection-config.json"
    if settings.exists() and json.loads(settings.read_text()) != config:
        raise ValueError(f"Previously staged settings differ in {scaled}. Use a separate root for a new selection.")
    dump_json(settings, config)
    manifest = scaled / "train-logs.txt"
    partial = scaled / "train-planned.txt"
    existing = manifest if manifest.is_file() else partial
    if existing.is_file():
        ids = existing.read_text().splitlines()
        if (not len(TRAIN_LOGS) <= len(ids) <= args.logs or ids[:len(TRAIN_LOGS)] != list(TRAIN_LOGS)
                or len(ids) != len(set(ids)) or not set(ids) <= set(official)
                or (existing == manifest and len(ids) != args.logs)):
            raise ValueError(f"Invalid persisted training selection in {existing}")
        indices = [candidates.index(log) for log in ids[len(TRAIN_LOGS):]]
        if indices != sorted(indices):
            raise ValueError(f"Selection order changed in {existing}")
        if indices:
            candidates = candidates[indices[-1]+1:]
    list_file(partial, ids)
    if len(ids) == args.logs:
        list_file(manifest, ids)
    with ProcessPoolExecutor(args.parallel_logs) as downloads:
        jobs = [downloads.submit(download_one, root, log, args.clips, args.workers) for log in ids]
        if len(ids) < args.logs:
            # Keep a bounded planning backlog. Consume it in source order for independent, deterministic selection.
            it = iter(candidates)
            with ProcessPoolExecutor(8) as planners:
                queue = deque()
                while len(ids) < args.logs:
                    while len(queue) < 16:
                        log = next(it, None)
                        if log is None:
                            break
                        queue.append((log, planners.submit(plan, root, log, args.clips)))
                    if not queue:
                        raise ValueError(f"Only {len(ids)} eligible logs in official train split")
                    log, job = queue.popleft()
                    if not job.result():
                        continue
                    ids.append(log)
                    list_file(partial, ids)
                    print(f"PLAN {len(ids)}/{args.logs} {log}", flush=True)
                    jobs.append(downloads.submit(download_one, root, log, args.clips, args.workers))
                list_file(manifest, ids)
                for _, future in queue:
                    future.cancel()
        for job in jobs:
            job.result()
    dump_json(scaled / "train-inventory.json", inventory(root, ids, args.clips))
    list_file(scaled / "train-ready.txt", ids)
    print(f"COMPLETE {len(ids)} official train logs x {args.clips} clips", flush=True)


if __name__ == "__main__":
    main()
