"""Stage a small Argoverse 2 Sensor train subset for time-shifted front-camera supervision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local
import time
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow.feather as feather
import requests


S3 = "https://argoverse.s3.amazonaws.com/"
CAMERAS = tuple("ring_" + suffix for suffix in (
    "front_center", "front_left", "front_right", "side_left", "side_right", "rear_left", "rear_right",
))
# Moving scenes selected by speed and heading variation from the first 24 official train prefixes.
TRAIN_LOGS = (
    "08734a1b-0289-3aa3-a6ba-8c7121521e26",
    "0749e9e0-ca52-3546-b324-d704138b11b5",
    "05fb81ab-5e46-3f63-a59f-82fc66d5a477",
    "06e5ac08-f4cb-34ae-9406-3496f7cadc62",
    "08bcc06e-3adf-3651-aa4d-d791004418ca",
)
METADATA = (
    "city_SE3_egovehicle.feather", "annotations.feather",
    "calibration/intrinsics.feather", "calibration/egovehicle_SE3_sensor.feather",
)
session = local()


def get(url, **kwargs):
    if getattr(session, "pid", None) != os.getpid():
        session.http = requests.Session()
        session.pid = os.getpid()
    for attempt in range(6):
        try:
            response = session.http.get(url, timeout=(10, 45), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def atomic_write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(contents)
            tmp.flush()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def dump_json(path, value):
    atomic_write(path, (json.dumps(value, indent=2) + "\n").encode())


def catalog(prefix, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    params = {"list-type": 2, "prefix": prefix}
    rows = {}
    while True:
        doc = ET.fromstring(get(S3, params=params).content)
        for obj in doc.findall("{*}Contents"):
            key = obj.findtext("{*}Key")[len(prefix):]
            rows[key] = [int(obj.findtext("{*}Size")), obj.findtext("{*}ETag").strip('"')]
        token = doc.findtext("{*}NextContinuationToken")
        if token is None:
            break
        params["continuation-token"] = token
    dump_json(cache, rows)
    return rows


def read_poses(path):
    table = feather.read_table(path, columns=["timestamp_ns", "tx_m", "ty_m"])
    ts = table["timestamp_ns"].to_numpy()
    idx = ts.argsort()
    xy = np.column_stack([table[c].to_numpy() for c in ("tx_m", "ty_m")])
    return ts[idx], xy[idx]


def select_pairs(stamps, pose_ts, xy, count):
    """Choose non-overlapping 17-frame ~10 Hz target windows with distinct, later seven-camera sources."""
    front = stamps[CAMERAS[0]]
    relative = front - pose_ts[0]
    pose_relative = pose_ts - pose_ts[0]
    positions = np.column_stack([np.interp(relative, pose_relative, xy[:, i]) for i in range(2)])
    candidates = []
    # AV2 ring frames arrive at 20 Hz. Search clock-contiguous 10 Hz windows and 1.7–3 s source shifts.
    for start in range(0, len(front) - 66, 2):
        targets = start + 2 * np.arange(17)
        target_ns = front[targets]
        if not np.all((np.diff(target_ns) > 85_000_000) & (np.diff(target_ns) < 115_000_000)):
            continue
        best = None
        for shift in range(34, 61):
            sources = targets + shift
            if sources[-1] >= len(front):
                break
            source_ns = front[sources]
            delta = source_ns - target_ns
            if (min(delta) < 1_600_000_000 or max(delta) > 3_010_000_000 or
                    max(abs(delta - delta[0])) > 12_000_000 or target_ns[0] < pose_ts[0] or
                    source_ns[-1] > pose_ts[-1]):
                continue
            distance = np.linalg.norm(positions[sources] - positions[targets], axis=1)
            if distance.min() < 3 or distance.max() > 14:
                continue
            score = abs(distance.mean() - 6.) + .2 * distance.std()
            if best is not None and score >= best[0]:
                continue
            # Latest exposure available at each source tick, identical to replay's causal rig policy.
            exposures = []
            for cam in CAMERAS:
                ts = stamps[cam]
                idx = np.searchsorted(ts, source_ns, side="right") - 1
                if np.any(idx < 0) or np.max(source_ns - ts[idx]) > 55_000_000:
                    break
                exposures.append(ts[idx])
            else:
                if min(x[0] for x in exposures) <= target_ns[-1]:
                    continue
                pair = dict(target_ns=target_ns.tolist(), source_ns=source_ns.tolist(),
                            source_exposures_ns=np.stack(exposures, axis=1).tolist(),
                            baseline_m=distance.tolist(), start_index=start)
                best = (score, pair)
        if best:
            candidates.append(best)
    chosen = []
    # Prefer at least one target window from each part of the sequence. Adjacent targets never share frames.
    centers = np.linspace(0, len(front) - 66, num=count) if count > 1 else [(len(front) - 66) / 2]
    for center in centers:
        viable = [(score, pair) for score, pair in candidates
                  if all(abs(pair['start_index'] - other['start_index']) > 32 for other in chosen)]
        if not viable:
            break
        _, pair = min(viable, key=lambda c: abs(center - c[1]['start_index']) + c[0])
        chosen.append(pair)
    return sorted(chosen, key=lambda c: c['start_index'])


def camera_timestamps(keys):
    key_paths = [Path(k) for k in keys if k.endswith(".jpg")]
    return {c: np.array(sorted(int(p.stem) for p in key_paths if p.parent.name == c), dtype=np.int64)
            for c in CAMERAS}


def fetch_log(root, log, count, workers, *, split="train", min_clips=1, pair_selector=select_pairs):
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported AV2 Sensor split: {split}")
    prefix = f"datasets/av2/sensor/{split}/{log}/"
    target = root / split / log
    records = catalog(prefix, root / "selection" / (log + ".objects.json"))
    def fetch(key):
        size, md5 = records[key]
        path = target / key
        if path.is_file() and path.stat().st_size == size and hashlib.md5(path.read_bytes()).hexdigest() == md5:
            return
        data = get(S3 + prefix + key).content
        if len(data) != size or hashlib.md5(data).hexdigest() != md5:
            raise IOError(f"S3 length/ETag mismatch for {key}")
        atomic_write(path, data)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, METADATA))
        pose_ts, xy = read_poses(target / METADATA[0])
        pairs = pair_selector(camera_timestamps(records), pose_ts, xy, count)
        if len(pairs) < min_clips:
            return []
        images = set()
        for pair in pairs:
            images.update(f"sensors/cameras/{CAMERAS[0]}/{ts}.jpg" for ts in pair["target_ns"])
            for row in pair["source_exposures_ns"]:
                images.update(f"sensors/cameras/{cam}/{ts}.jpg" for cam, ts in zip(CAMERAS, row))
        keys = sorted(images) + list(METADATA)
        mb = sum(records[key][0] for key in keys) / 1e6
        print(f"FETCH {log} {len(pairs)} clips {len(images)} photos {mb:.1f} MB", flush=True)
        list(pool.map(fetch, sorted(images)))
    dump_json(target / "provenance.json", dict(split=split, prefix=S3 + prefix, cameras=CAMERAS,
                                               checksum="S3 single-part ETag (MD5)",
                                               files={key: records[key] for key in keys}))
    dump_json(target / "pairs.json", pairs)
    print(f"READY {target} with {len(pairs)} clips", flush=True)
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("tmp/mini-reality-view-av2"))
    p.add_argument("--logs", nargs="+", default=TRAIN_LOGS)
    p.add_argument("--clips", type=int, default=4)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--local-log", type=Path, help="Plan pairs using the JPEGs in an already complete log.")
    p.add_argument("--pairs-out", type=Path)
    a = p.parse_args()
    if a.clips < 1 or a.workers < 1:
        p.error("--clips and --workers must be positive")
    if a.local_log:
        if not a.pairs_out:
            p.error("--local-log requires --pairs-out")
        ts, xy = read_poses(a.local_log / METADATA[0])
        keys = [str(path) for path in (a.local_log / "sensors/cameras").glob("*/*.jpg")]
        pairs = select_pairs(camera_timestamps(keys), ts, xy, a.clips)
        if not pairs:
            raise ValueError(f"No eligible clips for {a.local_log}")
        dump_json(a.pairs_out, pairs)
    else:
        for log in a.logs:
            if not fetch_log(a.root, log, a.clips, a.workers):
                raise ValueError(f"No eligible clips for {log}")
        atomic_write(a.root / "train-logs.txt", ("\n".join(a.logs) + "\n").encode())


if __name__ == "__main__":
    main()
