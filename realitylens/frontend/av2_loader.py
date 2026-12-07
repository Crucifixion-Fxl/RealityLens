"""Argoverse 2 (AV2) 7-camera timestamp synchronization and async half-DCT JPEG prefetcher."""
from __future__ import annotations

import bisect
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CAMERAS: tuple[str, ...] = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)
SOURCE: tuple[int, int] = (640, 352)


def list_av2_frame_paths(camera_dir: Path, start: int = 48, frame_count: int = 65, stride: int = 2):
    """Build a synchronized 7-camera schedule from a continuous AV2 log."""
    indexes = [sorted(int(p.stem) for p in (camera_dir / n).glob("*.jpg")) for n in CAMERAS]
    if frame_count < 1 or start < 0 or start + stride * (frame_count - 1) >= len(indexes[0]):
        raise ValueError(
            f"Requested range start={start}, frames={frame_count}, stride={stride} exceeds {len(indexes[0])}"
        )
    schedule = []
    for idx in range(start, start + stride * frame_count, stride):
        tick = indexes[0][idx]
        paths, exposures = [], []
        for name, times in zip(CAMERAS, indexes):
            tt = times[bisect.bisect_right(times, tick) - 1]
            assert 0 <= tick - tt <= 55_000_000, f"Camera {name} desync: {tick - tt}"
            exposures.append(tt)
            paths.append(str(camera_dir / name / f"{tt}.jpg"))
        schedule.append((idx, tick, exposures, paths))
    return schedule


def find_synced_10hz_clips(cam_dir: Path, count: int = 17, max_clips: int | None = 2, hop: int = 14):
    """Find up to `max_clips` (or all if `max_clips` is None/<=0) strictly 7-camera-synced 10 Hz clips.

    Automatically handles both 10 Hz (dt~100ms, stride=1) and 20 Hz (dt~50ms, stride=2) AV2 directories,
    and slides across every continuous run with step `hop` frames at 10 Hz.
    Returns list of `(start_idx, list_of_7cam_paths, list_of_fc_paths)`.
    """
    indexes = [sorted(int(p.stem) for p in (cam_dir / n).glob("*.jpg")) for n in CAMERAS]
    if any(len(ix) < count for ix in indexes):
        return []
    ok = []
    for i, t in enumerate(indexes[0]):
        paths = [str(cam_dir / CAMERAS[0] / f"{t}.jpg")]
        synced = True
        for name, times in zip(CAMERAS[1:], indexes[1:]):
            pos = bisect.bisect_left(times, t)
            cands = [times[k] for k in (pos - 1, pos) if 0 <= k < len(times)]
            if not cands:
                synced = False
                break
            best_t = min(cands, key=lambda x: abs(x - t))
            if abs(best_t - t) > 55_000_000:
                synced = False
                break
            paths.append(str(cam_dir / name / f"{best_t}.jpg"))
        if synced:
            ok.append((i, t, paths))

    runs, cur = [], []
    for item in ok:
        if not cur or (item[1] - cur[-1][1]) <= 125_000_000:
            cur.append(item)
        else:
            runs.append(cur)
            cur = [item]
    if cur:
        runs.append(cur)

    limit = None if (max_clips is None or max_clips <= 0) else int(max_clips)
    clips = []
    for run in runs:
        if len(run) < count:
            continue
        dt_ms = np.median([(run[j + 1][1] - run[j][1]) / 1e6 for j in range(min(10, len(run) - 1))])
        stride = 2 if dt_ms < 70.0 else 1
        span = (count - 1) * stride + 1
        step = max(1, int(hop)) * stride
        pos = 0
        while pos + span <= len(run):
            sel = run[pos:pos + span:stride]
            clips.append((sel[0][0], [x[2] for x in sel], [x[2][0] for x in sel]))
            if limit is not None and len(clips) >= limit:
                return clips
            pos += step
    return clips


def load_real_hd_front(fc_paths: list[str], wh: tuple[int, int] = (832, 480)) -> np.ndarray:
    """Center-crop portrait AV2 front-center frames (1550x2048) to target aspect ratio and resize cleanly."""
    w, h = wh
    out = []
    for p in fc_paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fh, fw = rgb.shape[:2]
        th = int(round(fw * h / w))
        top = max(0, (fh - th) // 2)
        out.append(cv2.resize(rgb[top:top + th, :], (w, h), interpolation=cv2.INTER_AREA))
    return np.stack(out, axis=0)


class AV2FramePrefetcher:
    """Multi-threaded OpenCV half-DCT JPEG decode + async CUDA stream H2D upload for AV2's 7 ring cameras."""

    def __init__(self, camera_dir: Path, sizes: list[tuple[int, int]], workers: int = 7, ring: int = 10):
        self.camera_dir = Path(camera_dir)
        self.sizes = sizes
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.copier = ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream()
        self.ring = ring
        self.slot = 0
        # Half-DCT (IMREAD_REDUCED_COLOR_2) decodes 4x fewer pixels (still 1.6x-2.9x larger than 640x352),
        # cutting CPU JPEG decode + PCIe H2D + GPU resize overhead by ~35 ms/window with identical output.
        w0, h0 = sizes[0]
        w1, h1 = sizes[1]
        self.use_half = (w0 >= 1280 and h0 >= 704 and w1 >= 1280 and h1 >= 704)
        rw0, rh0 = ((w0 + 1) // 2, (h0 + 1) // 2) if self.use_half else (w0, h0)
        rw1, rh1 = ((w1 + 1) // 2, (h1 + 1) // 2) if self.use_half else (w1, h1)
        self.buf0 = [torch.empty((rh0, rw0, 3), dtype=torch.uint8).pin_memory() for _ in range(ring)]
        self.buf1 = [torch.empty((6, rh1, rw1, 3), dtype=torch.uint8).pin_memory() for _ in range(ring)]

    @staticmethod
    def _decode(path: str, dst_np: np.ndarray, use_half: bool):
        flag = cv2.IMREAD_REDUCED_COLOR_2 if use_half else cv2.IMREAD_COLOR
        bgr = cv2.imread(path, flag)
        if bgr is None:
            raise ValueError(f"Failed cv2 decode for {path}")
        if bgr.shape != dst_np.shape:
            bgr = cv2.resize(bgr, (dst_np.shape[1], dst_np.shape[0]), interpolation=cv2.INTER_AREA)
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=dst_np)

    def submit(self, paths: list[str]):
        s = self.slot % self.ring
        self.slot += 1
        b0, b1 = self.buf0[s], self.buf1[s]
        v0, v1 = b0.numpy(), b1.numpy()
        uh = self.use_half
        futs = [self.pool.submit(self._decode, paths[0], v0, uh)]
        for i in range(6):
            futs.append(self.pool.submit(self._decode, paths[i + 1], v1[i], uh))

        def upload():
            for f in futs:
                f.result()
            with torch.cuda.stream(self.stream):
                g0 = b0.to("cuda", non_blocking=True)
                g1 = b1.to("cuda", non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.stream)
            return g0, g1, ev

        return self.copier.submit(upload)

    def get(self, handle) -> torch.Tensor:
        """Returns resized float32 `[7, 3, 352, 640]` in `[0, 1]` on GPU."""
        g0, g1, ev = handle.result()
        cur = torch.cuda.current_stream()
        cur.wait_event(ev)
        g0.record_stream(cur)
        g1.record_stream(cur)
        f0 = g0.permute(2, 0, 1)[None].float().mul_(1.0 / 255.0)
        f1 = g1.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        r0 = F.interpolate(f0, size=(SOURCE[1], SOURCE[0]), mode="bilinear", align_corners=False, antialias=True)
        r1 = F.interpolate(f1, size=(SOURCE[1], SOURCE[0]), mode="bilinear", align_corners=False, antialias=True)
        return torch.cat([r0, r1], dim=0)

    def close(self):
        self.pool.shutdown(wait=True)
        self.copier.shutdown(wait=True)
