"""Build side-by-side comparison videos and quantitative visual/speed reports (Old vs Real-Time Optimized)."""
from __future__ import annotations

import argparse
import bisect
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_video_frames(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"Could not read frames from {mp4_path}")
    return np.stack(frames, axis=0)


def load_front_camera_frames(log_dir: Path, start: int, count: int, stride: int, out_wh: tuple[int, int]) -> np.ndarray:
    cam_dir = log_dir / "sensors/cameras/ring_front_center"
    if not cam_dir.exists():
        cam_dir = log_dir / "cameras/ring_front_center"
    files = sorted(cam_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    W, H = out_wh
    frames = []
    for idx in range(start, start + stride * count, stride):
        bgr = cv2.imread(str(files[idx]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Center-crop portrait front camera to match target aspect ratio W:H
        fh, fw = rgb.shape[:2]
        target_h = int(round(fw * H / W))
        top = max(0, (fh - target_h) // 2)
        crop = rgb[top:top + target_h, :]
        frames.append(cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA))
    return np.stack(frames, axis=0)


def temporal_metrics(frames: np.ndarray) -> dict:
    diffs = np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
    # Laplacian sharpness median
    sharps = [float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for f in frames]
    # Check 4-frame chunk boundary vs intra-chunk temporal smoothness
    chunk_b = [diffs[i] for i in range(len(diffs)) if (i + 1) % 4 == 1 and i > 0]
    intra = [diffs[i] for i in range(len(diffs)) if not ((i + 1) % 4 == 1 and i > 0)]
    return dict(
        mean_frame_diff=round(float(diffs.mean()), 3),
        chunk_seam_ratio=round(float(np.mean(chunk_b) / max(np.mean(intra), 1e-6)), 3) if chunk_b else 1.0,
        median_laplacian_sharpness=round(float(np.median(sharps)), 2),
    )


def write_mp4(frames: np.ndarray, out_mp4: Path, fps: int = 10):
    H, W = frames.shape[1:3]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(memoryview(np.ascontiguousarray(f)))
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_mp4}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--old-mp4", type=Path, required=True)
    parser.add_argument("--new-npy", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=48)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--old-label", type=str, default="Before: CausVid 3-step offline (~2.1 FPS)")
    parser.add_argument("--new-label", type=str, default="After: Causal Forcing++ 2-step + AV2 Causal LoRA (Real-Time)")
    args = parser.parse_args()

    old_f = load_video_frames(args.old_mp4)
    new_f = np.load(args.new_npy)
    n = min(len(old_f), len(new_f))
    old_f, new_f = old_f[:n], new_f[:n]

    # Normalize panel size to 640x368 for crisp 3-column comparison (1920x400)
    PW, PH = 640, 368
    front_f = load_front_camera_frames(args.log, args.start, n, args.stride, (PW, PH))
    old_r = np.stack([cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA) for f in old_f], axis=0)
    new_r = np.stack([cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA) for f in new_f], axis=0)

    header = 32
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        try:
            font = ImageFont.load_default(size=15)
        except TypeError:
            font = ImageFont.load_default()
    labels = ("AV2 Front Camera (Real)", args.old_label, args.new_label)
    panel_frames = np.zeros((n, PH + header, PW * 3, 3), np.uint8)
    for i in range(n):
        canvas = Image.new("RGB", (PW * 3, PH + header), "#14171c")
        draw = ImageDraw.Draw(canvas)
        for c, (txt, arr) in enumerate(zip(labels, (front_f[i], old_r[i], new_r[i]))):
            draw.text((c * PW + 10, 7), f"{txt}  |  t={i/10:.1f}s", fill="white", font=font)
            canvas.paste(Image.fromarray(arr), (c * PW, header))
        panel_frames[i] = np.asarray(canvas)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_mp4(new_f, args.out_dir / "optimized_realtime.mp4", fps=10)
    write_mp4(panel_frames, args.out_dir / "comparison_before_after.mp4", fps=10)
    # Save key still frames for immediate visual inspection
    for idx in (10, 32, 55):
        if idx < n:
            Image.fromarray(panel_frames[idx]).save(args.out_dir / f"compare_t{idx:02d}.jpg", quality=92)

    stats = dict(
        frames=n,
        old_metrics=temporal_metrics(old_r),
        new_metrics=temporal_metrics(new_r),
    )
    (args.out_dir / "comparison_metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
