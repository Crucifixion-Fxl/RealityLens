"""Build 3-panel Before/After comparison video, keyframe sheet, long-horizon triptych, and quality metrics."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from realitylens.evaluation import chunk_seam_ratio, lap_sharpness, psnr_vs_ref


def load_mp4(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--av2-log", type=Path, required=True)
    parser.add_argument("--before-mp4", type=Path, required=True)
    parser.add_argument("--after-npy", type=Path, required=True)
    parser.add_argument("--long-npy", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=48)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps-label", type=str, default="32.8 FPS, 22.2x faster")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    bef = load_mp4(args.before_mp4)
    aft = np.load(args.after_npy)
    n = min(len(bef), len(aft))
    bef, aft = bef[:n], aft[:n]

    fc_dir = args.av2_log / "sensors/cameras/ring_front_center"
    fc_files = sorted(fc_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    w, h = 832, 480
    fc_frames = []
    for idx in range(args.start, args.start + args.stride * n, args.stride):
        rgb = cv2.cvtColor(cv2.imread(str(fc_files[idx])), cv2.COLOR_BGR2RGB)
        fh, fw = rgb.shape[:2]
        th = int(round(fw * h / w))
        top = max(0, (fh - th) // 2)
        fc_frames.append(cv2.resize(rgb[top:top + th], (w, h), interpolation=cv2.INTER_AREA))
    fc_frames = np.stack(fc_frames, axis=0)

    print(f"Before (Offline 832x480): lap_sharp={lap_sharpness(bef, (832, 480)):.1f} | seam={chunk_seam_ratio(bef):.3f}")
    print(
        f"After (Real-Time):        lap_sharp={lap_sharpness(aft, (832, 480)):.1f} | "
        f"seam={chunk_seam_ratio(aft):.3f} | psnr_vs_offline={psnr_vs_ref(aft, bef):.2f} dB"
    )

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    pw, ph, bar = 640, 368, 32
    panels = []
    for i in range(n):
        im = Image.new("RGB", (pw * 3, ph + bar), "#14171c")
        dr = ImageDraw.Draw(im)
        labels = [
            f"AV2 Front Camera (Input)  t={i / 10:.1f}s",
            "Before: Offline 832x480 3-Step (1.48 FPS)",
            f"After: RealityLens v4 832x480 ({args.fps_label})",
        ]
        for c, (lbl, arr) in enumerate(zip(labels, (fc_frames[i], bef[i], aft[i]))):
            dr.text((c * pw + 10, 6), lbl, fill="white", font=font)
            im.paste(Image.fromarray(cv2.resize(arr, (pw, ph), interpolation=cv2.INTER_AREA)), (c * pw, bar))
        panels.append(np.asarray(im))
    panels = np.stack(panels, axis=0)

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{pw * 3}x{ph + bar}", "-framerate", "10",
            "-i", "pipe:0", "-c:v", "libx264", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(args.out / "compare_v4_before_after.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for f in panels:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()

    key_t = [t for t in (10, 32, 55) if t < n]
    for t in key_t:
        Image.fromarray(panels[t]).save(args.out / f"compare_v4_t{t:02d}.jpg", quality=95)
    if key_t:
        Image.fromarray(np.concatenate([panels[t] for t in key_t], axis=0)).save(args.out / "compare_v4_sheet.jpg", quality=94)

    if args.long_npy is not None and args.long_npy.exists():
        v_long = np.load(args.long_npy)
        trip = Image.new("RGB", (pw * 3, ph + bar), "#14171c")
        dr = ImageDraw.Draw(trip)
        for c, (idx, lbl) in enumerate([(5, "v4 Long Rollout t=0.5s"), (60, "v4 Long Rollout t=6.0s"), (115, "v4 Long Rollout t=11.5s")]):
            if idx < len(v_long):
                dr.text((c * pw + 10, 6), lbl, fill="white", font=font)
                trip.paste(Image.fromarray(cv2.resize(v_long[idx], (pw, ph), interpolation=cv2.INTER_AREA)), (c * pw, bar))
        trip.save(args.out / "v4_long121_triptych.jpg", quality=94)
    print(f"Saved showcase artifacts to {args.out}")


if __name__ == "__main__":
    main()
