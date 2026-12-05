"""Export synchronized 10 fps before/after AV2 chase replays."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compare(args):
    base = np.load(args.base, mmap_mode="r")
    tuned = np.load(args.tuned, mmap_mode="r")
    frames = json.loads(args.ticks.read_text())["frames"]
    replays = [("微调前", base)]
    if args.intermediate:
        label, array_path = args.intermediate
        replays.append((label, np.load(array_path, mmap_mode="r")))
    replays.append((f"AV2 微调 · 第 {args.step} 步", tuned))
    for _, array in replays:
        if array.shape != (len(frames), 480, 832, 3) or array.dtype != np.uint8:
            raise ValueError("Expected RGB replay with one 832x480 frame per timestamp")
    if not np.allclose(np.diff([r["ts_ns"] for r in frames]), 1e8, atol=1e6, rtol=0):
        raise ValueError("Expected contiguous 10 Hz sensor timestamps")

    labels = [label for label, _ in replays]
    width, height = 832 * len(labels), 520
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 21, index=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", "10", "-i", "pipe:0",
           "-c:v", "libx264", "-threads", "4", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i, frame in enumerate(frames):
                images = [Image.fromarray(array[i]) for _, array in replays]
                panel = Image.new("RGB", (width, height), (23, 27, 32))
                draw = ImageDraw.Draw(panel)
                for j, (label, image) in enumerate(zip(labels, images)):
                    draw.text((832*j+12, 4), label, font=font, fill="white")
                    panel.paste(image, (832*j, 40 + (480 - image.height)//2))
                draw.text((width-110, 4), f"帧 {frame['index']:03d}", font=font, fill=(205, 210, 215))
                encoder.stdin.write(panel.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg encoding failed")
        meta = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                        "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(tmp)])
        stream = json.loads(meta)["streams"][0]
        if int(stream["nb_read_frames"]) != len(frames) or stream["avg_frame_rate"] != "10/1":
            raise ValueError("Encoded frame count or rate differs from replay")
        tmp.replace(args.out)
    finally:
        if tmp.exists():
            tmp.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tuned", "ticks", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--intermediate", nargs=2, metavar=("LABEL", "NPY"), help="Additional matched replay")
    compare(parser.parse_args())
