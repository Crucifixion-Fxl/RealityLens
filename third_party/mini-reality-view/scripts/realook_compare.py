"""Side-by-side real-look videos and zoomed detail crops for the 832x480 sharpness test (PLAN-realook-sharpness rank 1).

Each arm folder holds composited chase videos (realook_composite.py video), one scene-XXXX.mp4 per drive:
  base512      512x288 control -> 512x288 VACE (the current look), shown enlarged x1.625 at display time only
  upscaled832  512x288 control letterboxed into the 832x480 camera -> 832x480 VACE
  native832    832x480 DrivingForward control -> 832x480 VACE
All three share one pixel geometry (mrv/chase_wh.py), so the crops show the same piece of street. The 512 baseline is
enlarged with Lanczos into the same letterbox (6 black rows top and bottom), its best case for a plain upscale.

  python scripts/realook_compare.py --arm base512=DIR --arm upscaled832=DIR --arm native832=DIR \
      --raw base512=EVAL_DIR --raw upscaled832=EVAL_DIR --raw native832=EVAL_DIR --out OUT [--blind]

EVAL_DIR may contain {scene}. Detail crops come from the uncompressed VACE frames (EVAL_DIR/rgb/SCENE_s0.pt), not the
H.264 videos; full-frame stills come from the composited videos (with our car). --blind also writes copies with the
column order shuffled per drive, labels hidden and the 6 letterbox rows blacked out in every column (so the 512
baseline's padding gives nothing away), plus a key.
"""
import argparse
import json
from types import SimpleNamespace
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrv.chase_wh import BASE_WH, letterbox  # noqa: E402

DISPLAY_WH = (832, 480)
LABELS = {"base512": "512x288 baseline (display x1.625)", "upscaled832": "512 control -> 832x480 VACE",
          "native832": "native 832x480 control + VACE"}
# Normalized boxes (x0, y0, x1, y1) on the 832x480 chase frame. Our car sits at the bottom centre.
REGIONS = {
    "road-ahead-crosswalk": (0.30, 0.50, 0.70, 0.68),
    "cars-ahead": (0.35, 0.36, 0.65, 0.54),
    "left-facade": (0.00, 0.14, 0.32, 0.52),  # below the 512 scorer crop (display row 58), which 512 .pt files omit
    "right-facade": (0.68, 0.14, 1.00, 0.52),
    "left-lane-edge": (0.02, 0.58, 0.34, 0.90),
    "right-lane-edge": (0.66, 0.58, 0.98, 0.90),
}
HEADER = 28


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def read_video(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    width, height = map(int, probe.stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def to_display(frame):
    """Letterbox a 512x288 frame into the 832x480 display camera; 832x480 frames pass through."""
    h, w = frame.shape[:2]
    if (w, h) == DISPLAY_WH:
        return frame
    scale, pad = letterbox((w, h), DISPLAY_WH)
    inner = Image.fromarray(frame).resize((DISPLAY_WH[0], round(h * scale)), Image.LANCZOS)
    out = np.zeros((DISPLAY_WH[1], DISPLAY_WH[0], 3), np.uint8)
    out[pad:pad + inner.height] = np.asarray(inner)
    return out


def load_raw(folder, scene):
    """Uncompressed VACE frames of one arm -> display frames [N, 480, 832, 3], valid display rows, selected mask."""
    import torch

    saved = torch.load(folder / "rgb" / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
    rgb = saved["rgb"].permute(0, 2, 3, 1).numpy()
    width = rgb.shape[2]
    crop = int(saved.get("crop_top", 32 if width == BASE_WH[0] else 0))  # legacy 512 renders drop the top 32 rows
    height = rgb.shape[1] + crop
    full = np.zeros((len(rgb), height, width, 3), np.uint8)
    full[:, crop:] = rgb
    scale, pad = letterbox((width, height), DISPLAY_WH)
    valid = (pad + round(crop * scale), pad + round(height * scale))
    selected = (saved["ok"] & ~saved["hard"]).numpy()
    return SimpleNamespace(frames=full, valid=valid, selected=selected)


def mask_letterbox(frame):
    """Black out the 6 rows top and bottom that only the letterboxed 512 baseline lacks (blind copies)."""
    _, pad = letterbox(BASE_WH, DISPLAY_WH)
    frame = frame.copy()
    frame[:pad] = 0
    frame[DISPLAY_WH[1] - pad:] = 0
    return frame


def labelled_row(frames, labels):
    w, h = DISPLAY_WH
    row = Image.new("RGB", (w * len(frames), h + HEADER), "#111")
    draw = ImageDraw.Draw(row)
    for i, (frame, label) in enumerate(zip(frames, labels)):
        row.paste(Image.fromarray(frame), (i * w, HEADER))
        draw.text((i * w + 8, 5), label, fill=(255, 220, 120), font=font(16))
    return row


def write_video(rows, path):
    staged = path.with_name(f".{path.stem}.partial.mp4")
    first = rows[0]
    with subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{first.width}x{first.height}", "-r", "10", "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "18", str(staged)], stdin=subprocess.PIPE) as writer:
        for row in rows:
            writer.stdin.write(row.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError(f"ffmpeg failed on {path}")
    staged.replace(path)


def crops(frames, labels, regions, zoom):
    """One PNG row per region: the same box from every arm, enlarged with nearest-neighbour (true pixels)."""
    w, h = DISPLAY_WH
    sheets = {}
    for name, (x0, y0, x1, y1) in regions.items():
        box = (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))
        cells = [Image.fromarray(frame).crop(box) for frame in frames]
        cw, ch = cells[0].width * zoom, cells[0].height * zoom
        sheet = Image.new("RGB", (cw * len(cells), ch + HEADER), "#111")
        draw = ImageDraw.Draw(sheet)
        for i, (cell, label) in enumerate(zip(cells, labels)):
            sheet.paste(cell.resize((cw, ch), Image.NEAREST), (i * cw, HEADER))
            draw.text((i * cw + 8, 5), f"{name} | {label}", fill=(255, 220, 120), font=font(14))
        sheets[name] = sheet
    return sheets


def compare(arms, raws, scenes, out, regions, zoom, blind, seed):
    out.mkdir(parents=True, exist_ok=True)
    if set(raws) != set(arms):
        raise ValueError("Give --raw for every --arm")
    key = {}
    for scene in scenes:
        videos = {arm: read_video(folder / f"{scene}.mp4") for arm, folder in arms.items()}
        raw = {arm: load_raw(Path(str(folder).format(scene=scene)), scene) for arm, folder in raws.items()}
        lengths = {arm: len(v) for arm, v in videos.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{scene}: arms differ in length {lengths}")
        for arm, v in videos.items():
            expected = BASE_WH if arm == "base512" else DISPLAY_WH
            if (v.shape[2], v.shape[1]) != expected:
                raise ValueError(f"{scene}: {arm} is {v.shape[2]}x{v.shape[1]}, expected {expected[0]}x{expected[1]}")
        names = list(arms)
        selected = raw[names[0]].selected
        if any(not np.array_equal(r.selected, selected) for r in raw.values()):
            raise ValueError(f"{scene}: arms disagree on accepted ticks")
        first = int(np.flatnonzero(selected)[0])  # the panel video starts at the first accepted tick
        n = lengths[names[0]]
        if n != int(np.flatnonzero(selected)[-1]) - first + 1:
            raise ValueError(f"{scene}: video length {n} does not match the accepted tick range")
        display = {arm: [to_display(f) for f in v] for arm, v in videos.items()}
        labels = [LABELS.get(arm, arm) for arm in names]
        write_video([labelled_row([display[a][i] for a in names], labels) for i in range(n)], out / f"{scene}.mp4")
        order = names[:]
        if blind:
            random.Random(f"{seed}-{scene}").shuffle(order)
            key[scene] = {chr(65 + i): arm for i, arm in enumerate(order)}
            letters = [chr(65 + j) for j in range(len(order))]
            write_video([labelled_row([mask_letterbox(display[a][i]) for a in order], letters) for i in range(n)],
                        out / f"{scene}_blind.mp4")
        accepted = np.flatnonzero(selected)
        for fraction in (.25, .5, .75):
            tick_index = int(accepted[min(len(accepted) - 1, int(len(accepted) * fraction))])
            i = tick_index - first
            labelled_row([display[a][i] for a in names], labels).save(out / f"{scene}_f{i:03d}.png")
            detail = {arm: to_display(raw[arm].frames[tick_index]) for arm in names}
            for name, box in regions.items():
                top, bottom = box[1] * DISPLAY_WH[1], box[3] * DISPLAY_WH[1]
                for arm in names:
                    if top < raw[arm].valid[0] or bottom > raw[arm].valid[1]:
                        raise ValueError(f"{name} reaches rows {arm} does not have ({raw[arm].valid})")
            for name, sheet in crops([detail[a] for a in names], labels, regions, zoom).items():
                sheet.save(out / f"{scene}_f{i:03d}_{name}.png")
            if blind:
                for name, sheet in crops([detail[a] for a in order], letters, regions, zoom).items():
                    sheet.save(out / f"{scene}_f{i:03d}_{name}_blind.png")
        print(f"COMPARE {scene} frames={n} arms={names}", flush=True)
    if blind:
        (out / "blind_key.json").write_text(json.dumps(key, indent=2) + "\n")


def self_test():
    frame = np.zeros((288, 512, 3), np.uint8)
    frame[100:110, 200:210] = 255
    shown = to_display(frame)
    assert shown.shape == (480, 832, 3) and not shown[:6].any() and not shown[-6:].any()
    ys, xs = np.nonzero(shown[..., 0] > 127)
    assert abs(xs.mean() + .5 - 205 * 1.625) < 1 and abs(ys.mean() + .5 - (105 * 1.625 + 6)) < 1
    sheets = crops([shown, shown], ["a", "b"], REGIONS, 2)
    assert set(sheets) == set(REGIONS)
    masked = mask_letterbox(np.full((480, 832, 3), 9, np.uint8))
    assert not masked[:6].any() and not masked[-6:].any() and masked[6:-6].all()
    # Every crop box stays inside the rows a legacy 512 .pt keeps (display rows 58-474).
    assert all(box[1] * 480 >= 58 and box[3] * 480 <= 474 for box in REGIONS.values())
    print("realook_compare self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", default=[], metavar="NAME=DIR", help="Composited videos of one arm")
    p.add_argument("--raw", action="append", default=[], metavar="NAME=EVAL_DIR",
                   help="Eval folder of one arm (may contain {scene}); crops use its uncompressed frames")
    p.add_argument("--scenes", nargs="+", default=["scene-0234", "scene-0043", "scene-0396", "scene-0285"])
    p.add_argument("--out", type=Path)
    p.add_argument("--region", action="append", default=[], metavar="NAME=x0,y0,x1,y1",
                   help="Extra or replacement detail box in 0-1 frame coordinates")
    p.add_argument("--zoom", type=int, default=2)
    p.add_argument("--blind", action="store_true", help="Also write shuffled, unlabeled copies and a key")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.out or not a.arm or not a.raw:
        p.error("--arm, --raw and --out are required")
    arms = {name: Path(folder) for name, folder in (item.split("=", 1) for item in a.arm)}
    raws = {name: folder for name, folder in (item.split("=", 1) for item in a.raw)}
    regions = dict(REGIONS)
    for item in a.region:
        name, box = item.split("=", 1)
        regions[name] = tuple(float(v) for v in box.split(","))
    compare(arms, raws, a.scenes, a.out, regions, a.zoom, a.blind, a.seed)


if __name__ == "__main__":
    main()
