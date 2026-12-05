"""Make synchronized audit panels and game-key hull overlays at 10 fps."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
import torch

from mrv.carmap import CROP, H, W
from path3_judge import predict_masks

LABELS = ("6 Real Cameras", "Stage-1 3D Chase Control", "MetaDrive Ground Truth Key", "Model A")
FONT = ImageFont.load_default(size=15)
SMALL = ImageFont.load_default(size=11)


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def montage(data, filenames):
    page = Image.new("RGB", (W, H), (16, 21, 27))
    draw = ImageDraw.Draw(page)
    labels = ("Front left", "Front", "Front right", "Rear left", "Rear", "Rear right")
    for i, (file, label) in enumerate(zip(filenames, labels, strict=True)):
        cell = open_rgb(data / file).resize((168, 94), Image.Resampling.LANCZOS)
        x, y = 2 + i % 3 * 170, 42 + i // 3 * 116
        page.paste(cell, (x, y))
        draw.text((x + 3, y + 96), label, font=SMALL, fill=(221, 228, 237))
    return page


def sheet(cells, scene, tick, model_available, labels=LABELS, model_label=" · A@20k, seed 0"):
    page = Image.new("RGB", (2 * W, 2 * H + 2), (16, 21, 27))
    draw = ImageDraw.Draw(page)
    for i, (cell, label) in enumerate(zip(cells, labels, strict=True)):
        x, y = i % 2 * W, i // 2 * (H + 2)
        page.paste(cell, (x, y))
        draw.rectangle((x, y, x + W - 1, y + 23), fill=(16, 21, 27))
        if i == 0:
            draw.text((W - 9, y + 5), f"{scene} · {tick / 10:.1f}s", anchor="ra", font=SMALL, fill="white")
        if i == 3:
            label += model_label if model_available else " · input unavailable"
        draw.text((x + 8, y + 4), label, font=FONT, fill="white")
    return page


def overlay(key, prediction, gt):
    im = np.asarray(key).copy()
    for masks, color in ((gt, (255, 214, 65)), (prediction, (40, 233, 255))):
        for mask in masks:
            im[mask & ~binary_erosion(mask)] = color
    result = Image.fromarray(im)
    draw = ImageDraw.Draw(result)
    draw.rectangle((0, 0, W - 1, 23), fill=(16, 21, 27))
    draw.text((8, 4), "Game-key car mask", fill=(255, 214, 65), font=FONT)
    draw.text((173, 4), "Stage-1 car hull", fill=(40, 233, 255), font=FONT)
    return result


@torch.inference_mode()
def panels(root, scene, data):
    from diffusers import AutoencoderKL

    rows = json.loads((root / "stage1_manifest.json").read_text())[scene]
    boxes = json.loads((root / f"{scene}-boxes.json").read_text())
    threshold = json.loads((root / f"{scene}-judge.json").read_text())["threshold"]
    run = torch.load(root / "a-latents" / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
    assert run["snapshot_step"] == 20000 and run["method"] == "independent"
    indexes = {int(tick): i for i, tick in enumerate(run["ticks"]) if not run["hard"][i]}
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", local_files_only=True).cuda().eval()

    ticks = [r["tick"] for r in rows]
    assert ticks == list(range(ticks[0], ticks[-1] + 1)) and len(ticks) >= 100
    eligible = set(ticks) & indexes.keys()
    stills = {min(eligible, key=lambda t: (abs(t - np.quantile(ticks, q)), t)) for q in (.20, .50, .80)}
    assert len(stills) == 3
    out = root / "panels"
    overlays = root / "overlays"
    out.mkdir(exist_ok=True)
    overlays.mkdir(exist_ok=True)
    video = out / f"{scene}.mp4"
    temporary = out / f".{scene}.{os.getpid()}.mp4"
    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", "1024x578", "-r", "10", "-i", "-", "-threads", "2", "-c:v", "libx264",
              "-pix_fmt", "yuv420p", "-crf", "19", str(temporary)]
    with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as process:
        try:
            for row in rows:
                tick = row["tick"]
                stem = f"t{tick:04d}"
                key = open_rgb(root / "keys" / scene / f"{stem}.jpg")
                control = open_rgb(root / "controls" / scene / f"{stem}.png")
                model = Image.new("RGB", (W, H), (16, 21, 27))
                if tick in indexes:
                    latent = run["lat"][indexes[tick]][None].cuda().float() / .18215
                    x = vae.decode(latent).sample[0].clamp(-1, 1)
                    rgb = ((x + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
                    model.paste(Image.fromarray(rgb), (0, CROP))
                frame = sheet((montage(data, row["files"]), control, key, model), scene, tick, tick in indexes)
                process.stdin.write(frame.tobytes())
                if tick in stills:
                    frame.save(out / f"{scene}_{stem}.png")
                    with np.load(root / "key_masks" / scene / f"{stem}.npz") as cached:
                        gt = np.unpackbits(cached["cars"], axis=-1, count=W).astype(bool)
                    pr = predict_masks(boxes[f"{scene}/{stem}"], threshold)
                    overlay(key, pr, gt).save(overlays / f"{scene}_{stem}.png")
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"ffmpeg failed for {scene}")
    temporary.replace(video)
    print(f"PANELS {scene}: {len(ticks)} frames, {len(stills)} stills", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/nuscenes_full"))
    a = parser.parse_args()
    panels(a.root, a.scene, a.data)
