"""Prepare identically keyed score inputs and make native-game checkpoint comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont
import torch

from mrv.guide import key_image
from train_vace_sim import load_window
from vace_matched_baseline import read_rollout


SCENES = ("scene-0468", "scene-0043")
TICKS = list(range(22, 39))
PILOT = Path("runs/vace_nov30")
PILOT_INPUTS = {
    "scene-0468": PILOT / "preview-game-500/scene-0468_s0.pt",
    "scene-0043": PILOT / "swap-game-500-staged-retry/game-swapped/scene-0468_s0.pt",
}


def make_panels(out, scene, pilot, sixview, step):
    grids, _ = load_window(Path("data/sim_vace_nov30"), scene, TICKS[0], (512, 288))
    labels = ("Six native cameras", "Game answer key", "Thumbnail pilot · update 500",
              f"Six-view VACE · update {step:,}")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    out.mkdir(parents=True, exist_ok=True)
    movie = out / "comparison.mp4"
    staged = out / ".comparison.partial.mp4"
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "1048x660", "-framerate", "10", "-i", "-", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged),
    ], stdin=subprocess.PIPE) as encoder:
        for index, tick in enumerate(TICKS):
            sheet = Image.new("RGB", (1048, 660), "#151c23")
            draw = ImageDraw.Draw(sheet)
            suffix = "" if sixview["ok"][index] and not sixview["hard"][index] else " · outside sync tolerance"
            draw.text((8, 8), f"{scene} · tick {tick} · seed 0" + suffix, fill="white", font=font)
            key = key_image("data/sim/keys_tpv10", scene, tick)
            if key is None:
                raise FileNotFoundError(f"No signed key for {scene} at tick {tick}")
            images = [Image.fromarray(grids[index]), key]
            images.extend(Image.fromarray(arm["rgb"][index].permute(1, 2, 0).numpy()) for arm in (pilot, sixview))
            for panel, (label, image) in enumerate(zip(labels, images, strict=True)):
                x = 8 + panel % 2 * 520
                y = 32 + panel // 2 * 312
                draw.text((x, y), label, fill="white", font=font)
                sheet.paste(image, (x, y + 22 + (288 - image.height) // 2))
            if tick in (25, 30, 35):
                sheet.save(out / f"t{tick:04d}.png")
            encoder.stdin.write(sheet.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode the comparison")
    staged.replace(movie)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate(args):
    sixview_sha = file_digest(args.checkpoint)
    pilot_sha = file_digest(PILOT / "fit/checkpoint-00500.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot").mkdir(exist_ok=True)
    for scene in SCENES:
        name = f"{scene}_s0.pt"
        rollout_path = args.renders / name
        sixview, _ = read_rollout(rollout_path)
        pilot_path = PILOT_INPUTS[scene]
        pilot, pilot_rgb_sha = read_rollout(pilot_path)
        pilot_scene = pilot.get("camera_scene")
        if pilot_scene is None and pilot["method"] == "vace-game":
            # The original matched render predates the explicit camera-source field.
            pilot_scene = pilot_path.stem.removesuffix("_s0")
        if (sixview["method"], sixview["camera_scene"], sixview["checkpoint_sha256"]) != (
            "vace-sixview", scene, sixview_sha
        ) or (pilot_scene, pilot["checkpoint_sha256"]) != (scene, pilot_sha):
            raise ValueError(f"{scene}: unexpected camera source or checkpoint")
        for arm in (pilot, sixview):
            if arm["ticks"].tolist() != TICKS or arm["rgb"].dtype != torch.uint8 or (
                tuple(arm["rgb"].shape) != (17, 3, 256, 512)
            ):
                raise ValueError(f"{scene}: unexpected preview tick range or RGB tensor")
        for key in ("revision", "sample_steps", "precision"):
            if sixview[key] != pilot[key]:
                raise ValueError(f"{scene}: pilot sampling comparison differs at {key}")

        # The swap used 0043 camera pixels and the same seed. Only its scoring metadata belonged to 0468.
        aligned_pilot = pilot | {
            "camera_scene": scene,
            "ok": sixview["ok"], "hard": sixview["hard"], "restart": sixview["restart"],
            "source_sha256": pilot_rgb_sha, "source_path": str(pilot_path), "method": "vace-thumbnail-pilot",
        }
        torch.save(aligned_pilot, args.out / "pilot" / name)
        subprocess.run([
            sys.executable, "scripts/vace_matched_baseline.py", "--arms", str(rollout_path),
            "--out", str(args.out / "A20k"),
        ], check=True)
        make_panels(args.out / scene, scene, aligned_pilot, sixview, args.step)

    comparison = {}
    for method, flag, directory in (
        ("sixview", "--rgb", args.renders),
        ("pilot", "--rgb", args.out / "pilot"),
        ("A20k", "--from_lat", args.out / "A20k"),
    ):
        score = args.out / f"{method}.json"
        subprocess.run([sys.executable, "scripts/score_rgb.py", flag, str(directory), "--out", str(score)], check=True)
        comparison[method] = json.loads(score.read_text())["drives"]
    summary = {}
    for scene in SCENES:
        scores = {method: runs[f"{scene}_s0"] for method, runs in comparison.items()}
        if any(
            any(record[field] != scores["sixview"][field] for field in ("accepted", "placement_ticks"))
            for record in scores.values()
        ):
            raise ValueError(f"{scene}: signed scorer selected different frames by method")
        summary[scene] = {
            method: {key: record[key] for key in ("car_f1", "recall", "road_iou", "ghosts", "accepted", "placement_ticks")}
            for method, record in scores.items()
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    evaluate(parser.parse_args())
