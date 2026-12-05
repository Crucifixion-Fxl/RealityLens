"""Slice the frozen Model A reference to the exact VACE development ticks."""

import argparse
import hashlib
import io
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageDraw, ImageFont
import torch

from mrv.guide import key_image


ARM_LABELS = {
    "vace-game": "VACE · game cameras",
    "vace-converted": "VACE · converted real cameras",
    "vace-real": "VACE · raw real cameras",
}


def read_rollout(path):
    raw = path.read_bytes()
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False), hashlib.sha256(raw).hexdigest()


def movie(path, scene, ticks, accepted, arms):
    panels = {arm["method"]: arm for arm in arms}
    if set(panels) == {"vace-game", "vace-game-swapped"} and len(arms) == 2:
        donor = panels["vace-game-swapped"].get("camera_scene", "")
        if panels["vace-game"].get("camera_scene") != scene or donor == scene or not re.fullmatch(r"scene-\d{4}", donor):
            raise ValueError("the swap movie needs one matched and one distinct donor scene")
        layout = [
            (scene, f"{scene} game reference"),
            ("vace-game", "VACE · matched cameras"),
            (donor, f"{donor} game reference"),
            ("vace-game-swapped", "VACE · swapped cameras"),
        ]
    elif set(panels) == set(ARM_LABELS) and len(arms) == len(ARM_LABELS):
        layout = [(scene, "Game reference"), *ARM_LABELS.items()]
    else:
        raise ValueError("the comparison movie needs the three input variants or the matched/swapped pair")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    path.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "1048x596", "-framerate", "10", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)
    ], stdin=subprocess.PIPE) as encoder:
        for i, tick in enumerate(ticks.tolist()):
            frame = Image.new("RGB", (1048, 596), "#151c23")
            draw = ImageDraw.Draw(frame)
            suffix = "" if bool(accepted[i]) else " · outside sync tolerance"
            draw.text((8, 8), f"{scene} · {tick / 10:.1f}s" + suffix, fill="white", font=font)
            for index, (source, label) in enumerate(layout):
                if source in panels:
                    rgb = panels[source]["rgb"][i].permute(1, 2, 0).contiguous().numpy()
                    tile = Image.fromarray(rgb)
                else:
                    tile = key_image("data/sim/keys_tpv10", source, tick)
                    if tile is None:
                        raise ValueError(f"missing game reference for {source} tick {tick}")
                x, y = 8 + index % 2 * 520, 34 + index // 2 * 278
                draw.text((x, y), label, fill="white", font=font)
                frame.paste(tile, (x, y + 20))
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode the comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/troll/A20k_indep_dev"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--movie", type=Path, help="Optional comparison of the three VACE input variants or the camera swap")
    args = parser.parse_args()
    name = args.arms[0].name
    if not re.fullmatch(r"scene-\d{4}_s[01]\.pt", name) or any(path.name != name for path in args.arms):
        parser.error("arms must share the same scene and seed (0 or 1)")

    arms = [read_rollout(path)[0] for path in args.arms]
    first = arms[0]
    run_identity = ("revision", "checkpoint_sha256", "sample_steps", "precision")
    if not first["checkpoint_sha256"] or any(
        any(arm[key] != first[key] for key in run_identity) for arm in arms
    ):
        raise ValueError("the VACE renders must share one trained checkpoint and inference settings")
    ticks = first["ticks"]
    accepted = first["ok"] & ~first["hard"]
    for arm in arms:
        rgb = arm["rgb"]
        if rgb.dtype != torch.uint8 or tuple(rgb.shape) != (len(ticks), 3, 256, 512):
            raise ValueError("unexpected RGB shape or type")
        if not torch.equal(arm["ticks"], ticks) or not torch.equal(arm["ok"] & ~arm["hard"], accepted):
            raise ValueError("VACE arms do not share the same ticks and acceptance flags")
    reference, digest = read_rollout(args.baseline / name)
    lookup = {int(tick): row for row, tick in enumerate(reference["ticks"])}
    indices = [lookup[int(tick)] for tick in ticks]
    if not torch.equal((reference["ok"] & ~reference["hard"])[indices], accepted):
        raise ValueError("the frozen Model A reference selects different accepted ticks")
    placement = ticks[accepted & (ticks % 5 == 0)].tolist()
    if not placement:
        raise ValueError("the matched interval has no accepted placement tick")
    record = {
        "ticks": ticks, "ok": first["ok"], "hard": first["hard"], "restart": first["restart"],
        "lat": reference["lat"][indices].clone(), "method": "A20k-matched-vace",
        "source_sha256": digest,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / name
    staged = target.with_suffix(".partial")
    torch.save(record, staged)
    staged.replace(target)
    print(f"{name} · {int(accepted.sum())}/{len(ticks)} accepted · placement ticks {placement}", flush=True)
    if args.movie:
        movie(args.movie, name.split("_s")[0], ticks, accepted, arms)


if __name__ == "__main__":
    main()
