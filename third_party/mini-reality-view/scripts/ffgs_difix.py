"""Repair signed FF-GS RGB frames with Difix or opacity-masked SD 1.5."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from ffgs_chase import BASE, ROOT, font, manifest_rows, montage, rgb_image, sheet, u8

RAW = ROOT / "runs/ffgs/render-3762951"
STILLS = {"scene-0285": 95, "scene-0468": 100, "scene-0396": 90}
MODELS = {
    "difix": ("nvidia/difix", "2b0c6fb5797c26b01154dfdeb19d36e5e2eaf388"),
    "inpaint": ("sd-legacy/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"),
}
LABELS = {"difix": "FF-GS + Difix", "inpaint": "FF-GS + masked SD 1.5"}
ALPHA_THRESHOLD = 0.10


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def repair_pipeline(arm):
    from huggingface_hub import try_to_load_from_cache

    model, revision = MODELS[arm]
    index = try_to_load_from_cache(model, "model_index.json", revision=revision)
    if not isinstance(index, str):
        raise FileNotFoundError(f"Missing offline model index for {model} at {revision}")
    path = Path(index).parent
    kwargs = {"torch_dtype": torch.float16, "local_files_only": True, "requires_safety_checker": False}
    if arm == "difix":
        from pipeline_difix import DifixPipeline

        pipe = DifixPipeline.from_pretrained(path, **kwargs)

        def repair(image, mask, generator):
            return pipe("remove degradation", image=image, num_inference_steps=1,
                        timesteps=[199], guidance_scale=0.0, generator=generator).images[0]
    else:
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            path, safety_checker=None, feature_extractor=None, image_encoder=None, **kwargs)
        assert pipe.unet.config.in_channels == 4, "Expected the cached SD 1.5 base UNet"
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        def repair(image, mask, generator):
            result = pipe(
                "Realistic road surface in a rear chase camera view of a city street, "
                "matching the perspective and lighting of the surrounding street",
                image=image, mask_image=mask, height=image.height, width=image.width,
                strength=1.0, num_inference_steps=15, guidance_scale=5.0,
                generator=generator,
            ).images[0]
            return Image.composite(result, image, mask)

    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return repair


def checked_alpha(path, directory, run, accepted):
    rerender = load(directory / "rgb" / path.name)
    for key in ("ticks", "ok", "hard"):
        assert torch.equal(rerender[key], run[key]), (path.name, key)
    assert torch.equal(rerender.get("src_ticks", rerender["ticks"]),
                       run.get("src_ticks", run["ticks"])), path.name
    delta = (rerender["rgb"][accepted].float() - run["rgb"][accepted]).abs()
    mean_error = delta.mean().item()
    assert mean_error < 0.5, f"{path.name} opacity rerender RGB MAE {mean_error:.3f}/255"
    alpha = rerender["alpha"]
    assert alpha.shape == run["rgb"].shape[:1] + run["rgb"].shape[-2:]
    assert torch.isfinite(alpha).all() and 0 <= alpha.min() <= alpha.max() <= 1
    return alpha, mean_error


@torch.inference_mode()
def infer(a):
    repair = repair_pipeline(a.arm)
    print(f"MODEL_READY {a.arm} {torch.cuda.get_device_name()}", flush=True)
    timing = {"model": MODELS[a.arm], "device": torch.cuda.get_device_name(), "drives": {}}
    (a.out / "rgb").mkdir(parents=True, exist_ok=True)
    for path in sorted((a.raw / "rgb").glob("*_s0.pt")):
        run = load(path)
        accepted = run["ok"] & ~run["hard"]
        raw = run["rgb"]
        frames = raw.clone()
        alpha, parity = checked_alpha(path, a.alpha, run, accepted) if a.alpha else (None, None)
        times = {}
        for i in torch.where(accepted)[0].tolist():
            tick = int(run["ticks"][i])
            image = rgb_image(raw[i])
            mask = Image.fromarray((alpha[i].numpy() < ALPHA_THRESHOLD).astype(np.uint8) * 255) if a.alpha else None
            generator = torch.Generator(device="cuda").manual_seed(0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = repair(image, mask, generator) if mask is None or mask.getbbox() else image
            torch.cuda.synchronize()
            times[tick] = time.perf_counter() - start
            frame = torch.from_numpy(np.array(result)).permute(2, 0, 1)
            assert frame.shape == raw[i].shape and frame.dtype == torch.uint8
            frames[i] = frame
            if len(times) == 1:
                print(f"FIRST_FRAME {a.arm} {path.stem} t{tick:04d} {times[tick]:.3f}s", flush=True)

        scene = path.stem.rsplit("_s", 1)[0]
        dst = a.out / "rgb" / path.name
        torch.save(dict(run, rgb=frames, method=LABELS[a.arm]), dst.with_suffix(".tmp"))
        os.replace(dst.with_suffix(".tmp"), dst)
        timing["drives"][scene] = {"seconds_by_tick": times, "rerender_rgb_mae_u8": parity}
        print(f"REPAIR_OK {scene} n={len(times)} median_s={statistics.median(times.values()):.4f}", flush=True)
    assert sum(len(d["seconds_by_tick"]) for d in timing["drives"].values()) == 796
    (a.out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


@torch.inference_mode()
def panels(a):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", local_files_only=True).cuda().eval()
    manifest = manifest_rows()
    out = a.out / "panels"
    out.mkdir(exist_ok=True)
    labels = ("Real cameras", "FF-GS raw", LABELS[a.arm], "A@20k")
    for path in sorted((a.out / "rgb").glob("*_s0.pt")):
        scene = path.stem.rsplit("_s", 1)[0]
        if scene not in STILLS and not a.video:
            continue
        run = load(path)
        raw = load(a.raw / "rgb" / path.name)["rgb"]
        lat = load(BASE / path.name)["lat"]
        ticks = run["ticks"].tolist()
        positions = torch.where(run["ok"] & ~run["hard"])[0].tolist()
        still = ticks.index(STILLS[scene]) if scene in STILLS else None
        assert still is None or still in positions, (scene, still)

        def panel(i):
            tick = ticks[i]
            views = []
            for filename in manifest[scene][tick]["files"]:
                with Image.open(ROOT / "data/nuscenes_full" / filename) as source:
                    source.draft("RGB", (456, 256))
                    views.append(source.convert("RGB"))
            decoded = vae.decode(lat[i][None].cuda().float() / 0.18215).sample[0].clamp(-1, 1)
            cells = (montage(views, font(13)), rgb_image(raw[i]), rgb_image(run["rgb"][i]),
                     rgb_image(u8((decoded + 1) / 2)))
            return sheet(cells, labels, f"{scene} | tick {tick:04d}")

        if still is not None:
            panel(still).save(out / f"{scene}_t{ticks[still]:04d}.png")

        if a.video:
            first, last = positions[0], positions[-1]
            frame = panel(first)
            tmp = out / f"{scene}.tmp.mp4"
            with subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{frame.width}x{frame.height}", "-r", "10", "-i", "-",
                 "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "19", str(tmp)],
                stdin=subprocess.PIPE,
            ) as video:
                for i in range(first, last + 1):
                    if i != first and bool(run["ok"][i] & ~run["hard"][i]):
                        frame = panel(i)
                    video.stdin.write(frame.tobytes())
                video.stdin.close()
                if video.wait():
                    raise RuntimeError(f"ffmpeg failed for {scene}")
            os.replace(tmp, out / f"{scene}.mp4")
        print(f"PANELS_OK {scene} {out}", flush=True)


def summary(a):
    runs = {tag: json.loads((path / "score.json").read_text())
            for tag, path in (("raw", a.raw), (a.arm, a.out))}
    baseline = runs["raw"]
    reference = json.loads((ROOT / "runs/troll/m_A20k_indep_dev.json").read_text())["drives"]
    runs["a20k"] = {"drives": {key: reference[key] for key in baseline["drives"]}}
    preflight = json.loads((a.raw / "timing.json").read_text())["drives"]
    timing = json.loads((a.out / "timing.json").read_text())["drives"]
    metrics = ("car_f1", "recall", "road_iou", "ghosts")
    result = {}
    assert baseline["binding"]["weights"] == runs[a.arm]["binding"]["weights"]
    assert baseline["binding"]["temporal_metrics"] == runs[a.arm]["binding"]["temporal_metrics"]
    for tag, score in runs.items():
        drives = score["drives"]
        assert drives.keys() == baseline["drives"].keys()
        assert sum(d["accepted"] for d in drives.values()) == 796
        assert sum(len(d["placement_ticks"]) for d in drives.values()) == 173
        for key, signed in baseline["drives"].items():
            actual = drives[key]
            for field in ("scorer_sha", "ticks", "accepted", "placement_ticks"):
                assert actual[field] == signed[field], (tag, key, field)
            assert actual["ghost_per_tick"].keys() == signed["ghost_per_tick"].keys(), (tag, key)
        result[tag] = {field: statistics.mean(d[field] for d in drives.values()) for field in metrics}
    for scene, rec in timing.items():
        assert rec["seconds_by_tick"].keys() == baseline["drives"][f"{scene}_s0"]["ghost_per_tick"].keys()
    result["raw"]["median_s"] = statistics.median(
        t[1] for d in preflight.values() for t in d["seconds_by_tick"].values())
    result[a.arm]["median_s"] = statistics.median(
        t for d in timing.values() for t in d["seconds_by_tick"].values())

    if a.alpha:
        # A fixed opacity mask from the raw geometry identifies pixels the RGB fix had to synthesize.
        white = {name: 0 for name in ("raw", a.arm)}
        pixels = 0
        for path in sorted((a.raw / "rgb").glob("*_s0.pt")):
            raw = load(path)
            accepted = raw["ok"] & ~raw["hard"]
            alpha, _ = checked_alpha(path, a.alpha, raw, accepted)
            hole = alpha[accepted] < ALPHA_THRESHOLD
            pixels += int(hole.sum())
            for tag, rgb in (("raw", raw["rgb"]), (a.arm, load(a.out / "rgb" / path.name)["rgb"])):
                white[tag] += int(((rgb[accepted] >= 245).all(dim=1) & hole).sum())
        assert pixels
        result["hole_pixels"] = pixels
        for tag in white:
            result[tag]["near_white_fraction_in_hole"] = white[tag] / pixels

    (a.out / "matched_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("infer", "panels", "summary"))
    p.add_argument("arm", choices=tuple(MODELS))
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--alpha", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video", action="store_true")
    a = p.parse_args()
    if a.phase == "infer" and (a.arm == "inpaint") != bool(a.alpha):
        p.error("inpaint inference requires --alpha, Difix inference uses raw RGB")
    {"infer": infer, "panels": panels, "summary": summary}[a.phase](a)


if __name__ == "__main__":
    main()
