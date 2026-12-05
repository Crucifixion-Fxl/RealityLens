"""Compare CausVid or native Wan VACE before and after AV2 tuning against held-out front-camera photos."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import av2_lora as fit
from realook_encode import KEEP


ARMS = ("base", "tuned")
REGIONS = ("static", "static_holes")


def error_sums(prediction, target, mask):
    # Signed subtraction and int64 accumulation preserve exact uint8 RGB errors.
    diff = prediction[mask].astype(np.int16) - target[mask]
    return np.array([diff.shape[0], np.abs(diff).sum(dtype=np.int64),
                     np.square(diff, dtype=np.int32).sum(dtype=np.int64)], dtype=np.int64)


def metrics(counts):
    pixels, absolute, squared = map(int, counts)
    mae = absolute / (3 * pixels) if pixels else None
    mse = squared / (3 * pixels) if pixels else None
    psnr = 10 * math.log10(255 ** 2 / mse) if mse else None
    return dict(pixels=pixels, mae_0_255=mae, mse_0_255=mse, psnr_db=psnr)


def preview(rows, out, model_label):
    width, height = fit.SIZE
    heading, caption = 28, 25
    canvas = Image.new("RGB", (3 * width, heading + (height + caption) * len(rows)), "#16191e")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for i, title in enumerate(("Held-out front camera", model_label, model_label + " + AV2 LoRA")):
        draw.text((i * width + 8, 4), title, fill="white", font=font)
    for index, (name, images) in enumerate(rows):
        y = heading + index * (height + caption)
        draw.text((8, y + 2), name, fill="#e1e4e8", font=font)
        for i, image in enumerate(images):
            canvas.paste(Image.fromarray(image), (i * width, y + caption))
    canvas.save(out)


def photo_inputs(pair_dir, cache_dir, excluded_logs):
    clips = {p.stem: p for p in cache_dir.glob("*.pt")}
    pairs = {p.stem: p for p in pair_dir.glob("*.npz") if not p.name.endswith(".partial.npz")}
    if not clips or set(clips) != set(pairs):
        raise ValueError("Expected one original evaluation pair for every latent, with matching filenames")
    contexts, logs = {}, {}
    digest = hashlib.sha256()
    for name in sorted(clips):
        item = fit.load(clips[name])
        src = item["source"]
        if (src["hole_augmented"] or src["pair_sha256"] != fit.sha256(pairs[name]) or
                src["revision"] != fit.sampler.REV or src["format"] != fit.FORMAT):
            raise ValueError(f"{name}: cache must be the unaugmented evaluation encoding of this pair")
        logs[name] = item["meta"]["log_id"]
        if logs[name] in excluded_logs:
            raise ValueError(f"{name}: evaluation log overlaps training or model selection")
        contexts[name] = item["context"]
        if tuple(contexts[name].shape) != (1, 96, 5, 36, 64) or not torch.isfinite(contexts[name]).all():
            raise ValueError(f"{name}: invalid conditioning latent")
        digest.update(f"{clips[name].name}\t{fit.sha256(clips[name])}\n".encode())
    return contexts, pairs, logs, digest.hexdigest()


@torch.inference_mode()
def evaluate(args):
    checkpoint = fit.load(args.checkpoint)
    train_logs = set(checkpoint["identity"]["training_log_ids"])
    step = checkpoint["step"]
    del checkpoint
    contexts, pairs, _, _ = photo_inputs(args.pairs, args.cache, train_logs)

    noise = fit.fixed_noise(fit.SIZE, args.seed)
    native = args.sampler == "vace24"
    if native:
        fit.ref.VACE = str(args.model)
        model, digest = fit.sampler.load_vace_with_lora("cuda", fit.DTYPE, args.checkpoint, size=fit.SIZE)
        vae = fit.codec(args.model)
        options = SimpleNamespace(seed=args.seed, noise=noise, revision=fit.sampler.REV, sample_steps=24, sixview=False)
        scheduler = fit.ref.UniPCMultistepScheduler.from_pretrained(args.model, subfolder="scheduler",
                                                                     local_files_only=True)
        scheduler.set_timesteps(options.sample_steps)
        timesteps = scheduler.timesteps.tolist()
        model_label, context_scale = "Wan VACE (24-step UniPC)", 1.0
    else:
        model, digest = fit.replay_model(args.model, args.generator, args.checkpoint)
        timesteps = list(fit.sampler.CAUSVID_TIMESTEPS)
        model_label, context_scale = "CausVid + VACE (3 steps)", fit.live.SCALE
    text = torch.zeros((1, 1, model.config.text_dim), dtype=fit.DTYPE, device="cuda")
    samples = {}
    for arm in ARMS:
        if arm == "base":
            model.disable_adapters()
        else:
            model.enable_adapters()
        for name, context in contexts.items():
            # Single-window sampling uses the same CPU noise and re-noise seeds for both adapter states.
            if native:
                samples[arm, name] = fit.ref.sample_rgb(model, vae, context.cuda(), text, options)
            else:
                z = fit.sampler.causvid_latent(model, context.cuda(), text, noise, context_scale, args.seed)
                if z is None or not torch.isfinite(z).all():
                    raise ValueError(f"Invalid {arm} render for {name}")
                samples[arm, name] = z.cpu()
                del z
            print(f"Sampled {arm} {name}", flush=True)
    del model, contexts
    gc.collect()
    torch.cuda.empty_cache()

    if not native:
        vae = fit.codec(args.model)
    totals = {(a, r): np.zeros(3, dtype=np.int64) for a in ARMS for r in REGIONS}
    per_clip, rows = [], []
    middle = fit.FRAMES // 2
    for name in sorted(pairs):
        with np.load(pairs[name], allow_pickle=False) as pair:
            target = pair["target"]
            static = ~pair["moving"].astype(bool)
            holes = pair["alpha"] < KEEP
            meta = json.loads(str(pair["meta"]))
        if target.shape != (fit.FRAMES, fit.SIZE[1], fit.SIZE[0], 3) or static.shape != target.shape[:-1]:
            raise ValueError(f"Unexpected target shape in {name}")
        masks = dict(static=static, static_holes=static & holes)
        result = dict(clip=name, log_id=meta["log_id"], target_ns=meta["target_ns"])
        images = [target[middle].copy()]
        for arm in ARMS:
            sample = samples.pop((arm, name))
            frames = sample if native else fit.sampler.decode_rgb(vae, sample.cuda())
            if frames.shape != target.shape or frames.dtype != np.uint8:
                raise ValueError(f"Invalid {arm} frames for {name}")
            images.append(frames[middle].copy())
            result[arm] = {}
            for region, mask in masks.items():
                sums = error_sums(frames, target, mask)
                totals[arm, region] += sums
                result[arm][region] = metrics(sums)
        per_clip.append(result)
        label = f"{meta['log_id']}   |   frame {middle + 1} / {fit.FRAMES}   |   {meta['target_ns'][middle]} ns"
        rows.append((label, images))
    args.out.mkdir(parents=True, exist_ok=True)
    preview(rows, args.out / "frames.png", model_label)
    pooled = {arm: {region: metrics(totals[arm, region]) for region in REGIONS} for arm in ARMS}
    summary = dict(checkpoint_sha256=digest, checkpoint_step=step, seed=args.seed, size=list(fit.SIZE),
                   sampler=args.sampler, timesteps=timesteps, vace_context_scale=context_scale,
                   hole_alpha_below_uint8=KEEP, frames_per_clip=fit.FRAMES,
                   aggregation="All RGB channels of all eligible pixels across all frames and clips",
                   pooled=pooled, clips=per_clip)
    fit.sampler.atomic_json(summary, args.out / "metrics.json")
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pairs", "cache", "checkpoint", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--generator", type=Path, default=Path("/work/generator.pt"))
    parser.add_argument("--sampler", choices=("causvid3", "vace24"), default="causvid3")
    parser.add_argument("--seed", type=int, default=0)
    torch.set_num_threads(4)
    evaluate(parser.parse_args())
