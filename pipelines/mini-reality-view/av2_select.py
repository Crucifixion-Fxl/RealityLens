"""Rank AV2 LoRA checkpoints on validation drives, then measure the frozen choice on separate test drives."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import av2_lora as fit
from av2_photo_eval import KEEP, REGIONS, error_sums, metrics, photo_inputs


def checkpoint_path(run, step):
    return run / f"checkpoint-{step:05d}.pt"


def cohort(args, split, excluded_logs):
    contexts, pairs, logs, digest = photo_inputs(args.pairs / split, args.cache / split, excluded_logs)
    examples = {}
    for name in sorted(pairs):
        with np.load(pairs[name], allow_pickle=False) as source:
            target = source["target"]
            static = ~source["moving"].astype(bool)
            holes = static & (source["alpha"] < KEEP)
            meta = json.loads(str(source["meta"]))
        if meta["log_id"] != logs[name] or static.shape != target.shape[:-1]:
            raise ValueError(f"Invalid evaluation pair {name}")
        examples[name] = (logs[name], contexts[name], target, (static, holes))
    print(f"{split}: {len(examples)} clips in {len(set(logs.values()))} drives", flush=True)
    return examples, digest


def switch_checkpoint(model, parameters, path, step, identity):
    if step == 0:
        model.disable_adapters()
        return
    saved = fit.load(path)
    if saved["step"] != step or saved["identity"] != identity or saved["lora"].keys() != parameters.keys():
        raise ValueError(f"{path}: incompatible training configuration or LoRA")
    for name, p in parameters.items():
        value = saved["lora"][name]
        if value.shape != p.shape:
            raise ValueError(f"{path}: incompatible tensor shape {name}")
        p.copy_(value)
    model.enable_adapters()


def sample_checkpoint(args, split, examples, cohort_sha, runtime, identity, step):
    model, parameters, vae, text, noise, settings = runtime
    path = checkpoint_path(args.fit, step) if step else None
    stamp = dict(settings, cache_sha256=cohort_sha, step=step, checkpoint_sha256=fit.sha256(path) if step else None)
    directory = args.out / split / f"step-{step:05d}"
    directory.mkdir(parents=True, exist_ok=True)
    report, frames = directory / "metrics.json", directory / "middle-frames.npz"
    if report.exists() and frames.exists():
        previous = json.loads(report.read_text())
        if previous.get("identity") == stamp:
            return previous

    switch_checkpoint(model, parameters, path, step, identity)
    totals = {}
    clip_metrics, pictures = {}, {}
    middle = fit.FRAMES // 2
    for name, (log_id, context, target, masks) in examples.items():
        latent = fit.sampler.causvid_latent(model, context.cuda(), text, noise, fit.live.SCALE, args.seed)
        if latent is None or not torch.isfinite(latent).all():
            raise ValueError(f"No finite CausVid render for {name} at step {step}")
        prediction = fit.sampler.decode_rgb(vae, latent)
        del latent
        if prediction.shape != target.shape or prediction.dtype != np.uint8:
            raise ValueError(f"Render shape or dtype mismatch for {name}")
        sums = np.stack([error_sums(prediction, target, mask) for mask in masks])
        if log_id not in totals:
            totals[log_id] = np.zeros_like(sums)
        totals[log_id] += sums
        clip_metrics[name] = dict(log_id=log_id, **dict(zip(REGIONS, map(metrics, sums))))
        pictures[name] = prediction[middle].copy()

    by_drive = {key: dict(zip(REGIONS, map(metrics, value))) for key, value in totals.items()}
    static_scores = [m["static"]["psnr_db"] for m in by_drive.values()]
    if any(v is None for v in static_scores):
        raise ValueError(f"{split} contains a drive with an undefined static PSNR")
    pooled = dict(zip(REGIONS, map(metrics, sum(totals.values()))))
    result = dict(identity=stamp, drive_mean_static_psnr_db=sum(static_scores) / len(static_scores),
                  pooled=pooled, by_drive=by_drive, by_clip=clip_metrics)
    tmp = frames.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **pictures)
    tmp.replace(frames)
    fit.sampler.atomic_json(result, report)
    print(f"{split} step {step}: drive-mean static {result['drive_mean_static_psnr_db']:.4f} dB, "
          f"pooled {pooled['static']['psnr_db']:.4f} dB", flush=True)
    return result


def write_test_frames(directory, examples, steps):
    # One target and matched middle-frame renders per drive keeps the final strip readable.
    representatives = {}
    for name, (log_id, _, target, _) in examples.items():
        representatives.setdefault(log_id, (name, target[fit.FRAMES // 2]))
    width, height = fit.SIZE
    columns = 1 + len(steps)
    strip = Image.new("RGB", (width * columns, 32 + (height + 26) * len(representatives)), "#1b1d22")
    draw = ImageDraw.Draw(strip)
    font = ImageFont.load_default(size=17)
    labels = ["AV2 front camera"] + ["Public base" if step == 0 else f"LoRA step {step}" for step in steps]
    for i, label in enumerate(labels):
        draw.text((i * width + 8, 3), label, fill="white", font=font)
    for row, (log_id, (_, target)) in enumerate(representatives.items()):
        y = 32 + row * (height + 26)
        draw.text((8, y), log_id, fill="white", font=font)
        strip.paste(Image.fromarray(target), (0, y + 26))
    for i, step in enumerate(steps, 1):
        with np.load(directory / f"step-{step:05d}" / "middle-frames.npz") as archive:
            for row, (name, _) in enumerate(representatives.values()):
                y = 32 + row * (height + 26)
                strip.paste(Image.fromarray(archive[name]), (i * width, y + 26))
    strip.save(directory / "frames.jpg", quality=92)


def choose(scores, candidates):
    # Prefer the earlier checkpoint on a tie, including the untuned public base.
    return max(candidates, key=lambda step: (scores[step]["drive_mean_static_psnr_db"], -step))


@torch.inference_mode()
def run(args):
    positive = sorted(set(args.steps))
    if not positive or positive[0] < 1:
        raise ValueError("Supply at least one positive checkpoint step")
    final = positive[-1]
    for step in positive:
        if not checkpoint_path(args.fit, step).is_file():
            raise ValueError(f"Missing checkpoint for requested step {step}")
    first = checkpoint_path(args.fit, positive[0])
    identity = fit.load(first)["identity"]
    training_logs = set(identity["training_log_ids"])
    validation, val_sha = cohort(args, "val", training_logs)
    val_logs = {ex[0] for ex in validation.values()}
    if val_sha != identity["validation_cache_sha256"] or val_logs != set(identity["validation_log_ids"]):
        raise ValueError("Evaluation validation drives or cache differ from the fit")
    model, _ = fit.replay_model(args.model, args.generator, first)
    parameters = {name: p for name, p in model.named_parameters() if ".lora_" in name}
    text = torch.zeros((1, 1, model.config.text_dim), device="cuda", dtype=fit.DTYPE)
    settings = dict(sampler="causvid3", wan_revision=fit.sampler.REV, generator_sha256=fit.sha256(args.generator),
                    seed=args.seed, conditioning=fit.FORMAT, context_scale=fit.live.SCALE,
                    timesteps=list(fit.sampler.CAUSVID_TIMESTEPS), hole_alpha_below_uint8=KEEP,
                    frames_per_clip=fit.FRAMES)
    runtime = model, parameters, fit.codec(args.model), text, fit.fixed_noise(fit.SIZE, args.seed), settings
    scores = {step: sample_checkpoint(args, "val", validation, val_sha, runtime, identity, step)
              for step in [0] + positive}
    tuned = choose(scores, positive)
    selected = choose(scores, list(scores))
    selection = dict(rule="Highest unweighted mean across drives of each drive's pixel-pooled static PSNR; ties go to earlier step.",
                     validation_logs=sorted(val_logs), selected_step=selected, best_tuned_step=tuned,
                     final_step=final, validation_cache_sha256=val_sha,
                     validation=[dict(step=step, drive_mean_static_psnr_db=r["drive_mean_static_psnr_db"],
                                      pooled=r["pooled"], checkpoint_sha256=r["identity"]["checkpoint_sha256"])
                                 for step, r in scores.items()])
    if args.validation_only:
        fit.sampler.atomic_json(selection, args.out / "validation-progress.json")
        return
    # Freeze the choice before reading test photos and exclusively use validation scores for ranking.
    selection_file = args.out / "selection.json"
    if selection_file.exists() and json.loads(selection_file.read_text()) != selection:
        raise ValueError("A different selection has already been locked in this evaluation directory")
    fit.sampler.atomic_json(selection, selection_file)
    del validation
    test, test_sha = cohort(args, "test", training_logs | val_logs)
    test_steps = sorted({0, selected, tuned, final})
    test_results = {step: sample_checkpoint(args, "test", test, test_sha, runtime, identity, step)
                    for step in test_steps}
    write_test_frames(args.out / "test", test, test_steps)
    test_summary = dict(test_logs=sorted({ex[0] for ex in test.values()}), test_clips=len(test), test_cache_sha256=test_sha,
                        selected_step=selected, best_tuned_step=tuned, final_step=final,
                        test=[dict(step=step, drive_mean_static_psnr_db=r["drive_mean_static_psnr_db"], pooled=r["pooled"],
                                   checkpoint_sha256=r["identity"]["checkpoint_sha256"])
                              for step, r in test_results.items()])
    fit.sampler.atomic_json(test_summary, args.out / "test-summary.json")
    print(json.dumps(test_summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fit", "pairs", "cache", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--validation-only", action="store_true", help="Score available checkpoints without opening test data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--generator", type=Path, default=Path("/work/generator.pt"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (args.out / ".evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
