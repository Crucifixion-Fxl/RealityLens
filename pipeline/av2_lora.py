"""Encode AV2 rephotography pairs, fit the VACE context LoRA and replay its CausVid transfer.

Run with the same Python environment and PYTHONPATH as the mini-reality-view demo.
"""
import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
from peft import LoraConfig

import live_egoctl as live
import live_step1 as sampler
import train_vace_sim as ref
from mrv.wan_cond import sigma_shift, wan_encode
from realook_encode import KEEP, latent_weight
from vace_aligned import FORMAT, encode_context, fixed_noise


DTYPE = torch.bfloat16
SIZE = (512, 288)
FRAMES = 17
VALIDATION_SIGMAS = (.25, .60, .85)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def codec(model_path):
    return AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=DTYPE,
                                            local_files_only=True).cuda().eval()


@torch.inference_mode()
def encode(args, *, vae=None, files=None):
    scoped = files is not None
    if files is None:
        files = [p for p in sorted(args.pairs.glob("*.npz")) if not p.name.endswith(".partial.npz")]
    if not files and not scoped:
        raise ValueError(f"No complete photo pairs in {args.pairs}")
    args.out.mkdir(parents=True, exist_ok=True)
    if vae is None:
        vae = codec(args.model)
    usable = 0
    for path in files:
        out = args.out / f"{path.stem}.pt"
        augment = not args.validation and random.Random(f"{args.seed}:{path.stem}").random() < .5
        source = dict(pair_sha256=sha256(path), hole_augmented=augment, revision=sampler.REV, format=FORMAT)
        if out.exists() and load(out)["source"] == source:
            usable += 1
            continue
        with np.load(path, allow_pickle=False) as pair:
            rgb, target = pair["rgb"], pair["target"]
            coverage = pair["alpha"] >= KEEP
            if augment:
                coverage &= pair["chase_alpha"] >= KEEP
            moving = pair["moving"].astype(bool, copy=False)
            meta = json.loads(str(pair["meta"]))
        expected = (FRAMES, SIZE[1], SIZE[0], 3)
        if (rgb.shape != expected or target.shape != expected or rgb.dtype != np.uint8 or
                target.dtype != np.uint8 or moving.shape != expected[:-1] or not meta.get("log_id")):
            raise ValueError(f"Invalid AV2 pair {path}")
        weight = latent_weight(moving)
        if not weight.any():
            if args.validation:
                raise ValueError(f"No static validation cells in {path}")
            out.unlink(missing_ok=True)
            print(f"skip {path.name}: no unmasked latent cells", flush=True)
            continue
        usable += 1
        x0 = wan_encode(vae, ref.as_video(target, "cuda")).to(DTYPE).cpu()
        context = encode_context(vae, rgb, coverage).to(DTYPE).cpu()
        if not torch.isfinite(x0).all():
            raise ValueError(f"Non-finite photo latent in {path}")
        meta.update(hole_augmented=augment, coverage=float(coverage.mean()), static_cells=float(weight.float().mean()))
        ref.atomic_save(dict(x0=x0, context=context, weight=weight, meta=meta, source=source), out)
        print(f"encoded {path.name}  coverage={meta['coverage']:.3f} static={meta['static_cells']:.3f}", flush=True)

    if not usable and not scoped:
        raise ValueError(f"No usable supervision in {args.pairs}")
    return usable


def read_cache(folder):
    """Bind the training cache to its contents and keep the small tensors memory-mapped on CPU."""
    clips, logs = {}, set()
    digest = hashlib.sha256()
    shapes = [(1, 16, 5, 36, 64), (1, 96, 5, 36, 64), (1, 1, 5, 36, 64)]
    for path in sorted(folder.glob("*.pt")):
        item = load(path)
        example = tuple(item[key] for key in ("x0", "context", "weight"))
        if [tuple(t.shape) for t in example] != shapes or not example[-1].any():
            raise ValueError(f"Invalid latent training clip {path}")
        if item["source"]["revision"] != sampler.REV or item["source"]["format"] != FORMAT:
            raise ValueError(f"Incompatible VACE latent {path}")
        clips[path.stem] = example
        logs.add(item["meta"]["log_id"])
        digest.update(f"{path.name}\t{sha256(path)}\n".encode())
    if not clips:
        raise ValueError(f"No encoded clips in {folder}")
    return clips, sorted(logs), digest.hexdigest()


def flow_error(model, text, example, generator, sigma=None):
    x0, context, weight = (tensor.cuda() for tensor in example)
    x0 = x0.float()
    if sigma is None:
        sigma = sigma_shift(torch.rand(1, generator=generator, device="cuda"), 3.)
    else:
        sigma = torch.tensor([sigma], device="cuda")
    noise = torch.randn(x0.shape, generator=generator, device="cuda")
    x_t = torch.lerp(x0, noise, sigma)
    pred = ref.predict(model, x_t, sigma * 1000, context, text)
    error = (pred - (noise - x0)).square()
    return (error * weight).sum(), weight.sum() * pred.size(1)


@torch.inference_mode()
def validate(model, text, val):
    model.eval()
    # Reset each evaluation so every checkpoint sees exactly the same clips, sigmas and noise.
    generator = torch.Generator(device="cuda").manual_seed(7341)
    total, cells = 0., 0
    for example in val.values():
        for sigma in VALIDATION_SIGMAS:
            numerator, denominator = flow_error(model, text, example, generator, sigma)
            total += numerator.item()
            cells += denominator.item()
    model.train()
    return dict(val_masked_flow_mse=total / cells, val_clips=len(val), val_sigmas=VALIDATION_SIGMAS,
                val_noise_seed=7341)


def transformer(path):
    return WanVACETransformer3DModel.from_pretrained(path, subfolder="transformer", torch_dtype=DTYPE,
                                                     local_files_only=True)


def training_clips(names, sampling, seed, rng, start, end):
    """Yield the same clip stream across resumes; every shuffled epoch covers the complete cache."""
    order = None
    for step in range(start + 1, end + 1):
        if sampling == "shuffled-epochs":
            epoch, offset = divmod(step - 1, len(names))
            if order is None or offset == 0:
                order = list(names)
                random.Random(f"av2:{seed}:{epoch}").shuffle(order)
            clip = order[offset]
        else:
            clip = rng.choice(names)
        yield step, clip


def backward_clips(model, text, training, clips, generator):
    """Accumulate the mean of per-clip flow losses, preserving each clip's static-mask denominator."""
    summed_loss = 0.
    for name in clips:
        numerator, denominator = flow_error(model, text, training[name], generator)
        loss = numerator / denominator
        (loss / len(clips)).backward()
        summed_loss += loss.detach()
    return summed_loss / len(clips)


def recover_journal(path, step, identity):
    """Discard only updates lost after the checkpoint on an interrupted run."""
    if not path.exists():
        return
    recovered = []
    plain_identity = json.loads(json.dumps(identity))
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        row = json.loads(line)
        if row["event"] == "start" and any(row.get(k) != v for k, v in plain_identity.items()):
            raise ValueError(f"The existing metrics in {path} belong to another fit")
        if row["step"] <= step:
            recovered.append(line)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(b"".join(recovered))
    tmp.replace(path)


def train(args):
    training, logs, cache_sha = read_cache(args.cache)
    val, val_logs, val_sha = read_cache(args.val_cache) if args.val_cache else ({}, [], None)
    if set(logs) & set(val_logs):
        raise ValueError(f"Training and validation share AV2 logs: {set(logs) & set(val_logs)}")
    identity = dict(revision=sampler.REV, base=ref.BASE_REVISION, size=SIZE, frames=FRAMES, conditioning=FORMAT,
                    vae_source="VACE", training_cache_sha256=cache_sha, validation_cache_sha256=val_sha,
                    training_log_ids=logs, validation_log_ids=val_logs, lr=args.lr, warmup=args.warmup, seed=args.seed)
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be a positive integer")
    if args.grad_accum != 1:
        identity["grad_accum"] = args.grad_accum
    if args.sampling != "replacement":
        identity["sampling"] = args.sampling
    initial = getattr(args, "init_adapter", None)
    if initial:
        identity["initial_adapter_sha256"] = sha256(initial)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = args.out / "metrics.jsonl"
    if (metrics.exists() or any(args.out.glob("checkpoint-*.pt"))) and not args.resume:
        raise ValueError(f"Existing run in {args.out}; select a fresh directory or resume its checkpoint")
    if args.save_every <= 0 or args.lr <= 0 or args.warmup < 0 or any(s <= 0 for s in args.save_at):
        raise ValueError("Expected a positive learning rate/save interval and nonnegative warmup")
    torch.manual_seed(args.seed)
    model = transformer(args.model).cuda()
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=ref.TARGET_MODULES))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not params or any(not n.startswith("vace_blocks.") or ".lora_" not in n for n in params):
        raise ValueError("Unexpected trainable tensors")
    for p in params.values():
        p.data = p.data.float()
    if initial:
        saved = load(initial)
        prior = saved["identity"]
        if any(prior[k] != identity[k] for k in ("revision","base","size","frames","conditioning")):
            raise ValueError("Initial adapter is incompatible with this model or conditioning format")
        if set(saved["lora"]) != set(params) or set(prior["training_log_ids"]) & set(val_logs):
            raise ValueError("Initial adapter tensors or training/validation split are incompatible")
        # Preserve the complete training lineage for downstream holdout checks, even when the new cache changes.
        identity["training_log_ids"] = sorted(set(logs) | set(prior["training_log_ids"]))
        if not args.resume:
            with torch.no_grad():
                for name, p in params.items():
                    if saved["lora"][name].shape != p.shape:
                        raise ValueError(f"Initial adapter shape mismatch in {name}")
                    p.copy_(saved["lora"][name])
        del saved
    model.enable_gradient_checkpointing()
    model.train()
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    rng = random.Random(args.seed)
    start = 0
    if args.resume:
        saved = load(args.resume)
        if saved["identity"] != identity or set(saved["lora"]) != set(params):
            raise ValueError("Resume checkpoint model, data or training configuration differs")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(saved["lora"][name])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["rng"])
        generator.set_state(saved["generator"])
        start = saved["step"]
        del saved
        if any(int(p.stem.split("-")[-1]) > start for p in args.out.glob("checkpoint-*.pt")):
            raise ValueError("Output contains checkpoints newer than the requested resume step")
    if args.steps <= start:
        raise ValueError(f"Requested {args.steps} total updates with start at {start}")

    if args.resume:
        recover_journal(metrics, start, identity)
    config = dict(identity, target_steps=args.steps, save_every=args.save_every, save_at=sorted(set(args.save_at)),
                  sampling=args.sampling, train_cache=str(args.cache), val_cache=str(args.val_cache) if val else None,
                  train_clips=len(training), validation_clips=len(val), lora_rank=16, lora_alpha=16,
                  target_modules=ref.TARGET_MODULES, trainable_parameters=sum(p.numel() for p in params.values()),
                  batch_size=args.grad_accum, micro_batch_size=1, grad_accum=args.grad_accum,
                  clip_presentations=args.steps * args.grad_accum, model_dtype=str(DTYPE), trainable_dtype="torch.float32", optimizer="AdamW",
                  started_from=str(args.resume or initial or "public VACE base"),
                  cuda=torch.version.cuda, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    sampler.atomic_json(config, args.out / "training-config.json")

    def record(row):
        line = json.dumps(row, allow_nan=False)
        with metrics.open("a") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    text = torch.zeros((1, 1, model.config.text_dim), device="cuda", dtype=DTYPE)
    record(dict(event="start", step=start, train_clips=len(training), trainable_parameters=sum(p.numel() for p in params.values()),
                trainable_tensors=len(params), batch_size=args.grad_accum, micro_batch_size=1, steps=args.steps, gpu=torch.cuda.get_device_name(), **identity))
    if val:
        record(dict(event="validation", step=start, **validate(model, text, val)))
    draws = training_clips(sorted(training), args.sampling, args.seed, rng,
                           start * args.grad_accum, args.steps * args.grad_accum)
    for step in range(start + 1, args.steps + 1):
        clips = [next(draws)[1] for _ in range(args.grad_accum)]
        optimizer.zero_grad(set_to_none=True)
        lr = args.lr * min(1., step / max(1, args.warmup))
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss = backward_clips(model, text, training, clips, generator)
        grad = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True).item()
        if grad == 0.:
            raise RuntimeError(f"Zero gradient on step {step}")
        optimizer.step()
        record(dict(event="train", step=step, clip=clips[0], clips=clips, clip_presentations=step * args.grad_accum,
                    train_masked_flow_mse=loss.item(), grad_norm=grad,
                    lr=lr, peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3)))
        if step % args.save_every and step not in args.save_at and step != args.steps:
            continue
        path = args.out / f"checkpoint-{step:05d}.pt"
        ref.save_checkpoint(path, params, optimizer, step, identity, rng, generator)
        # A stock LoRA initializes every B matrix to zero. Check the disk copy against live parameters.
        saved = load(path)
        if saved["step"] != step or saved["identity"] != identity or set(saved["lora"]) != set(params):
            raise RuntimeError(f"Invalid checkpoint {path}")
        b_norm_sq = 0.
        for name, p in params.items():
            value = saved["lora"][name]
            if not torch.equal(value, p.detach().cpu()):
                raise RuntimeError(f"Checkpoint tensor mismatch in {name}")
            if ".lora_B." in name:
                b_norm_sq += value.square().sum().item()
        if not b_norm_sq > 0.:
            raise RuntimeError("No LoRA B weights updated")
        del saved
        record(dict(event="checkpoint", step=step, file=path.name, lora_b_l2=b_norm_sq**.5))
        if val:
            record(dict(event="validation", step=step, **validate(model, text, val)))


@torch.inference_mode()
def replay_model(model_path, generator_path, checkpoint=None):
    if checkpoint:
        # The native live3 loader checks model identity, adapter parameter names and every tensor shape.
        ref.VACE = str(model_path)
        model, digest = sampler.load_vace_with_lora("cuda", DTYPE, checkpoint, size=SIZE)
    else:
        model, digest = transformer(model_path).eval().cuda(), None
    state = load(generator_path)
    converted = sampler.convert_wan_state(state.get("generator", state))
    sampler.check_swap_names(sampler.base_parameters(model), converted)
    sampler.swap_backbone(model, converted)
    return model, digest


@torch.inference_mode()
def replay(args):
    model, digest = replay_model(args.model, args.generator, args.checkpoint)
    contexts = load(args.contexts)
    if args.windows is not None:
        if not 1 <= args.windows <= len(contexts):
            raise ValueError(f"Expected 1..{len(contexts)} windows, got {args.windows}")
        contexts = contexts[:args.windows]
    contexts = [v.cuda() for v in contexts]
    width, height = contexts[0].size(-1) * 8, contexts[0].size(-2) * 8
    text = torch.zeros((1, 1, model.config.text_dim), device="cuda", dtype=DTYPE)
    latent = live.causvid_joined(model, contexts, text, fixed_noise((width, height), args.seed), live.SCALE, args.seed)
    if latent is None or not torch.isfinite(latent).all():
        raise RuntimeError("Invalid CausVid output")
    del model, contexts
    gc.collect()
    torch.cuda.empty_cache()
    frames = sampler.decode_rgb(codec(args.model), latent)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".partial.npy").open("wb") as stream:
        np.save(stream, frames)
    args.out.with_suffix(".partial.npy").replace(args.out)
    print(json.dumps(dict(checkpoint_sha256=digest, seed=args.seed, shape=list(frames.shape), output=str(args.out))),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    enc = stages.add_parser("encode")
    enc.add_argument("--pairs", required=True, type=Path)
    enc.add_argument("--validation", action="store_true", help="Use observed coverage without artificial chase holes")
    fit = stages.add_parser("train")
    fit.add_argument("--cache", required=True, type=Path)
    fit.add_argument("--val-cache", type=Path)
    fit.add_argument("--steps", required=True, type=int)
    fit.add_argument("--lr", type=float, default=3e-5)
    fit.add_argument("--warmup", type=int, default=5)
    fit.add_argument("--grad-accum", type=int, default=1, help="Clips per optimizer update, averaged equally")
    fit.add_argument("--save-every", type=int, default=12)
    fit.add_argument("--save-at", type=int, nargs="*", default=[], help="Additional early checkpoints")
    fit.add_argument("--sampling", choices=("replacement", "shuffled-epochs"), default="replacement")
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--init-adapter", type=Path, help="Initialize LoRA weights on a new dataset; use the same option on resume")
    render = stages.add_parser("replay")
    render.add_argument("--contexts", type=Path, default=Path("/work/contexts.pt"))
    render.add_argument("--generator", type=Path, default=Path("/work/generator.pt"))
    render.add_argument("--checkpoint", type=Path)
    render.add_argument("--windows", type=int)
    for sub in (enc, fit, render):
        sub.add_argument("--model", type=Path, default=Path("/work/models/vace"))
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "train":
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args)
    else:
        {"encode": encode, "replay": replay}[args.stage](args)
