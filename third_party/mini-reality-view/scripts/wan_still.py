"""Warm-start camera-only Wan stills from S1, using A's cached camera inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import zlib

import torch

from mrv import wan_cond as WC
from mrv import wan_plan as WP


def read(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def save(obj, path):
    temp = path.with_suffix(".pt.tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def paired_starts(enc, cache):
    for field in ("ticks", "ok", "hard"):
        if not torch.equal(enc[field], cache[field]):
            raise ValueError(f"Camera/target cache alignment mismatch: {field}")
    starts = cache["starts"]
    if len(starts) != len(cache["start_key"]):
        raise ValueError("Start indices and target latents differ in length")
    if len(starts) and (starts.min() < 0 or starts.max() >= len(enc["ticks"])):
        raise ValueError("Start index outside the camera sequence")
    if not (enc["ok"][starts] & ~enc["hard"][starts]).all():
        raise ValueError("Training starts contain rejected frames")
    # First causal plane is a single keyframe. Later planes represent four frames.
    return enc["tokens"][starts], cache["start_key"][:, :, :1].contiguous()


def guide_channels(latents, shares):
    sources = shares.repeat_interleave(4, dim=1).unsqueeze(2).to(latents)
    return torch.cat((latents, sources), dim=1)


def training_data(lists, rays, enc_dir, cache_dir, vae_sha, guide_version=None):
    scenes = WP.check_split_membership(lists["train"], lists, allowed=("train",))
    tokens, targets, scene_ids, views, extras = [], [], [], [], []
    for i, scene in enumerate(scenes, start=1):
        enc, cache = read(enc_dir / f"{scene}.pt"), read(cache_dir / f"{scene}.pt")
        if cache["meta"]["vae_sha"] != vae_sha:
            raise ValueError(f"{scene}: key latents use a different Wan VAE")
        tok, key = paired_starts(enc, cache)
        if len(tok):
            if tok.shape[1:] != (6, 144, 384) or rays[scene].shape != (6, 144, 6):
                raise ValueError(f"{scene}: expected A's six-view DINOv2 and ray layout")
            scene_ids.append(torch.full((len(tok),), len(views)))
            views.append(rays[scene])
            tokens.append(tok)
            targets.append(key)
            if guide_version is not None:
                if cache["meta"]["guide_version"] != guide_version:
                    raise ValueError(f"{scene}: cached guide differs from the teacher")
                extras.append(guide_channels(cache["start_guide"][:, :, :1], cache["src_lr"][cache["starts"]]))
        if i % 24 == 0:
            print(f"Read {i}/{len(scenes)} training drives", flush=True)
    if not tokens:
        raise ValueError("No accepted single-frame training examples")
    print(f"Loaded {sum(map(len, tokens))} accepted frames from {len(views)} train drives", flush=True)
    guides = torch.cat(extras) if extras else None
    return torch.cat(tokens), torch.cat(targets), torch.cat(scene_ids), torch.stack(views), guides


def build(teacher, dtype, grad_ckpt=False):
    cfg = teacher["cfg"]
    prompt = read(cfg["prompt_embed"]) if cfg.get("prompt_embed") else None
    model = WC.build(cfg["wan"], rank=cfg["rank"], tok_ticks="last", dtype=dtype,
                     grad_ckpt=grad_ckpt, prompt=prompt, seed=cfg["seed"])
    if dtype == torch.bfloat16 and WC.base_sha(model) != teacher["base_sha"]:
        raise ValueError("Loaded Wan backbone differs from the teacher")
    transfer = dict(teacher["trainable"])
    for name, param in model.trainable():
        if name.startswith("proj."):
            transfer[name] = param.detach()
    model.load_trainable(transfer)
    return model


def velocity(model, dtype, x, t, tok, ray, extra=None):
    if extra is None:
        extra = x.new_zeros((x.shape[0], WC.N_EXTRA, 1, *x.shape[-2:]))
    keep = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    with torch.autocast("cuda", dtype=dtype):
        return model(x, extra, t, tok[:, None, None], ray[:, None, None], keep).float()


def train(args, teacher, teacher_sha, lists, rays):
    dtype = torch.bfloat16
    guide_version = teacher["guide_version"] if args.with_guide else None
    tok, target, scene_ids, views, guides = training_data(
        lists, rays, args.enc, args.cache, teacher["vae_sha"], guide_version)
    model = build(teacher, dtype, args.grad_ckpt).train()
    params = [p for name, p in model.trainable() if ".patch_embedding.extra." not in name]
    # Keep the teacher's guide projection fixed during the camera-adapter comparison.
    model.tf.patch_embedding.extra.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr)
    ckpt = args.out / "ckpt.pt"
    recipe = {"teacher_sha": teacher_sha, "lr": args.lr, "seed": args.seed,
              "batch": args.batch, "micro": args.micro, "grad_ckpt": args.grad_ckpt, "with_guide": args.with_guide,
              "lists_sha": WC.file_sha(args.lists), "rays_sha": WC.file_sha(args.rays),
              "source": [str(args.enc.resolve()), str(args.cache.resolve())],
              "code_sha": WC.code_sha(__file__, "mrv/wan_cond.py", "mrv/wan_plan.py")}
    start = 0
    if ckpt.exists():
        if not args.resume:
            raise ValueError(f"{ckpt} exists. Use --resume or a new output directory.")
        previous = read(ckpt)
        if previous["recipe"] != recipe:
            raise ValueError("Still-run recipe changed on resume")
        model.load_trainable(previous["trainable"])
        opt.load_state_dict(previous["optim"])
        start = previous["step"]
    elif args.resume:
        raise ValueError(f"Missing resume checkpoint: {ckpt}")
    if args.steps < start:
        raise ValueError("Requested final step is before the saved step")

    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    elapsed = time.monotonic()
    completed = start
    saved = start
    print(f"WAN_STILL_TRAIN teacher={teacher['step']} start={start} batch={args.batch} "
          f"micro={args.micro} guide={args.with_guide}", flush=True)
    for step in range(start, args.steps):
        if stop:
            break
        gen = torch.Generator().manual_seed(args.seed + step)
        draw = torch.randint(len(tok), (args.batch,), generator=gen)
        key = target[draw].cuda().float()
        cam = tok[draw].cuda()
        ray = views[scene_ids[draw]].cuda()
        extra = guides[draw].cuda().float() if guides is not None else None
        noise = torch.randn(key.shape, generator=gen).cuda()
        sig = WC.sigma_shift(torch.rand(args.batch, generator=gen), teacher["cfg"]["shift"]).clamp_min(1e-4).cuda()
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda")
        for lo in range(0, args.batch, args.micro):
            sl = slice(lo, lo + args.micro)
            weight = sig[sl, None, None, None, None]
            noisy = key[sl].lerp(noise[sl], weight)
            guide = extra[sl] if extra is not None else None
            estimate = velocity(model, dtype, noisy, sig[sl] * 1000, cam[sl], ray[sl], guide)
            loss = (estimate - (noise[sl] - key[sl])).square().mean() * (args.micro / args.batch)
            loss.backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        completed = step + 1
        if completed == start + 1 or completed % 20 == 0:
            print(json.dumps({"update": completed, "loss": loss_sum.item(), "grad": grad_norm.item(),
                              "seconds_per_update": (time.monotonic() - elapsed) / (completed - start),
                              "peak_gb": torch.cuda.max_memory_allocated() / 1e9}), flush=True)
        if completed % args.save_every == 0 or completed == args.steps:
            save({"kind": "wan_still", "recipe": recipe, "step": completed,
                  "trainable": model.trainable_state(), "optim": opt.state_dict()}, ckpt)
            os.link(ckpt, args.out / f"ckpt_{completed}.pt")
            saved = completed
            print(f"WAN_STILL_SAVED {completed}", flush=True)
    if completed != saved:
        save({"kind": "wan_still", "recipe": recipe, "step": completed,
              "trainable": model.trainable_state(), "optim": opt.state_dict()}, ckpt)
        print(f"WAN_STILL_SAVED {completed}", flush=True)
    print(f"WAN_STILL_DONE {completed} signal={stop}", flush=True)


def eval_guide(vae, scene, data, positions, guide_version):
    path = Path(f"data/guides_v1/{scene}.pt")
    guide = read(path)
    WC.check_guide(str(path), guide, json.loads(path.with_suffix(".json").read_text()),
                   data["ticks"].tolist(), data["hard"].tolist(), scene, guide_version)
    batches = []
    # The FP32 VAE encodes each guide separately to fit the same GPU as the still evaluation.
    for i in positions.tolist():
        rgb = guide["rgb"][i:i + 1].cuda().float().div(127.5).sub(1).unsqueeze(2)
        shares = WC.src_lowres(guide["src"][i:i + 1])
        batches.append(guide_channels(WC.wan_encode(vae, rgb), shares).cpu())
    return torch.cat(batches), WC.file_sha(path)


@torch.no_grad()
def evaluate(args, teacher, teacher_sha, lists, rays):
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler

    dtype = torch.float16
    model = build(teacher, dtype).eval()
    ckpt = read(args.checkpoint)
    if ckpt["kind"] != "wan_still" or ckpt["recipe"]["teacher_sha"] != teacher_sha:
        raise ValueError("The still checkpoint belongs to another teacher")
    model.tf.patch_embedding.extra.requires_grad_(False)
    model.load_trainable(ckpt["trainable"])
    cfg = teacher["cfg"]
    vae = AutoencoderKLWan.from_pretrained(cfg["wan"], subfolder="vae", torch_dtype=torch.float32,
                                          local_files_only=True).cuda().eval()
    if WC.vae_sha(vae) != teacher["vae_sha"]:
        raise ValueError("Wan VAE differs from the teacher")
    scenes = WP.check_split_membership(args.drives.read_text().split(), lists, allowed=("dev",))
    snapshot_sha = WC.file_sha(args.checkpoint)
    with_guide = ckpt["recipe"].get("with_guide", False)
    for scene in scenes:
        data = read(args.enc / f"{scene}.pt")
        idx = torch.where(data["ok"] & ~data["hard"] & (data["ticks"] % 5 == 0))[0]
        ticks = data["ticks"][idx]
        ray = rays[scene].cuda()
        guides, guide_sha = (eval_guide(vae, scene, data, idx, teacher["guide_version"])
                             if with_guide else (None, None))
        for seed in (0, 1):
            frames = []
            for i, block in enumerate(idx.split(args.batch)):
                camera = data["tokens"][block].cuda()
                start = i * args.batch
                extra = guides[start:start + len(block)].cuda() if guides is not None else None
                noise = []
                for tick in data["ticks"][block].tolist():
                    gen = torch.Generator().manual_seed(zlib.crc32(f"{scene}|{seed}|{tick}|still".encode()))
                    noise.append(torch.randn(16, 1, 32, 64, generator=gen))
                z = torch.stack(noise).cuda()
                sch = UniPCMultistepScheduler(
                    num_train_timesteps=1000, prediction_type="flow_prediction", use_flow_sigmas=True,
                    flow_shift=cfg["shift"], solver_order=2, predict_x0=True, solver_type="bh2",
                    lower_order_final=True, final_sigmas_type="zero", timestep_spacing="linspace")
                sch.set_timesteps(30, device="cuda")
                for t in sch.timesteps:
                    v = velocity(model, dtype, z, t.expand(len(block)).float(), camera,
                                 ray.expand(len(block), -1, -1, -1), extra)
                    z = sch.step(v, t, z, return_dict=False)[0]
                x = WC.wan_decode(vae, z)[:, :, 0]
                frames.append(((x + 1) * 127.5).round().byte().cpu())
            rgb = torch.cat(frames)
            save({"ticks": ticks, "src_ticks": ticks, "ok": torch.ones_like(ticks, dtype=torch.bool),
                  "hard": torch.zeros_like(ticks, dtype=torch.bool), "restart": torch.ones_like(ticks, dtype=torch.bool),
                  "rgb": rgb, "rgb_sha": hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
                  "method": "wan_still_dino_guide" if with_guide else "wan_still_dino",
                  "s": -1.0, "seed": seed, "swap_from": -1, "guide_sha256": guide_sha,
                  "snapshot": str(args.checkpoint), "snapshot_step": ckpt["step"],
                  "ckpt_sha256": snapshot_sha, "teacher_sha256": teacher_sha},
                 args.out / f"{scene}_s{seed}.pt")
            print(f"WAN_STILL_RENDER {scene} seed={seed} {len(ticks)} placement frames", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "eval"))
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lists", type=Path, default=Path("data/temporal_lists.json"))
    p.add_argument("--enc", type=Path, default=Path("data/enc_tpv10"))
    p.add_argument("--cache", type=Path, default=Path("data/wan_cache_v1"))
    p.add_argument("--rays", type=Path, default=Path("data/calib_rays.pt"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--with-guide", action="store_true", help="Train with the teacher's camera-only depth guide")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--drives", type=Path)
    args = p.parse_args()
    if min(args.batch, args.micro, args.steps, args.save_every) <= 0 or args.batch % args.micro:
        p.error("positive steps/save interval/batches required, with batch divisible by micro")
    if args.mode == "eval" and (args.checkpoint is None or args.drives is None):
        p.error("eval requires --checkpoint and --drives")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    # The pinned local teacher also contains legacy NumPy RNG state.
    teacher = torch.load(args.teacher, map_location="cpu", mmap=True, weights_only=False)
    if teacher.get("timing") or teacher["step"] < 1000:
        raise ValueError("Expected a trained S1 checkpoint")
    runner = train if args.mode == "train" else evaluate
    runner(args, teacher, WC.file_sha(args.teacher), json.loads(args.lists.read_text()), read(args.rays))


if __name__ == "__main__":
    main()
