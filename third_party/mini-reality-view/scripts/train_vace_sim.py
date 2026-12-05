"""Fit a VACE context LoRA on synchronized six-camera simulator clips."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACETransformer3DModel
from huggingface_hub import hf_hub_download
import numpy as np
from peft import LoraConfig
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel

from mrv.chase_wh import BASE_WH, CONTROL_MODES, control_mode_id, noise_shape, parse_wh, wh_tag
from mrv.guide import CAMS, CROP
from mrv.vace_windows import FRAMES, scene_windows
from mrv.wan_cond import sigma_shift, wan_decode, wan_encode
from vace_sixview_input import SixViewContext, encode_sim_tokens


BASE = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
VACE = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
BASE_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
TARGET_MODULES = (
    r"vace_blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2)|proj_out)"
)
STOP = False
SIXVIEW_FORMAT = "sim-sixview-v1"


def request_stop(*_):
    global STOP
    STOP = True


def stop_requested(args):
    return STOP or (args.stop_file is not None and args.stop_file.is_file())


def open_rgb(path, size):
    with Image.open(path) as image:
        return image.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def load_keys(root, scene, first, size):
    return np.stack([
        np.asarray(open_rgb(root / "keys" / scene / f"t{tick:04d}.jpg", size))
        for tick in range(first, first + FRAMES)
    ])


def load_window(root, scene, first, size, real_rows=None, converted=None, camera_scene=None):
    camera_dir = root / "cams" / (camera_scene or scene)
    width, height = size
    tile_width = width // 3
    tile_height = round(tile_width * 9 / 16)
    vertical_pad = (height - tile_height * 2) // 2
    grids = []
    for tick in range(first, first + FRAMES):
        stem = f"t{tick:04d}"
        grid = Image.new("RGB", size)
        if converted is not None:
            paths = [converted / f"{stem}_{name}.png" for name in CAMS]
        elif real_rows is not None:
            paths = [Path("data/nuscenes_full") / name for name in real_rows[tick]["files"]]
        else:
            paths = [camera_dir / f"{stem}_{name}.jpg" for name in CAMS]
        for view, path in enumerate(paths):
            tile = open_rgb(path, (tile_width, tile_height))
            grid.paste(tile, (view % 3 * tile_width, vertical_pad + view // 3 * tile_height))
        grids.append(np.asarray(grid))
    return np.stack(grids), load_keys(root, scene, first, size)


def as_video(images, device):
    return torch.from_numpy(images).to(device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)


def encode_source(vae, source, zero, device):
    source_latent = wan_encode(vae, as_video(source, device))
    # VACE source-video conditioning, with all pixels marked editable.
    mask_latent = torch.ones_like(source_latent[:, :1]).expand(-1, 64, -1, -1, -1)
    return torch.cat((zero, source_latent, mask_latent), dim=1)


def predict(model, latent, timestep, context, text):
    return model(
        hidden_states=latent.to(context.dtype), timestep=timestep,
        encoder_hidden_states=text, control_hidden_states=context, return_dict=False
    )[0].float()


def atomic_save(state, path):
    # Cache helpers and the fit can encode the same missing window.
    payload = NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
    staged = Path(payload.name)
    try:
        with payload:
            torch.save(state, payload)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def save_checkpoint(path, parameters, optimizer, step, identity, rng, generator):
    state = {
        "step": step, "identity": identity, "optimizer": optimizer.state_dict(),
        "rng": rng.getstate(), "generator": generator.get_state(),
        "lora": {name: p.detach().cpu() for name, p in parameters.items() if not name.startswith("camera_projection.")},
    }
    if identity.get("conditioning") == SIXVIEW_FORMAT:
        state["camera_projection"] = {
            name: p.detach().cpu() for name, p in parameters.items() if name.startswith("camera_projection.")
        }
    atomic_save(state, path)


@torch.no_grad()
def sample_rgb(model, vae, context, text, args):
    device = context.device
    scheduler = UniPCMultistepScheduler.from_pretrained(
        VACE, subfolder="scheduler", revision=args.revision, local_files_only=True
    )
    scheduler.set_timesteps(args.sample_steps, device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    shape = (1, 16, context.shape[2], context.shape[3], context.shape[4])
    noise = getattr(args, "noise", None)
    if noise is not None:
        # A saved starting noise: CUDA draws for the same seed differ by GPU type (SM count), and the render look
        # depends heavily on that draw. One fixed tensor makes renders identical across GPUs (Astra, 3 Dec).
        if tuple(noise.shape) != shape:
            raise ValueError(f"{args.noise_file}: noise shape {tuple(noise.shape)} != {shape}")
        latent = noise.to(device)
    else:
        latent = torch.randn(shape, device=device, generator=generator)
    with attention_context(args.sixview):
        for t in scheduler.timesteps:
            velocity = guided(model, latent, t, context, text, args)
            latent = scheduler.step(velocity, t, latent, return_dict=False)[0]
    rgb = wan_decode(vae, latent)[0].permute(1, 2, 3, 0)
    return (rgb.add(1).mul(127.5)).round().byte().cpu().numpy()


def guided(model, latent, t, context, text, args):
    velocity = predict(model, latent, t[None], context, text)
    negative = getattr(args, "text_neg", None)
    if negative is not None:
        # Classifier-free guidance on the text only; the same VACE control goes to both branches.
        unguided = predict(model, latent, t[None], context, negative)
        velocity = unguided + args.cfg * (velocity - unguided)
    if getattr(args, "text_region", False) and getattr(args, "text_zero", None) is not None:
        # Text sharpening only where the cameras saw the scene: in splat holes the prompt invents road markings, so
        # there keep the zero-text prediction. VACE mask channels 32: are 1 on holes; their mean per latent cell is the
        # hole fraction (3 Dec probe).
        base = predict(model, latent, t[None], context, args.text_zero)
        seen = 1 - context[:, 32:].float().mean(1, keepdim=True)
        velocity = base + seen * (velocity - base)
    return velocity


@torch.no_grad()
def sample_rgb_windows(model, vae, contexts, text, args):
    """Denoise overlapping 17-frame windows together so their seams vanish.

    Windows start every 8 frames. In the Wan VAE, latent slots 3:5 of window k (frames 9-16) are the same frames as
    slots 1:3 of window k+1, so those slots start from the same noise and get the averaged velocity at every step;
    they stay identical throughout. The stitched latent is decoded once for the whole drive.
    """
    device = contexts[0].device
    shape = (1, 16) + tuple(contexts[0].shape[2:])
    noise = getattr(args, "noise", None)
    if noise is None:
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed))
    if tuple(noise.shape) != shape:
        raise ValueError(f"noise shape {tuple(noise.shape)} != {shape}")
    latents, schedulers = [], []
    for k in range(len(contexts)):
        if k:
            # Fresh, fixed noise for this window's new frames; the overlap reuses the previous window's draw.
            z = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed * 100003 + k)).to(device)
            z[:, :, 1:3] = latents[k - 1][:, :, 3:5]
        else:
            z = noise.to(device).clone()
        latents.append(z)
        scheduler = UniPCMultistepScheduler.from_pretrained(
            VACE, subfolder="scheduler", revision=args.revision, local_files_only=True)
        scheduler.set_timesteps(args.sample_steps, device=device)
        schedulers.append(scheduler)
    with attention_context(args.sixview):
        for t in schedulers[0].timesteps:
            if STOP:
                return None
            velocities = [guided(model, z, t, c, text, args) for z, c in zip(latents, contexts)]
            for k in range(1, len(velocities)):
                shared = (velocities[k - 1][:, :, 3:5] + velocities[k][:, :, 1:3]) / 2
                velocities[k - 1][:, :, 3:5] = shared
                velocities[k][:, :, 1:3] = shared
            latents = [s.step(v, t, z, return_dict=False)[0] for s, v, z in zip(schedulers, velocities, latents)]
    # The shared slots are identical, so stitch one latent for the whole drive and decode it once (Neon): every frame
    # gets continuous causal-VAE history, and no window's solo first slot or double decode reaches the pixels.
    stitched = torch.cat([latents[0]] + [z[:, :, 3:5] for z in latents[1:]], dim=2)
    rgb = wan_decode(vae, stitched)[0].permute(1, 2, 3, 0)
    if rgb.shape[0] != 8 * (len(contexts) - 1) + FRAMES:
        raise ValueError(f"Stitched decode gave {rgb.shape[0]} frames")
    return (rgb.add(1).mul(127.5)).round().clamp(0, 255).byte().cpu().numpy()


def render(model, vae, source, keys, context, text, real_rows, args):
    rgb = sample_rgb(model, vae, context, text, args)
    args.out.mkdir(parents=True, exist_ok=True)
    ticks = list(range(args.first, args.first + FRAMES))
    ok = [real_rows[tick]["ok"] for tick in ticks]
    atomic_save({
        "rgb": torch.from_numpy(rgb[:, CROP:].copy()).permute(0, 3, 1, 2).contiguous(),
        "ticks": torch.tensor(ticks), "ok": torch.tensor(ok), "hard": torch.zeros(FRAMES, dtype=torch.bool),
        "restart": torch.arange(FRAMES).eq(0),
        "method": "vace-sixview" if args.sixview else f"vace-{args.input}",
        "camera_scene": args.camera_scene,
        "revision": args.revision, "checkpoint_sha256": args.checkpoint_sha256,
        "sample_steps": args.sample_steps, "precision": str(context.dtype),
    }, args.out / f"{args.scene}_s{args.seed}.pt")
    source_label = {"game": "Six game cameras", "real": "Six real cameras",
                    "converted": "Six learned game-style views",
                    "game-swapped": f"Six game cameras from {args.camera_scene}"}[args.input]
    stills = args.out / (f"{args.scene}-frames-s{args.seed}" if args.sixview else f"frames-s{args.seed}")
    stills.mkdir(exist_ok=True)
    for index, (generated, target, grid) in enumerate(zip(rgb, keys, source, strict=True)):
        stem = f"t{args.first + index:04d}"
        Image.fromarray(generated).save(stills / f"{stem}.png")
        width, height = args.size
        sheet = Image.new("RGB", (width * 3, height + 24), "#151c23")
        draw = ImageDraw.Draw(sheet)
        for col, (label, pixels) in enumerate(zip(
            (source_label, "VACE chase", "Game reference"), (grid, generated, target), strict=True
        )):
            draw.text((col * width + 8, 5), label, fill="white")
            sheet.paste(Image.fromarray(pixels), (col * width, 24))
        sheet.save(stills / f"{stem}_compare.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "render", "mix-preview", "self-test"])
    parser.add_argument("--data", type=Path, default=Path("data/sim_vace_nov30"))
    parser.add_argument("--train-archive", type=Path, help="Stage a verified training export on the compute node")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--revision", help="Immutable VACE snapshot revision")
    conditioning = parser.add_mutually_exclusive_group()
    conditioning.add_argument("--sixview", action="store_true", help="Condition on six native-resolution sim streams")
    conditioning.add_argument("--aligned-sim", type=Path, help="Sim export with TPV-aligned RGB and coverage")
    parser.add_argument("--aligned-windows", type=Path, help="Verified dense aligned training windows")
    parser.add_argument("--real-train", type=Path, help="Verified DrivingForward training controls for equal real/sim mixing")
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize mixed LoRA weights with a fresh optimizer")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=0, help="Linear learning-rate warmup steps")
    parser.add_argument("--grad-accum", type=int, default=1, help="Examples per domain per optimizer step")
    parser.add_argument("--photo-cache", type=Path,
                        help="Real-photo pairs encoded by realook_encode.py (x0, context, moving-object weight)")
    parser.add_argument("--bind-cache-content", action="store_true",
                        help="Bind checkpoints (and resume) to the SHA-256 of every --photo-cache file's bytes")
    parser.add_argument("--stream-photo-cache", action="store_true",
                        help="Validate the photo cache at startup and load only the examples drawn during training")
    parser.add_argument("--ffgs-control", type=Path, help="Render the five dev drives with full FF-GS TPV controls")
    parser.add_argument("--aligned-swap", action="store_true", help="Also render each sim dev clip with the other's control")
    parser.add_argument("--preview-steps", type=int, nargs="+", default=[], help="Also preview these saved updates")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--preview-part", help="Render just one real drive or sim, without scoring")
    parser.add_argument("--preview-cache", type=Path, help="Cache encoded preview controls")
    transformer_io = parser.add_mutually_exclusive_group()
    transformer_io.add_argument("--stage-transformer", action="store_true",
                                help="Copy and verify the pinned transformer on compute-node tmpfs")
    transformer_io.add_argument("--verify-transformer", action="store_true",
                                help="Hash the pinned transformer in place before loading")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--preview-after-fit", type=Path, help="Render a native-game dev preview in the fit job")
    parser.add_argument("--skip-previews", action="store_true", help="Save checkpoints without running fit previews")
    parser.add_argument("--ddp", action="store_true", help="Run mixed training under single-node torchrun")
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--scene", default="scene-0468")
    parser.add_argument("--first", type=int, default=22)
    parser.add_argument("--input", choices=["game", "real", "converted", "matched"], default="game")
    parser.add_argument("--converted", type=Path)
    parser.add_argument("--swap-scene", help="Render matched and wrong-scene game cameras with the same noise")
    parser.add_argument("--sample_steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text-embeds", type=Path, help="Render: cached umT5 prompt embedding (realook_text.py)")
    parser.add_argument("--neg-embeds", type=Path, help="Render: cached negative-prompt embedding for --cfg")
    parser.add_argument("--cfg", type=float, default=1.0, help="Render: text guidance scale (1 = off)")
    parser.add_argument("--text-region", action="store_true", help="Render: apply the text only where splats saw the scene")
    parser.add_argument("--blend-windows", action="store_true",
                        help="Real renders: denoise overlapping windows together and cross-fade (no seams)")
    parser.add_argument("--noise-file", type=Path,
                        help="Render from this saved starting noise instead of a per-GPU seeded draw (same look on any GPU)")
    parser.add_argument("--seeds", type=int, nargs="+", help="Render multiple seeds with one GPU model load")
    parser.add_argument("--render-wh", type=parse_wh, default=BASE_WH, metavar="WxH",
                        help="Real renders: VACE size, e.g. 832x480 (same checkpoint; noise file must match)")
    parser.add_argument("--control-mode", choices=CONTROL_MODES, default="native",
                        help="Real renders: native = control rendered at --render-wh; upscaled512 = the 512x288 control "
                             "letterboxed into the --render-wh camera")
    parser.add_argument("--train-wh", type=parse_wh, default=BASE_WH, metavar="WxH",
                        help="Photo-cache training size, e.g. 832x480 (cache latents must be [.., H/8, W/8]); "
                             "--init-checkpoint may come from a 512x288 fit (the LoRA is resolution-agnostic)")
    parser.add_argument("--camera-only-control", dest="camera_only", action="store_true",
                        help="Real renders: refuse DrivingForward controls not exported fixed_rig_camera_only "
                             "(always on for --render-wh / --control-mode other than the 512x288 default)")
    args = parser.parse_args()
    if args.camera_only and (args.mode != "render" or not args.ffgs_control):
        parser.error("--camera-only-control is for --ffgs-control real renders")
    if args.render_wh != BASE_WH or args.control_mode != "native":
        if args.mode != "render" or not args.ffgs_control:
            parser.error("--render-wh / --control-mode are for --ffgs-control real renders")
        try:
            control_mode_id(args.control_mode, args.render_wh)
        except ValueError as error:
            parser.error(str(error))
    if args.train_wh != BASE_WH and (args.mode != "train" or not args.photo_cache):
        parser.error("--train-wh is for --photo-cache training")
    if args.text_region and not args.text_embeds:
        parser.error("--text-region needs --text-embeds")
    if args.text_region and (not args.ffgs_control or os.environ.get("MRV_REPAINT") == "1"):
        parser.error("--text-region needs keep-mode real renders (--ffgs-control, MRV_REPAINT unset): "
                     "only they carry the splat coverage mask")
    if args.text_embeds and args.mode == "render" and args.aligned_sim and not args.ffgs_control:
        parser.error("text guidance is only wired for --ffgs-control real renders (aligned-sim reuse ignores it)")
    if (args.cfg > 1) != bool(args.neg_embeds) or (args.neg_embeds and not args.text_embeds):
        parser.error("--cfg > 1 needs both --text-embeds and --neg-embeds (and --neg-embeds needs --cfg > 1)")
    if args.mode == "self-test":
        self_test()
        return
    if args.out is None or not args.revision:
        parser.error("train and render require --out and --revision")
    if args.sixview and (args.input != "game" or args.swap_scene):
        parser.error("--sixview uses native game cameras from the requested scene")
    if args.sixview and args.mode == "render" and not args.checkpoint:
        parser.error("--sixview render requires a trained checkpoint")
    if args.aligned_sim and (args.input != "game" or args.swap_scene or args.seeds or
                             (args.mode == "render" and not args.checkpoint)):
        parser.error("--aligned-sim uses the TPV controls and requires a checkpoint for rendering")
    if (args.ffgs_control or args.aligned_swap) and (not args.aligned_sim or args.mode != "render"):
        parser.error("Real controls and aligned swaps require --aligned-sim in render mode")
    if args.ffgs_control and args.aligned_swap:
        parser.error("Choose either a real rollout or a held-out sim swap")
    if args.preview_steps and (not args.preview_after_fit or args.save_every <= 0 or any(
        step <= 0 or step % args.save_every or step > args.steps for step in args.preview_steps
    )):
        parser.error("--preview-steps requires --preview-after-fit and saved checkpoint steps")
    if args.swap_scene and (args.mode != "render" or args.input != "game" or not args.checkpoint):
        parser.error("--swap-scene requires a checkpoint and game render mode")
    if (args.converted is not None) != (args.input in ("converted", "matched")):
        parser.error("--converted is required with --input converted or matched")
    if args.mode == "train" and (args.input != "game" or args.save_every <= 0 or args.seeds):
        parser.error("training requires game inputs, a positive checkpoint interval, and a single seed")
    if args.mode == "train" and not args.checkpoint and any(args.out.glob("checkpoint-*.pt")):
        parser.error("training output already has checkpoints; pass --checkpoint or choose a new directory")
    if args.train_archive and args.mode != "train":
        parser.error("--train-archive is only for the training split")
    if args.preview_after_fit and args.mode != "train":
        parser.error("--preview-after-fit is only valid for training")
    if args.aligned_windows and (not args.aligned_sim or args.mode != "train" or args.train_archive):
        parser.error("--aligned-windows requires aligned training with no staged archive")
    if args.photo_cache and (args.mode != "train" or not args.aligned_sim or
                             args.real_train or args.aligned_windows or args.ddp):
        parser.error("--photo-cache trains alone (pass --aligned-sim for the format; --init-checkpoint optional)")
    if args.bind_cache_content and not args.photo_cache:
        parser.error("--bind-cache-content needs --photo-cache")
    if args.stream_photo_cache and not args.photo_cache:
        parser.error("--stream-photo-cache needs --photo-cache")
    if not args.photo_cache and bool(args.real_train) != bool(args.init_checkpoint):
        parser.error("Mixed training requires --real-train and --init-checkpoint together")
    if args.real_train and (not args.aligned_windows or
                            (not args.skip_previews and (not args.preview_after_fit or not args.preview_steps))):
        parser.error("Mixed training requires verified aligned windows and either scheduled previews or --skip-previews")
    if args.mode == "mix-preview" and (not args.aligned_sim or not args.checkpoint):
        parser.error("mix-preview requires --aligned-sim and --checkpoint")
    if args.preview_part or args.preview_cache:
        from ffgs_chase import DRIVES

        if args.mode != "mix-preview" or args.preview_part not in (*DRIVES, "sim"):
            parser.error("A preview part must be one mixed-fit dev drive or sim")
    if args.skip_previews and args.mode != "train":
        parser.error("--skip-previews is only valid for training")
    if args.ddp and (args.mode != "train" or not args.real_train or not args.skip_previews or
                     int(os.environ.get("LOCAL_WORLD_SIZE", 1)) < 2 or
                     os.environ.get("LOCAL_WORLD_SIZE") != os.environ.get("WORLD_SIZE")):
        parser.error("--ddp requires single-node torchrun with mixed training and --skip-previews")
    stop_file = os.environ.get("MRV_VACE_STOP_FILE") if args.ddp else None
    args.stop_file = Path(stop_file) if stop_file else None
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    args.dev_data = args.data
    if args.aligned_windows:
        args.data = args.aligned_sim / "train"
    args.archive_sha256 = None
    if args.train_archive:
        if args.sixview or args.aligned_sim:
            with args.train_archive.open("rb") as payload:
                args.archive_sha256 = hashlib.file_digest(payload, "sha256").hexdigest()
        with TemporaryDirectory(prefix="mrv-vace-", dir="/dev/shm") as scratch:
            subprocess.run(["tar", "-xf", str(args.train_archive), "-C", scratch], check=True)
            args.data = Path(scratch)
            print("Staged the training images on the compute node", flush=True)
            if not STOP:
                run(args)
    else:
        run(args)
    if STOP and args.mode != "train":
        # A cooperative stop leaves drives unrendered: never let a pre-timeout signal look like success.
        raise SystemExit("STOPPED before finishing: rerun to resume")


def attention_context(sixview):
    # A dense 2,880 × 13,441 attention matrix per head is too large for the fit.
    if sixview:
        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    return nullcontext()


def load_codec(device, dtype, *, disable_mmap=False):
    return AutoencoderKLWan.from_pretrained(
        BASE, subfolder="vae", revision=BASE_REVISION, torch_dtype=dtype, local_files_only=True,
        disable_mmap=disable_mmap,
    ).to(device).eval()


def zero_latent(vae, device, size):
    return wan_encode(vae, torch.zeros((1, 3, FRAMES, size[1], size[0]), device=device))


def load_nusc():
    from nuscenes.nuscenes import NuScenes
    return NuScenes("v1.0-trainval", "data/nuscenes_full", verbose=False)


def blank_context(size, text):
    width, height = size
    return text.new_zeros(1, 96, (FRAMES + 3) // 4, height // 8, width // 8)


def encode_training(args, windows, identity, vae, dtype, device, sim_targets=None):
    if not (args.sixview or args.aligned_sim):
        zero = zero_latent(vae, device, args.size)
        cached = []
        for scene, first in windows:
            if STOP:
                break
            source, keys = load_window(args.data, scene, first, args.size)
            pair = (wan_encode(vae, as_video(keys, device)), encode_source(vae, source, zero, device))
            cached.append(tuple(t.cpu().to(dtype) for t in pair))
        return cached

    cache_id = hashlib.sha256(json.dumps([identity, str(dtype)], sort_keys=True).encode()).hexdigest()
    cache = args.out / "cache" / cache_id
    if args.real_train:
        cache /= "sim" if sim_targets is None else "real"
    cache.mkdir(parents=True, exist_ok=True)
    nusc = None
    cached = []
    encoded = 0
    if args.aligned_sim:
        from vace_aligned import encode_context, sim_inputs, train_real_inputs
    condition_shape = (1, 96, 5, 36, 64) if args.aligned_sim else (13_440, 80)
    for index, (scene, first) in enumerate(windows, 1):
        if stop_requested(args):
            break
        path = cache / f"{scene}-{first:04d}.pt"
        if args.ddp and path.is_file():
            cached.append(path)
            continue
        if path.is_file():
            pair = torch.load(path, map_location="cpu", weights_only=True)
        else:
            if nusc is None and args.sixview:
                nusc = load_nusc()
            if sim_targets is None:
                keys = load_keys(args.data, scene, first, args.size)
                target = wan_encode(vae, as_video(keys, device)).cpu().to(dtype)
            else:
                sim_pair = sim_targets[index - 1]
                if args.ddp:
                    sim_pair = torch.load(sim_pair, map_location="cpu", weights_only=True, mmap=True)
                target = sim_pair[0]
            ticks = range(first, first + FRAMES)
            if sim_targets is not None:
                condition = encode_context(vae, *train_real_inputs(args.real_train, scene, ticks)).cpu().to(dtype)
            elif args.aligned_sim:
                condition = encode_context(vae, *sim_inputs(args.aligned_sim / "train", scene, ticks)).cpu().to(dtype)
            else:
                condition = encode_sim_tokens(vae, args.data, nusc, scene, ticks).to(dtype)
            pair = (target, condition)
            atomic_save(pair, path)
            encoded += 1
            if encoded == 1 or index % (100 if args.real_train else 10) == 0:
                print(f"Camera/target cache {index}/{len(windows)}", flush=True)
        if pair[0].shape != (1, 16, 5, 36, 64) or pair[1].shape != condition_shape:
            raise ValueError(f"Invalid camera/target cache: {path}")
        cached.append(path if args.ddp else pair)
    print(f"Camera/target cache {len(cached)}/{len(windows)} ({encoded} encoded, {len(cached)-encoded} reused)",
          flush=True)
    return cached


def build_training_cache(args, windows, identity, vae, dtype, device):
    cached = encode_training(args, windows, identity, vae, dtype, device)
    real_cached = None
    if args.real_train and not stop_requested(args):
        real_cached = encode_training(args, windows, identity, vae, dtype, device, sim_targets=cached)
        if not stop_requested(args) and len(real_cached) != len(cached):
            raise ValueError("Expected one real control window per sim window")
    return cached, real_cached


def cached_transformer_files(revision):
    index = Path(hf_hub_download(
        VACE, filename="transformer/diffusion_pytorch_model.safetensors.index.json",
        revision=revision, local_files_only=True,
    ))
    weight_map = json.loads(index.read_text())["weight_map"]
    files = [index, index.with_name("config.json")]
    files.extend(index.with_name(name) for name in sorted(set(weight_map.values())))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing VACE snapshot file: {path}")
    return files


def verify_shard(path, cached_path):
    if path.suffix == ".safetensors":
        with path.open("rb") as payload:
            if hashlib.file_digest(payload, "sha256").hexdigest() != cached_path.resolve().name:
                raise RuntimeError(f"VACE shard digest mismatch: {path.name}")


def load_transformer(revision, dtype, files=None, *, stage=True, disable_mmap=False):
    if files is None:
        return WanVACETransformer3DModel.from_pretrained(
            VACE, subfolder="transformer", revision=revision, torch_dtype=dtype, local_files_only=True,
            disable_mmap=disable_mmap,
        )
    if not stage:
        for path in files:
            verify_shard(path, path)
        print(f"Loading verified cached VACE transformer at revision {revision}", flush=True)
        return WanVACETransformer3DModel.from_pretrained(files[0].parent, torch_dtype=dtype, local_files_only=True)
    with TemporaryDirectory(prefix="mrv-vace-transformer-", dir="/dev/shm") as temporary:
        target = Path(temporary)
        if sum(path.stat().st_size for path in files) > shutil.disk_usage(target).free:
            raise RuntimeError("Insufficient compute-node tmpfs for the VACE transformer")
        for path in files:
            print(f"Staging transformer file {path.name} ({path.stat().st_size:,} bytes)", flush=True)
            local = target / path.name
            subprocess.run(["timeout", "-k", "15s", "12m", "cp", "-L", str(path), str(local)], check=True)
            verify_shard(local, path)
        print(f"Loading verified node-local VACE transformer at revision {revision}", flush=True)
        return WanVACETransformer3DModel.from_pretrained(target, torch_dtype=dtype, local_files_only=True)


def record_render_peak(out, peak):
    """Write peak_memory.json only when this run sampled frames; a run that reused every drive keeps the record."""
    if not peak["rendered_frames"]:
        print("RENDER_PEAK_KEPT nothing sampled (reused render); peak_memory.json left as it was", flush=True)
        return False
    staged = out / "peak_memory.json.partial"
    staged.write_text(json.dumps(peak, indent=2) + "\n")
    staged.replace(out / "peak_memory.json")
    return True


@torch.no_grad()
def render_aligned(args, model, vae, text, dev):
    from vace_aligned import SCENES, preview_context, render_real, sim_inputs, sim_panels

    model.eval()

    def sample(context):
        return sample_rgb(model, vae, context, text, args)

    args.sample_windows = lambda contexts: sample_rgb_windows(model, vae, contexts, text, args)

    if args.ffgs_control:
        return render_real(args, vae, sample, atomic_save, lambda: STOP)
    if not set(SCENES) <= set(dev):
        raise ValueError("Aligned sim evaluation requires both fixed development scenes")
    if args.first != 22 or args.seed != 0:
        raise ValueError("Aligned sim comparison uses ticks 22–38, seed 0")
    root = Path("runs/vace_aligned/sim/dev") if args.aligned_windows else args.aligned_sim / "dev"
    ticks = list(range(args.first, args.first + FRAMES))
    manifest = json.loads(Path("data/temporal_manifest.json").read_text())
    for index, scene in enumerate(SCENES):
        keys = load_keys(args.dev_data, scene, args.first, args.size)
        rows = {row["tick"]: row for row in manifest[scene]}
        for arm, camera_scene in (("aligned", scene), ("wrong", SCENES[1 - index])):
            if STOP:
                return
            if arm == "wrong" and not args.aligned_swap:
                continue
            out = args.out / arm
            path = out / f"{scene}_s0.pt"
            if path.exists():
                previous = torch.load(path, map_location="cpu", weights_only=True)
                if (previous["checkpoint_sha256"], previous["camera_scene"]) != (args.checkpoint_sha256, camera_scene):
                    raise ValueError(f"{path}: checkpoint or control scene changed")
                continue
            rgb, coverage = sim_inputs(root, camera_scene, ticks)
            result = sample(preview_context(args, vae, rgb, coverage, f"sim-{camera_scene}"))
            sim_panels(root, camera_scene, scene, ticks, keys, rgb, coverage, result, out / "panels" / scene)
            atomic_save({
                "rgb": torch.from_numpy(result[:, CROP:].copy()).permute(0, 3, 1, 2).contiguous(),
                "ticks": torch.tensor(ticks), "ok": torch.tensor([rows[tick]["ok"] for tick in ticks]),
                "hard": torch.zeros(FRAMES, dtype=torch.bool), "restart": torch.arange(FRAMES).eq(0),
                "method": f"vace-aligned-{arm}", "camera_scene": camera_scene,
                "revision": args.revision, "checkpoint_sha256": args.checkpoint_sha256,
                "sample_steps": args.sample_steps, "precision": str(text.dtype),
            }, path)
            print(f"Rendered {scene} with {arm} control {camera_scene}", flush=True)


@torch.no_grad()
def render_development(args, model, vae, zero, text, dev, projection=None, nusc=None):
    if args.scene not in dev:
        raise ValueError("This renderer reads only the development split")
    if args.swap_scene and (args.swap_scene not in dev or args.swap_scene == args.scene):
        raise ValueError("Choose a different development scene for the swapped cameras")
    rows = json.loads(Path("data/temporal_manifest.json").read_text())[args.scene]
    real_rows = {row["tick"]: row for row in rows}
    model.eval()
    sources = ("game", "converted", "real") if args.input == "matched" else (args.input,)
    if args.swap_scene:
        sources = ("game", "game-swapped")
    for variant in sources:
        camera_scene = args.swap_scene if variant == "game-swapped" else args.scene
        source, keys = load_window(
            args.dev_data, args.scene, args.first, args.size,
            real_rows=real_rows if variant == "real" else None,
            converted=args.converted if variant == "converted" else None,
            camera_scene=camera_scene,
        )
        if projection is None:
            context = encode_source(vae, source, zero, text.device).to(text.dtype)
            conditioned_text = text
        else:
            ticks = range(args.first, args.first + FRAMES)
            tokens = encode_sim_tokens(vae, args.dev_data, nusc, args.scene, ticks)
            context = blank_context(args.size, text)
            conditioned_text = projection(text, tokens.to(text.dtype))
        for seed in args.seeds or [args.seed]:
            if STOP:
                return
            out = args.out / variant if len(sources) > 1 else args.out
            settings = argparse.Namespace(**{
                **vars(args), "input": variant, "seed": seed, "out": out, "camera_scene": camera_scene,
            })
            render(model, vae, source, keys, context, conditioned_text, real_rows, settings)
            print(f"Rendered {args.scene} {variant} seed {seed}", flush=True)


def run(args):
    if not args.ddp:
        run_on_device(args, torch.device("cuda"), rank=0)
        return
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    # Other ranks wait while rank zero finishes any missing latent cache entries.
    dist.init_process_group("nccl", timeout=timedelta(hours=6))
    try:
        run_on_device(args, device, dist.get_rank())
    finally:
        dist.destroy_process_group()


def read_photo_example(path, size, payload, expected_sha256=None):
    if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"{path}: photo cache contents changed during training")
    item = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    latent = (5, size[1] // 8, size[0] // 8)
    if (tuple(item["x0"].shape) != (1, 16, *latent) or tuple(item["context"].shape) != (1, 96, *latent)
            or tuple(item["weight"].shape) != (1, 1, *latent)):
        raise ValueError(f"{path.name}: latents {tuple(item['x0'].shape)} do not fit {wh_tag(size)} training")
    return item["x0"], item["context"], item["weight"]


def prepare_photo_cache(files, size, stream, bind_content):
    cached, hashes = [], {}
    content = hashlib.sha256()
    for path in files:
        payload = path.read_bytes()
        if bind_content:
            digest = hashlib.sha256(payload).hexdigest()
            hashes[path] = digest
            content.update(f"{path.name}\t{digest}\n".encode())
        example = read_photo_example(path, size, payload)
        cached.append(path if stream else example)
        del payload, example
    return cached, hashes, content.hexdigest()


def run_on_device(args, device, rank):
    stop_signal = torch.zeros((), device=device, dtype=torch.int32) if args.ddp else None

    def training_stopped():
        if stop_signal is None:
            return STOP
        stop_signal.fill_(stop_requested(args))
        dist.all_reduce(stop_signal, op=dist.ReduceOp.MAX)
        return bool(stop_signal.item())

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    size = tuple(getattr(args, "train_wh", BASE_WH))  # 512x288 unless a photo-cache fit asks for another size
    args.size = size
    args.out.mkdir(parents=True, exist_ok=True)
    partitions = json.loads(Path("data/temporal_lists.json").read_text())
    identity = {"revision": args.revision, "base": BASE_REVISION, "size": size, "frames": FRAMES}
    if size != BASE_WH:
        identity["init_size"] = BASE_WH  # warm start from a 512x288 fit; checked below
    if args.sixview:
        identity["conditioning"] = SIXVIEW_FORMAT
    if args.aligned_sim:
        from vace_aligned import FORMAT
        identity["conditioning"] = FORMAT
    checkpoint = None
    init = None
    args.checkpoint_sha256 = None
    args.noise = args.noise_sha256 = None
    if getattr(args, "noise_file", None):
        payload = args.noise_file.read_bytes()
        args.noise_sha256 = hashlib.sha256(payload).hexdigest()
        args.noise = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True).float()
        if not torch.isfinite(args.noise).all():
            raise ValueError(f"{args.noise_file}: non-finite noise")
        if args.mode == "render" and args.ffgs_control and tuple(args.noise.shape) != noise_shape(args.render_wh, FRAMES):
            # Fail before loading models: a 512x288 noise never silently drives an 832x480 render, or vice versa.
            raise ValueError(f"{args.noise_file}: noise shape {tuple(args.noise.shape)} does not fit "
                             f"{wh_tag(args.render_wh)} renders (needs {noise_shape(args.render_wh, FRAMES)})")
    if args.checkpoint:
        with io.BytesIO(args.checkpoint.read_bytes()) as payload:
            args.checkpoint_sha256 = hashlib.sha256(payload.getbuffer()).hexdigest()
            checkpoint = torch.load(payload, map_location="cpu", weights_only=True)
    if args.init_checkpoint:
        payload = args.init_checkpoint.read_bytes()
        identity["init_sha256"] = hashlib.sha256(payload).hexdigest()
        if checkpoint is None:
            init = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        del payload
    transformer_files = cached_transformer_files(args.revision) if args.stage_transformer or args.verify_transformer else None
    # The shared model store is much slower at the random reads caused by mmap.
    # Photo-cache fits too: an mmap load of the transformer took 18 min per shard on 3 Dec (carft832 memtest).
    sequential_load = bool(args.preview_part) or (args.mode == "render" and bool(args.ffgs_control)) or \
        (args.mode == "train" and bool(args.photo_cache))
    load_started = perf_counter()
    print(f"Loading Wan VAE for {args.mode}", flush=True)
    vae = load_codec(device, dtype, disable_mmap=sequential_load)
    if args.mode == "train" and args.photo_cache:
        files = sorted(args.photo_cache.glob("*.pt"))
        if len(files) < 50:
            raise ValueError(f"Only {len(files)} encoded real-photo clips in {args.photo_cache}")
        identity["photo_clips_sha256"] = hashlib.sha256("\n".join(p.name for p in files).encode()).hexdigest()
        if checkpoint and not args.bind_cache_content and checkpoint["identity"] != identity:
            raise ValueError("Checkpoint data or model identity changed")
        cached, photo_hashes, content_sha256 = prepare_photo_cache(
            files, size, args.stream_photo_cache, args.bind_cache_content)
        if args.bind_cache_content:
            identity["photo_cache_content_sha256"] = content_sha256
            print(f"PHOTO_CACHE_CONTENT {content_sha256}", flush=True)
            if checkpoint and checkpoint["identity"] != identity:
                raise ValueError("Checkpoint data or model identity changed (photo cache content differs from the "
                                 "cache this run was trained on)")
        real_cached = None
        action = "Validated for streaming" if args.stream_photo_cache else "Loaded"
        print(f"{action} {len(cached)} real-photo clips", flush=True)
        del vae
        torch.cuda.empty_cache()
    elif args.mode == "train":
        windows = scene_windows(args.data, partitions["train"])
        if len({scene for scene, _ in windows}) < 2:
            raise ValueError("Need synchronized windows from at least two training scenes")
        window_identity = windows
        if args.sixview:
            window_identity = (windows, args.archive_sha256, [
                (scene, (args.data / "keys" / scene / "ticks.json").read_text())
                for scene in sorted({scene for scene, _ in windows})
            ])
        if args.aligned_windows:
            export = json.loads(args.aligned_windows.read_text())
            if export["frames"] != FRAMES or export["windows"] != [list(window) for window in windows]:
                raise ValueError("Verified windows do not match the dense train export")
            if set(dict(windows)) & set().union(*(partitions[key] for key in ("dev", "decision", "final"))):
                raise ValueError("Held-out scenes in the dense train export")
            window_identity = (windows, export["dataset_sha256"])
            if args.real_train:
                real_export = json.loads((args.real_train / "windows.json").read_text())
                if real_export["frames"] != FRAMES or real_export["windows"] != export["windows"]:
                    raise ValueError("Real controls must pair with the exact dense sim training windows")
                identity["real_windows_sha256"] = real_export["dataset_sha256"]
        elif args.aligned_sim:
            baseline = json.loads(Path("runs/vace_sixview/fit/windows.json").read_text())["windows"]
            if baseline != [list(window) for window in windows] or len(windows) != 88:
                raise ValueError("Aligned fit must use the six-view fit's exact windows and ordering")
            if not args.archive_sha256:
                raise ValueError("Aligned fit requires the original training archive")
            window_identity = (windows, args.archive_sha256, (args.aligned_sim / "control.sha256").read_text().strip())
        identity["windows_sha256"] = hashlib.sha256(json.dumps(window_identity).encode()).hexdigest()
        if checkpoint and checkpoint["identity"] != identity:
            raise ValueError("Checkpoint data or model identity changed")
        if rank == 0:
            (args.out / "windows.json").write_text(json.dumps({"identity": identity, "windows": windows}, indent=2))
            cached, real_cached = build_training_cache(args, windows, identity, vae, dtype, device)
        if training_stopped():
            return
        if rank:
            cached, real_cached = build_training_cache(args, windows, identity, vae, dtype, device)
        print(f"Encoded {len(cached)} synchronized training windows", flush=True)
        if not args.real_train or args.skip_previews:
            del vae
        torch.cuda.empty_cache()

    torch.manual_seed(args.seed)
    model = load_transformer(args.revision, dtype, transformer_files, stage=args.stage_transformer,
                             disable_mmap=sequential_load).to(device)
    if sequential_load:
        print(f"MIX_PREVIEW_MODELS_LOADED {perf_counter() - load_started:.1f}s", flush=True)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=TARGET_MODULES))
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not parameters:
        raise RuntimeError("VACE context LoRA matched no modules")
    projection = SixViewContext().to(device) if args.sixview else None
    if projection is not None:
        parameters.update({f"camera_projection.{name}": p for name, p in projection.named_parameters()})
    if args.mode in ("train", "mix-preview"):
        for p in parameters.values():
            p.data = p.data.float()
    if checkpoint or init:
        source = checkpoint if checkpoint else init
        expected = source["identity"]
        keys = ("revision", "base", "size", "frames", "conditioning")
        if not checkpoint and "init_size" in identity:  # 832 fit warm-started from a 512 fit: same model, other size
            keys = tuple(key for key in keys if key != "size")
            if tuple(expected.get("size", ())) != tuple(identity["init_size"]):
                raise ValueError(f"Init checkpoint size {expected.get('size')} != {identity['init_size']}")
        if any(expected.get(key) != identity.get(key) for key in keys):
            raise ValueError("Checkpoint model identity changed")
        weights = source["lora"] | source.get("camera_projection", {})
        if set(weights) != set(parameters):
            raise ValueError("Checkpoint trainable parameters differ")
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(weights[name])
        del source, weights
        init = None
    if model.config.vace_in_channels != 96:
        raise ValueError("Unexpected VACE context channel count")
    # Keep text constant so the camera video's contribution is measurable.
    text = torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device)
    args.text_neg = None
    args.text_id = None  # None = the original zero-text, cfg-1 baseline
    args.text_zero = None
    if args.mode == "render" and getattr(args, "text_embeds", None):
        # Sharpness probe (Neon): a real umT5 prompt, optionally with classifier-free guidance against a negative.
        args.text_zero = text
        text = torch.load(args.text_embeds, map_location="cpu", weights_only=True).to(device, dtype)
        args.text_id = {"text_sha256": hashlib.sha256(args.text_embeds.read_bytes()).hexdigest(), "cfg": 1.0,
                        "region": "seen" if args.text_region else "all"}
        if args.cfg > 1:
            args.text_id.update(cfg=float(args.cfg),
                                neg_sha256=hashlib.sha256(args.neg_embeds.read_bytes()).hexdigest() if args.neg_embeds else None)
            if not args.neg_embeds:
                raise ValueError("--cfg > 1 needs --neg-embeds")
            args.text_neg = torch.load(args.neg_embeds, map_location="cpu", weights_only=True).to(device, dtype)
    if args.mode == "mix-preview":
        if "real_windows_sha256" not in checkpoint["identity"]:
            raise ValueError("Expected a mixed fit checkpoint")
        torch.cuda.reset_peak_memory_stats()
        try:
            mix_preview(args, checkpoint["step"], model, vae, text, partitions["dev"],
                        args.out, args.checkpoint_sha256)
        except torch.cuda.OutOfMemoryError:
            print("MIX_PREVIEW_CUDA_OOM", flush=True)
            raise
        finally:
            print(f"Eval peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
        return
    if args.mode == "render":
        if args.aligned_sim:
            torch.cuda.reset_peak_memory_stats(device)
            rendered = render_aligned(args, model, vae, text, partitions["dev"])
            peak = {"allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                    "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                    "total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
                    "device": torch.cuda.get_device_name(device), "render_wh": list(args.render_wh),
                    "drives": os.environ.get("MRV_DRIVES"), "stopped": STOP, "rendered_frames": rendered}
            print(f"RENDER_PEAK_GIB allocated={peak['allocated_gib']:.2f} reserved={peak['reserved_gib']:.2f} "
                  f"of {peak['total_gib']:.1f} on {peak['device']}", flush=True)
            if args.ffgs_control:  # evidence for releasing more 832 drives after a pilot (slurm/realook_832.sh)
                record_render_peak(args.out, peak)
        elif projection is not None:
            nusc = load_nusc()
            for scene in (args.scene,) if args.scene != "both" else ("scene-0468", "scene-0043"):
                settings = argparse.Namespace(**(vars(args) | {"scene": scene}))
                render_development(settings, model, vae, None, text, partitions["dev"], projection, nusc)
        else:
            render_development(args, model, vae, zero_latent(vae, device, size), text, partitions["dev"])
        return

    model.train()
    model.enable_gradient_checkpointing()
    if args.ddp:
        model = DistributedDataParallel(model, device_ids=[device.index])
        if rank == 0:
            print(f"DDP training on {dist.get_world_size()} GPUs", flush=True)
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.lr)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    start_step = 0
    if checkpoint:
        start_step = checkpoint["step"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.setstate(checkpoint["rng"])
        generator.set_state(checkpoint["generator"])
    complete = saved = start_step
    blank = blank_context(size, text) if projection is not None else None
    update_seconds = 0.0
    if args.real_train and not args.skip_previews and start_step in args.preview_steps:
        mix_fit_preview(args, start_step, model, vae, text, partitions["dev"])
        model.train()
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step + 1, args.steps + 1):
        if training_stopped():
            break
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        # Rank zero keeps the checkpoint RNG stream. Other ranks derive theirs from rank and update.
        if rank:
            rng.seed(f"{args.seed}:{step}:{rank}")
            generator.manual_seed(rng.getrandbits(63))
        domains = (cached, real_cached) if args.real_train else (cached,)
        loss = torch.zeros((), device=device)
        for g in optimizer.param_groups:  # linear warmup (photo fine-tune); constant afterwards
            g["lr"] = args.lr * min(1.0, step / max(1, args.warmup))
        draws = [(i, d) for _ in range(args.grad_accum) for i, d in enumerate(domains)]
        for index, domain in draws:
            pair = rng.choice(domain)
            if args.ddp:
                pair = torch.load(pair, map_location="cpu", weights_only=True, mmap=True)
            elif args.stream_photo_cache:
                pair = read_photo_example(pair, size, pair.read_bytes(), photo_hashes.get(pair))
            x0, condition, *weight = (tensor.to(device) for tensor in pair)
            context = blank if projection is not None else condition
            conditioned_text = projection(text, condition) if projection is not None else text
            sigma = sigma_shift(torch.rand(1, device=device, generator=generator), 3.0)
            noise = torch.randn(x0.shape, device=device, generator=generator)
            latent = torch.lerp(x0.float(), noise, sigma.view(1, 1, 1, 1, 1))
            sync = model.no_sync() if args.ddp and index == 0 else nullcontext()
            with sync, attention_context(args.sixview):
                prediction = predict(model, latent, sigma * 1000, context, conditioned_text)
                if weight:
                    # Real-photo pairs: ignore latent cells where a road user moved between render and photo.
                    w = weight[0].float().expand_as(prediction)
                    error = (prediction - (noise - x0.float())).square()
                    example_loss = (error * w).sum() / w.sum().clamp(min=1.0) / len(draws)
                else:
                    example_loss = F.mse_loss(prediction, noise - x0.float()) / len(draws)
                example_loss.backward()
            loss += example_loss.detach()
            del prediction, example_loss, conditioned_text
        norm = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if projection is not None or args.aligned_sim:
            torch.cuda.synchronize()
        update_seconds += perf_counter() - started
        complete = step
        report = step == start_step + 1 or step % 20 == 0
        if report and args.ddp:
            dist.all_reduce(loss)
            loss /= dist.get_world_size()
        if report and rank == 0:
            extra = ""
            if projection is not None:
                projection_grad = projection.projection.weight.grad.norm().item()
                if not projection_grad:
                    raise RuntimeError("Camera projection received a zero weight gradient")
                extra = f"  camera grad {projection_grad:.5f}"
            if projection is not None or args.aligned_sim:
                extra += (f"  {update_seconds / (step - start_step):.3f} s/update  "
                          f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
            print(f"step {step}  loss {loss.item():.5f}  grad {norm.item():.5f}" + extra, flush=True)
        if rank == 0 and step % args.save_every == 0:
            save_checkpoint(args.out / f"checkpoint-{step:05d}.pt", parameters, optimizer, step, identity, rng, generator)
            print(f"saved checkpoint {step}", flush=True)
            saved = step
        if args.real_train and not args.skip_previews and not STOP and step in args.preview_steps:
            optimizer.zero_grad(set_to_none=True)
            mix_fit_preview(args, step, model, vae, text, partitions["dev"])
            model.train()
        elif not args.skip_previews and args.preview_after_fit and not STOP and step in args.preview_steps and step != args.steps:
            optimizer.zero_grad(set_to_none=True)
            preview_fit(args, step, model, text, partitions["dev"], projection)
            model.train()
    if rank == 0 and complete != saved:
        save_checkpoint(args.out / f"checkpoint-{complete:05d}.pt", parameters, optimizer, complete, identity, rng, generator)
        print(f"saved checkpoint {complete}", flush=True)
    if not args.skip_previews and args.preview_after_fit and not args.real_train and not STOP and complete == args.steps:
        optimizer.zero_grad(set_to_none=True)
        del optimizer, checkpoint
        preview_fit(args, complete, model, text, partitions["dev"], projection)
    if args.ddp:
        dist.barrier()


def mix_fit_preview(args, step, model, vae, text, dev):
    checkpoint = args.out / f"checkpoint-{step:05d}.pt"
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    mix_preview(args, step, model, vae, text, dev, args.preview_after_fit, digest)


def mix_preview(args, step, model, vae, text, dev, preview_dir, digest):
    from vace_aligned_score import matched, read, real_summary, sim_summary

    root = preview_dir / f"step-{step:05d}"
    ffgs = Path("runs/vace_aligned/ffgs")
    part = getattr(args, "preview_part", None)
    if part:
        out = root / ("sim" if part == "sim" else f"real/parts/{part}")
        override = {"aligned_swap": True} if part == "sim" else {
            "ffgs_control": ffgs, "stills_only": True, "real_drive": part,
        }
        settings = argparse.Namespace(**(vars(args) | dict(out=out, checkpoint_sha256=digest) | override))
        render_aligned(settings, model, vae, text, dev)
        return
    baseline_dir = Path("runs/vace_aligned/real-eval")
    for arm, override in (("real", {"ffgs_control": ffgs, "stills_only": True}),
                          ("sim", {"aligned_swap": True})):
        if STOP:
            return
        out = root / arm
        summary = out / "summary.json"
        if summary.is_file():
            if read(summary)["checkpoint_sha256"] != digest:
                raise ValueError(f"{summary}: different evaluation checkpoint")
            continue
        settings = argparse.Namespace(**(vars(args) | dict(out=out, checkpoint_sha256=digest) | override))
        render_aligned(settings, model, vae, text, dev)
        if STOP:
            return
        torch.cuda.empty_cache()
        if arm == "real":
            result = real_summary(out, ffgs)
            matched(read(out / "score.json"), read(baseline_dir / "score.json"))
            baseline = read(baseline_dir / "summary.json")
            for row, reference in [(result["mean"], baseline["mean"])] + [
                (row, baseline["drives"][name]) for name, row in result["drives"].items()
            ]:
                row["mixed"] = row.pop("aligned")
                row["aligned_sim"] = reference["aligned"]
        else:
            result = sim_summary(out)
        staged = summary.with_suffix(".partial")
        staged.write_text(json.dumps(result | {"checkpoint_sha256": digest}, indent=2) + "\n")
        staged.replace(summary)
        print(f"MIX_PREVIEW {step} {arm} {result.get('mean', result)}", flush=True)


def preview_fit(args, step, model, text, dev, projection):
    if args.aligned_sim:
        checkpoint_path = args.out / f"checkpoint-{step:05d}.pt"
        with checkpoint_path.open("rb") as payload:
            digest = hashlib.file_digest(payload, "sha256").hexdigest()
        torch.cuda.empty_cache()
        vae = load_codec(text.device, text.dtype)
        settings = argparse.Namespace(**(vars(args) | {
            "out": args.preview_after_fit / f"step-{step:05d}", "checkpoint_sha256": digest,
        }))
        render_aligned(settings, model, vae, text, dev)
        return
    scenes = ("scene-0468", "scene-0043") if projection is not None else (args.scene,)
    out = args.preview_after_fit / f"step-{step:05d}" if projection is not None else args.preview_after_fit
    if all((out / f"{scene}_s{args.seed}.pt").is_file() for scene in scenes):
        return
    torch.cuda.empty_cache()
    checkpoint_path = args.out / f"checkpoint-{step:05d}.pt"
    with checkpoint_path.open("rb") as payload:
        digest = hashlib.file_digest(payload, "sha256").hexdigest()
    vae = load_codec(text.device, text.dtype)
    nusc = load_nusc() if projection is not None else None
    zero = None if projection is not None else zero_latent(vae, text.device, args.size)
    for scene in scenes:
        if STOP:
            break
        settings = argparse.Namespace(**(vars(args) | {
            "scene": scene, "out": out, "checkpoint_sha256": digest,
        }))
        render_development(settings, model, vae, zero, text, dev, projection, nusc)


def self_test():
    from vace_aligned import self_test as test_aligned

    torch.set_num_threads(1)
    test_aligned()
    torch.manual_seed(0)
    model = WanVACETransformer3DModel(
        num_layers=1, vace_layers=[0], num_attention_heads=2, attention_head_dim=32,
        text_dim=4096, freq_dim=32, ffn_dim=128, vace_in_channels=96,
    )
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=TARGET_MODULES))
    model.enable_gradient_checkpointing()
    projection = SixViewContext()
    lora = {name: p for name, p in model.named_parameters() if p.requires_grad}
    parameters = lora | {f"camera_projection.{name}": p for name, p in projection.named_parameters()}
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-4)
    text = torch.zeros(1, 1, 4096)
    tokens = torch.randn(6 * 5 * 2, 80)
    latent = torch.randn(1, 16, 5, 4, 4)
    context = blank_context((32, 32), text)
    conditioned = projection(text, tokens)
    prediction = predict(model, latent, torch.tensor([300]), context, conditioned)
    prediction.square().mean().backward()
    assert projection.projection.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lora.values())
    optimizer.step()
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "checkpoint.pt"
        save_checkpoint(path, parameters, optimizer, 1, {"conditioning": SIXVIEW_FORMAT},
                        random.Random(0), torch.Generator().manual_seed(0))
        checkpoint = torch.load(path, weights_only=True)
        assert checkpoint["step"] == 1 and not list(Path(temporary).glob("*.partial"))
        for name, tensor in (checkpoint["lora"] | checkpoint["camera_projection"]).items():
            torch.testing.assert_close(tensor, parameters[name])
        assert len(checkpoint["optimizer"]["state"]) == len(optimizer.state)
    print("Tiny VACE forward/backward and atomic camera projection + LoRA checkpoint passed", flush=True)


if __name__ == "__main__":
    main()
