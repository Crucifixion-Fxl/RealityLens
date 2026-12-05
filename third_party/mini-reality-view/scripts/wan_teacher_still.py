"""Replay original or guided Wan on the same independently rendered frames."""

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import torch
from diffusers import AutoencoderKLWan

from mrv import wan_cond as WC
from mrv import wan_plan as WP
from scripts.wan_still import eval_guide, read, save
from scripts.wan_still_guide_probe import draw_noise, render_batch


def window_noise(first, scene, seed, ticks, planes):
    if planes == 1:
        return first
    tail = torch.stack([
        torch.randn(16, planes - 1, 32, 64, generator=torch.Generator().manual_seed(
            zlib.crc32(f"{scene}|{seed}|{tick}|still-tail".encode())))
        for tick in ticks
    ])
    return torch.cat((first, tail.to(first)), dim=2)


def native_inputs(scene, enc_path, enc, guide_sha, guide_version):
    path = Path(f"data/wan_tok_v1/{scene}.pt")
    side = json.loads(path.with_suffix(".json").read_text())
    token_sha = WC.file_sha(path)
    if not side.get("complete") or not side.get("shared_pass_ok"):
        raise ValueError(f"{scene}: native camera cache is incomplete")
    if (side.get("sha256") != token_sha or side.get("enc_sha") != WC.file_sha(enc_path)
            or side.get("guide_sha") != guide_sha or side.get("guide_version") != guide_version
            or side.get("weights_sha") != guide_version["depth_weights_sha"]):
        raise ValueError(f"{scene}: native camera cache provenance differs")
    data = read(path)
    for field in ("ticks", "hard"):
        if not torch.equal(data[field], enc[field]):
            raise ValueError(f"{scene}: native camera cache has different {field}")
    return data, token_sha


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--drives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-latents", type=int, choices=(1, 5), default=1,
                        help="With five planes, repeat the current camera conditioning in each plane")
    parser.add_argument("--guided-checkpoint", type=Path,
                        help="Use a pinned guided still checkpoint and its DINOv2 camera inputs")
    args = parser.parse_args()
    torch.set_num_threads(4)
    split = json.loads(Path("data/temporal_lists.json").read_text())
    scenes = WP.check_split_membership(args.drives.read_text().split(), split, allowed=("dev",))
    teacher = torch.load(args.teacher, map_location="cpu", mmap=True, weights_only=False)
    teacher_sha = WC.file_sha(args.teacher)
    cfg = teacher["cfg"]
    if teacher["step"] != 14086 or not cfg["use_tokens"] or cfg["tok_ticks"] != "last":
        raise ValueError("Expected the 14,086-update hybrid teacher with one camera slot per plane")
    checkpoint = teacher
    snapshot_sha = teacher_sha
    rays = None
    if args.guided_checkpoint is not None:
        checkpoint = read(args.guided_checkpoint)
        recipe = checkpoint["recipe"]
        if checkpoint["kind"] != "wan_still" or recipe["teacher_sha"] != teacher_sha or not recipe["with_guide"]:
            raise ValueError("Expected a guided still checkpoint from the pinned teacher")
        rays_path = Path("data/calib_rays.pt")
        if WC.file_sha(rays_path) != recipe["rays_sha"]:
            raise ValueError("Calibrated rays differ from the guided checkpoint")
        rays = read(rays_path)
        snapshot_sha = WC.file_sha(args.guided_checkpoint)
    prompt = read(cfg["prompt_embed"]) if cfg.get("prompt_embed") else None
    model = WC.build(cfg["wan"], rank=cfg["rank"], tok_ticks=cfg["tok_ticks"], dtype=torch.float16,
                     prompt=prompt, seed=cfg["seed"]).eval()
    if rays is not None:
        model.load_trainable(teacher["trainable"])
        model.tf.patch_embedding.extra.requires_grad_(False)
    model.load_trainable(checkpoint["trainable"])
    vae = AutoencoderKLWan.from_pretrained(cfg["wan"], subfolder="vae", torch_dtype=torch.float32,
                                          local_files_only=True).cuda().eval()
    if WC.vae_sha(vae) != teacher["vae_sha"]:
        raise ValueError("Loaded a different Wan VAE")

    args.out.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        enc_path = Path(f"data/enc_tpv10/{scene}.pt")
        enc = read(enc_path)
        idx = torch.where(enc["ok"] & ~enc["hard"] & (enc["ticks"] % 5 == 0))[0]
        if not len(idx):
            raise ValueError(f"{scene}: no accepted placement ticks")
        ticks = enc["ticks"][idx]
        guide, guide_sha = eval_guide(vae, scene, enc, idx, teacher["guide_version"])
        if rays is None:
            native, token_sha = native_inputs(scene, enc_path, enc, guide_sha, teacher["guide_version"])
            camera, ray = native["tokens"][idx], native["rays"][idx]
        else:
            token_sha = WC.file_sha(enc_path)
            camera, ray = enc["tokens"][idx], rays[scene].expand(len(idx), -1, -1, -1)
        print(f"WAN_TEACHER_STILL {scene}: {len(ticks)} placement frames per seed", flush=True)
        for seed in (0, 1):
            frames = []
            batch = 1 if args.window_latents == 5 else 2
            for rows in torch.arange(len(ticks)).split(batch):
                batch_ticks = ticks[rows].tolist()
                noise = window_noise(draw_noise(scene, seed, batch_ticks), scene, seed, batch_ticks, args.window_latents)
                frames.append(render_batch(model, vae, cfg["shift"], noise, camera[rows].cuda(),
                                           ray[rows].cuda(), guide[rows].cuda()))
            rgb = torch.cat(frames)
            save({"ticks": ticks, "src_ticks": ticks, "ok": torch.ones_like(ticks, dtype=torch.bool),
                  "hard": torch.zeros_like(ticks, dtype=torch.bool), "restart": torch.ones_like(ticks, dtype=torch.bool),
                  "rgb": rgb, "rgb_sha": hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
                  "method": "wan_teacher_still" if rays is None else "wan_still_dino_guide",
                  "window_latents": args.window_latents,
                  "s": -1.0, "seed": seed, "swap_from": -1,
                  "snapshot": str(args.guided_checkpoint or args.teacher), "snapshot_step": checkpoint["step"],
                  "ckpt_sha256": snapshot_sha,
                  "teacher_sha256": teacher_sha, "guide_sha256": guide_sha, "token_sha256": token_sha},
                 args.out / f"{scene}_s{seed}.pt")
            print(f"WAN_TEACHER_STILL_DONE {scene} seed={seed} peak_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
