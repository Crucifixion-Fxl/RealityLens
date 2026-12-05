"""Replay the same still checkpoint with and without its teacher's camera guide."""

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler

from mrv import wan_cond as WC
from mrv import wan_plan as WP
from scripts.wan_still import build, read, save


def guide_input(vae, rgb, source):
    image = rgb.cuda().float().div(127.5).sub(1).unsqueeze(2)
    latent = WC.wan_encode(vae, image)
    shares = WC.src_lowres(source).repeat_interleave(4, dim=1).unsqueeze(2).cuda()
    return torch.cat((latent, shares), dim=1)


def draw_noise(scene, seed, ticks):
    return torch.stack([
        torch.randn(16, 1, 32, 64, generator=torch.Generator().manual_seed(
            zlib.crc32(f"{scene}|{seed}|{tick}|still".encode())))
        for tick in ticks
    ]).cuda()


def render_batch(model, vae, shift, noise, camera, ray, guide):
    solver = UniPCMultistepScheduler(
        num_train_timesteps=1000, prediction_type="flow_prediction", use_flow_sigmas=True,
        flow_shift=shift, solver_order=2, predict_x0=True, solver_type="bh2",
        lower_order_final=True, final_sigmas_type="zero", timestep_spacing="linspace")
    solver.set_timesteps(30, device="cuda")
    batch = len(noise)
    planes = noise.shape[2]
    keep = torch.ones(batch, dtype=torch.bool, device="cuda")
    camera = camera[:, None, None].expand(-1, planes, -1, -1, -1, -1)
    ray = ray.expand(batch, -1, -1, -1)[:, None, None].expand(-1, planes, -1, -1, -1, -1)
    guide = guide.expand(-1, -1, planes, -1, -1)
    z = noise
    for t in solver.timesteps:
        with torch.autocast("cuda", dtype=torch.float16):
            v = model(z, guide, t.expand(batch).float(), camera, ray, keep).float()
        z = solver.step(v, t, z, return_dict=False)[0]
    return ((WC.wan_decode(vae, z[:, :, :1])[:, :, 0] + 1) * 127.5).round().byte().cpu()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scene", default="scene-0468")
    args = p.parse_args()
    torch.set_num_threads(4)
    scene = args.scene
    split = json.loads(Path("data/temporal_lists.json").read_text())
    WP.check_split_membership([scene], split, allowed=("dev",))
    data = read(Path(f"data/enc_tpv10/{scene}.pt"))
    rays = read(Path("data/calib_rays.pt"))[scene].cuda()
    teacher = torch.load(args.teacher, map_location="cpu", mmap=True, weights_only=False)
    teacher_sha = WC.file_sha(args.teacher)
    checkpoint = read(args.checkpoint)
    if checkpoint["kind"] != "wan_still" or checkpoint["recipe"]["teacher_sha"] != teacher_sha:
        raise ValueError("The still checkpoint belongs to another teacher")
    model = build(teacher, torch.float16).eval()
    model.tf.patch_embedding.extra.requires_grad_(False)
    model.load_trainable(checkpoint["trainable"])
    cfg = teacher["cfg"]
    vae = AutoencoderKLWan.from_pretrained(cfg["wan"], subfolder="vae", torch_dtype=torch.float32,
                                          local_files_only=True).cuda().eval()
    if WC.vae_sha(vae) != teacher["vae_sha"]:
        raise ValueError("Loaded a different Wan VAE")
    path = Path(f"data/guides_v1/{scene}.pt")
    guides = read(path)
    WC.check_guide(str(path), guides, json.loads(path.with_suffix(".json").read_text()),
                   data["ticks"].tolist(), data["hard"].tolist(), scene, teacher["guide_version"])
    guide_sha = WC.file_sha(path)
    snapshot_sha = WC.file_sha(args.checkpoint)
    positions = torch.where(data["ok"] & ~data["hard"] & (data["ticks"] % 5 == 0))[0]
    if not len(positions):
        raise ValueError(f"{scene}: no accepted placement ticks")
    ticks = data["ticks"][positions]
    # Encode one frame at a time to keep FP32 VAE memory inside the 2080 Ti allocation.
    guide = torch.cat([guide_input(vae, guides["rgb"][i:i+1], guides["src"][i:i+1]).cpu()
                       for i in positions.tolist()])
    for seed in (0, 1):
        frames = {"guide_off": [], "guide_on": []}
        for batch in torch.arange(len(ticks)).split(4):
            noise = draw_noise(scene, seed, ticks[batch].tolist())
            camera = data["tokens"][positions[batch]].cuda()
            extra = guide[batch].cuda()
            for arm, condition in (("guide_off", torch.zeros_like(extra)), ("guide_on", extra)):
                frames[arm].append(render_batch(model, vae, cfg["shift"], noise.clone(), camera, rays, condition))
        for arm, rgb_chunks in frames.items():
            rgb = torch.cat(rgb_chunks)
            dst = args.out / arm
            dst.mkdir(parents=True, exist_ok=True)
            save({"ticks": ticks, "src_ticks": ticks, "ok": torch.ones_like(ticks, dtype=torch.bool),
                  "hard": torch.zeros_like(ticks, dtype=torch.bool),
                  "restart": torch.ones_like(ticks, dtype=torch.bool), "rgb": rgb,
                  "rgb_sha": hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
                  "method": f"wan_still_{arm}", "s": -1.0, "seed": seed, "swap_from": -1,
                  "snapshot": str(args.checkpoint), "snapshot_step": checkpoint["step"],
                  "ckpt_sha256": snapshot_sha, "teacher_sha256": teacher_sha, "guide_sha256": guide_sha},
                 dst / f"{scene}_s{seed}.pt")
        print(f"WAN_STILL_GUIDE_PROBE {scene} seed={seed} frames={len(ticks)}", flush=True)


if __name__ == "__main__":
    main()
