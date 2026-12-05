"""Encode real-photo pairs (realook_pairs.py) into VACE training latents.

Per clip: x0 = Wan latent of the real target photos; context = the same VACE context the 1 Dec model saw (cleaned
splat render kept where opacity >= 0.10, holes elsewhere); weight = 0 on latent cells touched by moving road users.
Half the clips also get the chase-view hole pattern of the same training drive (rendered by realook_pairs.py) so the model learns to fill the big hole under and behind our car.

Run with .venv/bin/python, PYTHONPATH=scripts_realook:scripts:. .
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from mrv.wan_cond import wan_encode
from train_vace_sim import as_video, atomic_save, load_codec
from vace_aligned import encode_context

FRAMES = 17
KEEP = 26  # opacity >= 0.10 in uint8, the threshold the 1 Dec model was trained and evaluated with


def latent_weight(moving):
    m = torch.from_numpy(moving)
    groups = [m[:1]] + [m[1 + 4 * k:5 + 4 * k] for k in range(4)]  # Wan VAE: frame 0, then 4 frames per latent
    cells = torch.stack([g.any(0) for g in groups]).float()
    cells = F.max_pool2d(cells[None], 8)[0]
    return (1 - cells)[None, None].to(torch.uint8)


@torch.inference_mode()
def main(a):
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    vae = load_codec(device, dtype)
    files = sorted(a.pairs.glob("*.npz"))
    files = [p for p in files if not p.name.endswith(".partial.npz")][a.shard::a.shards]
    a.out.mkdir(parents=True, exist_ok=True)
    done = 0
    for path in files:
        target_path = a.out / f"{path.stem}.pt"
        if target_path.exists():
            continue
        with np.load(path) as clip:
            rgb, alpha, target, moving = clip["rgb"], clip["alpha"], clip["target"], clip["moving"]
            meta = json.loads(str(clip["meta"]))
            chase = clip["chase_alpha"]
        coverage = alpha >= KEEP
        rng = random.Random(f"{a.seed}:{path.stem}")  # per clip, so a restart re-makes the same example
        augmented = rng.random() < .5
        if augmented:
            coverage &= chase >= KEEP  # this training drive's own chase-view holes, on its own timeline
        x0 = wan_encode(vae, as_video(target, device)).cpu().to(torch.bfloat16)
        context = encode_context(vae, rgb, coverage).cpu().to(torch.bfloat16)
        weight = latent_weight(moving)
        if x0.shape != (1, 16, 5, 36, 64) or context.shape != (1, 96, 5, 36, 64):
            raise ValueError(f"{path.name}: unexpected latent shapes {x0.shape} {context.shape}")
        atomic_save({"x0": x0, "context": context, "weight": weight,
                     "meta": dict(meta, hole_augmented=augmented, coverage=float(coverage.mean()),
                                  moving=float(moving.mean()))}, target_path)
        done += 1
        if done % 25 == 0:
            print(f"ENCODED {done} last={path.stem} cover={coverage.mean():.2f}", flush=True)
    print(f"DONE shard {a.shard}/{a.shards} encoded {done}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--out", type=Path, default=Path("runs/realook/cache"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
