"""Plane-zero CF++ ablation: native photo targets on trusted cells, frozen update-0 flow elsewhere."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import live_cft as CFT
from realook_pairs2 import DIAGNOSTIC_ROOT, EVAL_DRIVES

CF, L = CFT.CF, CFT.L
ROOT = CF.RUN / "live_cft2"
PILOT = ROOT / "832x480"
PAIRS = CF.RUN / "pairs2/clips"
PILOT0 = CF.RUN / "live_cft/832x480"
STEPS = (0, 150, 300)
KEEP, GOOD_ALPHA, GOOD_TRUST = 26, 128, 204


def first_frame(path, frames):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if (meta["version"], meta["wh"], meta["clip"], meta["scene"]) != (
            "pairs2-v1", list(CF.WH), path.stem, path.stem.split("_")[0]
        ):
            raise ValueError(f"{path}: expected a native pairs2 clip")
        values = []
        for name, dtype, channels in (
            ("rgb", np.uint8, (3,)), ("target", np.uint8, (3,)),
            ("alpha", np.uint8, ()), ("moving", np.bool_, ()),
            ("trust", np.uint8, ()), ("trust_seen", np.bool_, ()),
        ):
            value = data[name]
            if value.shape != (frames, CF.WH[1], CF.WH[0], *channels) or value.dtype != dtype:
                raise ValueError(f"{path}: invalid {name}")
            values.append(value[:1].copy())
    return values


def reliable_cells(alpha, moving, trust, seen):
    reliable = (alpha >= GOOD_ALPHA) & (trust >= GOOD_TRUST) & seen & ~moving
    # A latent cell may use the photograph only when all its pixels have evidence.
    invalid = F.max_pool2d(torch.from_numpy(~reliable)[None].float(), 8)
    return invalid[:, :, None] == 0


def training_target(epsilon, photo, frozen_flow, reliable):
    return torch.where(reliable, epsilon - photo.float(), frozen_flow.float())


def backward(student, teacher, path, t, generator):
    rgb, photo, alpha, moving, trust, seen = first_frame(path, CFT.FRAMES)
    reliable = reliable_cells(alpha, moving, trust, seen).to(student.device)
    x0, ctx = CFT.clean_prefix(student, rgb, alpha >= KEEP, photo, 0)
    epsilon = torch.randn(x0.shape, generator=generator).to(x0.device)
    noisy = torch.lerp(x0.float(), epsilon, CF.sigma_of(t)).to(student.dtype)
    try:
        assert not student.cv.cached_positions() and not teacher.cv.cached_positions()
        with torch.no_grad():
            frozen_flow = teacher._forward(noisy, t, ctx)
            target = training_target(epsilon, x0, frozen_flow, reliable)
        with student.cv.differentiable_step(**student.forward_kwargs(noisy, t, ctx)) as pred:
            loss = F.mse_loss(pred.float(), target)
            (loss / CFT.ACCUM).backward()
        return loss.detach(), reliable.float().mean()
    finally:
        student.reset()
        teacher.reset()


def load_pilot_weights(live, step, expected):
    path = PILOT0 / f"checkpoint-{step:05d}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    identity = checkpoint["identity"]
    if checkpoint["step"] != step or any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path}: original pilot check failed")
    CFT.restore_lora(live.model, checkpoint["lora"])
    return L.sha256_file(path)


def train():
    from train_vace_sim import save_checkpoint

    paths = CFT.pair_files(PAIRS)
    PILOT.mkdir(parents=True, exist_ok=True)
    teacher_root = PILOT / "teacher"
    teacher_root.mkdir(exist_ok=True)
    teacher, warm_sha = CFT.build(teacher_root, CF.WH)
    expected = CFT.provenance(teacher, warm_sha)
    source = load_pilot_weights(teacher, 0, expected)
    student, student_warm_sha = CFT.build(PILOT, CF.WH, trainable=True)
    if CFT.provenance(student, student_warm_sha) != expected:
        raise RuntimeError("teacher and student backbone identities differ")
    if load_pilot_weights(student, 0, expected) != source:
        raise RuntimeError("the update-0 source changed during startup")
    identity = expected | {"cft2": {
        "code_sha256": L.sha256_file(Path(__file__)), "teacher_sha256": source,
        "train_plane": 0, "timesteps": student.first, "seed": 0, "accum": CFT.ACCUM,
        "lr": CFT.LR, "warmup": CFT.WARMUP, "pairs": str(PAIRS), "pair_count": len(paths),
        "pair_manifest": hashlib.sha256("\n".join(str(p) for p in paths).encode()).hexdigest(),
        "keep_alpha": KEEP, "photo_alpha": GOOD_ALPHA, "photo_trust": GOOD_TRUST,
    }}
    L.atomic_json(identity, PILOT / "training_identity.json")
    student.model.train()
    student.model.enable_gradient_checkpointing()
    params = {k: p for k, p in student.model.named_parameters() if p.requires_grad}
    assert not any(p.requires_grad for p in teacher.model.parameters())
    assert params and all(k.startswith("vace_blocks.") and ".lora_" in k for k in params)
    optimizer = torch.optim.AdamW(params.values(), lr=CFT.LR)
    rng, generator = random.Random(0), torch.Generator().manual_seed(0)
    latest = PILOT / "resume.pt"

    def save(step, path):
        save_checkpoint(path, params, optimizer, step, identity, rng, generator)

    complete = 0
    photo_cells = []
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("resume configuration differs")
        CFT.restore_lora(student.model, saved["lora"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["rng"])
        generator.set_state(saved["generator"])
        complete = saved["step"]
        del saved
        photo_cells = json.loads((PILOT / "photo_fraction.json").read_text())[:complete]
        if len(photo_cells) != complete:
            raise ValueError("resume photo coverage log is incomplete")
    else:
        save(0, PILOT / "checkpoint-00000.pt")

    for step in range(complete + 1, STEPS[-1] + 1):
        if L.STOP:
            break
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        draws = [backward(student, teacher, rng.choice(paths), rng.choice(student.first), generator)
                 for _ in range(CFT.ACCUM)]
        losses, fractions = (torch.stack(rows).mean().item() for rows in zip(*draws))
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
        if norm <= 0:
            raise RuntimeError("zero student adapter gradient")
        optimizer.param_groups[0]["lr"] = CFT.LR * min(step / CFT.WARMUP, 1.0)
        optimizer.step()
        complete = step
        photo_cells.append(fractions)
        if step == 1 or step % 10 == 0:
            print(f"UPDATE {step} loss={losses:.6f} grad={norm:.5g} photo={fractions:.4f} "
                  f"seconds={perf_counter() - started:.2f} reserved_gib={CFT.memory()['reserved_gib']:.2f}",
                  flush=True)
        if step in STEPS:
            save(step, PILOT / f"checkpoint-{step:05d}.pt")
        if L.STOP or step % 25 == 0:
            L.atomic_json(photo_cells, PILOT / "photo_fraction.json")
            save(complete, latest)
    if L.STOP:
        raise SystemExit(75)
    if complete != STEPS[-1] or sum(photo_cells) <= 0:
        raise RuntimeError("pilot did not complete with any reliable photo supervision")
    L.atomic_json(CFT.memory() | {"completed": complete, "mean_photo_fraction": float(np.mean(photo_cells)),
                                 "slurm_job": os.environ.get("SLURM_JOB_ID")}, PILOT / "training.json")


def interior(mask):
    return (mask[..., 1:-1, 1:-1] & mask[..., :-2, 1:-1] & mask[..., 2:, 1:-1]
            & mask[..., 1:-1, :-2] & mask[..., 1:-1, 2:])


def laplacian(rgb):
    y = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return (y[..., :-2, 1:-1] + y[..., 2:, 1:-1] + y[..., 1:-1, :-2]
            + y[..., 1:-1, 2:] - 4 * y[..., 1:-1, 1:-1])


def diagnostic_metrics(images, photo, mask):
    if not mask.any() or not interior(mask).any():
        raise ValueError("held-out tick has no usable static hole interior")
    delta = images.astype(np.float32) - photo
    edge = laplacian(images)[:, interior(mask)]
    return {
        "static_hole_pixels": int(mask.sum()), "hole_interior_pixels": int(interior(mask).sum()),
        "photo_mse_by_seed": (delta[:, mask] ** 2).mean(axis=(1, 2)).tolist(),
        "edge_energy_by_seed": (edge ** 2).mean(axis=1).tolist(),
        "mean_image_edge_energy": float((edge.mean(axis=0) ** 2).mean()),
        "seed_high_frequency_variance": float(edge.var(axis=0).mean()),
    }


@torch.no_grad()
def diagnose():
    root = ROOT / "check"
    plan = [json.loads(line) for line in (DIAGNOSTIC_ROOT / "plan.jsonl").read_text().splitlines()]
    scenes = {row["scene"] for row in plan}
    if len(plan) != 2 or len(scenes) != 2 or not scenes <= set(EVAL_DRIVES):
        raise ValueError("expected two held-out eval clips")
    pairs = {row["clip"]: first_frame(DIAGNOSTIC_ROOT / "clips" / f"{row['clip']}.npz", 1) for row in plan}
    live, warm_sha = CFT.build(root, CF.WH)
    expected = CFT.provenance(live, warm_sha)
    seeds = list(range(4))
    rows = {}
    for step in (0, 250):
        sha = load_pilot_weights(live, step, expected)
        for name, (rgb, photo, alpha, moving, _, _) in pairs.items():
            cover = alpha >= KEEP
            holes = ~cover[0] & ~moving[0]
            hole_cells = F.avg_pool2d(torch.from_numpy(holes)[None, None].float(), 8)[0, 0] == 1
            hole_cells = hole_cells.to(live.device)
            if not hole_cells.any():
                raise ValueError(f"{name}: no full static-hole latent cells")
            photo_latent, ctx = CFT.clean_prefix(live, rgb, cover, photo, 0)
            images, latent_mse = [], []
            for seed in seeds:
                noise = torch.randn(photo_latent.shape, generator=torch.Generator().manual_seed(CF.noise_seed(seed, 0)))
                noise = noise.to(live.device, live.dtype)
                flow = live._forward(noise, 1000.0, ctx)
                x0 = (noise.double() - flow.double()).to(flow.dtype)
                latent_mse.append(float((x0.float() - photo_latent.float()).square()[..., hole_cells].mean()))
                live.vs.reset()
                images.append(CF.to_uint8(live.vs.decode(x0))[0])
            images = np.stack(images)
            result = diagnostic_metrics(images, photo[0], holes)
            result.update(checkpoint_sha256=sha, photo_latent_mse_by_seed=latent_mse)
            rows.setdefault(name, {})[str(step)] = result
            tiles = [L.tile(photo[0], "Aligned photo"), L.tile(np.where(cover[0, ..., None], rgb[0], 0), "Control"),
                     L.tile((images.mean(axis=0) + .5).astype(np.uint8), "Four-seed mean")]
            tiles += [L.tile(image, f"Seed {seed}") for seed, image in enumerate(images)]
            tiles.append(L.tile(np.repeat(holes[..., None].astype(np.uint8) * 255, 3, axis=-1), "Static holes"))
            L.grid(tiles, 4, f"{name} | original update {step} | t=1000").save(root / f"{name}-{step:05d}.png")
            print(f"CHECK {name} {step} {json.dumps(result)}", flush=True)
    L.atomic_json({
        "timestep": 1000, "plane": 0, "seeds": seeds, "plan": plan, "clips": rows,
        "photo_mse_units": "RGB intensity squared, range 0–255",
        "edge_units": "squared four-neighbor Laplacian of luminance, range 0–255",
        "seed_high_frequency_variance": "population variance across seeds of signed Laplacian, averaged in static holes",
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }, root / "tiny_check.json")


def evaluate(step):
    root = PILOT / "eval" / f"{step:05d}"
    CFT.evaluate(SimpleNamespace(out=PILOT, wh=CF.WH, step=step))
    report = json.loads((root / "report.json").read_text())
    report["cft2"] = json.loads((PILOT / "training_identity.json").read_text())["cft2"]
    report["slurm_job"] = os.environ.get("SLURM_JOB_ID")
    sprite = CF.E.load_sprite()
    for scene in CF.SCENES:
        drive = CF.E.drive_inputs(scene, sprite)
        rgb, keep = drive["variants"][True]
        control = np.where(keep[..., None], rgb, 0)
        visits = np.flatnonzero(drive["selected"])
        ticks = sorted({0, int(visits[len(visits) // 2]), int(visits[3 * len(visits) // 4])})
        for seed in CF.BIDIR_ARMS:
            path = f"{scene}-seed{seed}.pt"
            current = CFT.read_render(root / path, drive, CF.WH)
            metrics = report["drives"][scene]["seeds"][str(seed)]
            for part, idx in CF.thirds(drive["selected"]).items():
                # Sum true interior pixels across accepted frames, in native resolution.
                count, energy = 0, 0.
                for i in idx:
                    mask = interior(~keep[i])
                    e = laplacian(current[i])[mask]
                    count += e.size
                    energy += float(np.dot(e, e))
                metrics["cf"]["thirds"][part]["hole_edge_energy"] = energy / count if count else None
            base = CFT.read_render(PILOT / "eval/00000" / path, drive, CF.WH) if step else None
            tiles = []
            for tick in ticks:
                tiles.append(L.tile(control[tick], f"Tick {tick} | control"))
                if base is not None:
                    tiles.append(L.tile(base[tick], f"Tick {tick} | update 0"))
                tiles.append(L.tile(current[tick], f"Tick {tick} | update {step}"))
            L.grid(tiles, 3 if step else 2, f"{scene} | seed {seed}").save(root / f"{scene}-seed{seed}.png")
    L.atomic_json(report, root / "report.json")


def self_test():
    alpha = np.full((1, 8, 40), GOOD_ALPHA, np.uint8)
    trust = np.full_like(alpha, GOOD_TRUST)
    seen = np.ones_like(alpha, dtype=bool)
    moving = np.zeros_like(seen)
    alpha[0, 0, 8] -= 1
    trust[0, 0, 16] -= 1
    seen[0, 0, 24] = False
    moving[0, 0, 32] = True
    weight = reliable_cells(alpha, moving, trust, seen)
    assert weight.flatten().tolist() == [True, False, False, False, False]
    z = torch.zeros((1, 16, 1, 1, 5))
    target = training_target(z + 3, z + 1, z + 7, weight)
    assert target[0, 0, 0, 0].tolist() == [2, 7, 7, 7, 7]
    img = np.tile([48, 224], (8, 4)).astype(np.uint8)
    img = np.repeat(img[..., None], 3, axis=-1)
    metrics = diagnostic_metrics(np.stack([img, 255 - img] * 2), img, np.ones((8, 8), bool))
    assert metrics["photo_mse_by_seed"][0] == 0
    assert metrics["mean_image_edge_energy"] < 1e-6 and metrics["seed_high_frequency_variance"] > 0
    print("SELFTEST PASS: native cell gating, region-specific target, seed-specific edge metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("self-test", "check", "train", "eval"))
    parser.add_argument("--step", type=int, choices=STEPS)
    a = parser.parse_args()
    signal.signal(signal.SIGUSR1, L.request_stop)
    if a.mode == "eval":
        if a.step is None:
            parser.error("eval requires --step")
        evaluate(a.step)
    else:
        {"self-test": self_test, "check": diagnose, "train": train}[a.mode]()


if __name__ == "__main__":
    main()
