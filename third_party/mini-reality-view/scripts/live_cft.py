"""Step 2.5: train VACE LoRA with clean causal history, then evaluate free-running CF++."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import live_cf as CF

L = CF.L
STEPS = (0, 250, 500)
ACCUM, WARMUP, LR = 4, 50, 3e-5
FRAMES, PLANES = 17, 5
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16


def pair_files(root):
    split = json.loads(Path("data/temporal_lists.json").read_text())
    held = set(CF.SCENES).union(*(split[k] for k in ("dev", "decision", "final", "dev_features")))
    paths = sorted(p for p in root.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if not paths or any(p.name.split("_")[0] in held for p in paths):
        raise ValueError(f"{root} must contain training clips only")
    return paths


def load_pair(path, wh):
    with np.load(path, allow_pickle=False) as d:
        alpha, rgb, photo, moving = (d[k] for k in ("alpha", "rgb", "target", "moving"))
    if (alpha.ndim != 3 or alpha.shape[0] != FRAMES or moving.shape != alpha.shape
            or rgb.shape != alpha.shape + (3,) or photo.shape != rgb.shape
            or alpha.dtype != np.uint8 or rgb.dtype != np.uint8 or photo.dtype != np.uint8
            or moving.dtype != np.bool_):
        raise ValueError(f"{path}: invalid real-photo pair")
    coverage = alpha >= 26  # uint8 equivalent of the live alpha >= 0.10
    if (rgb.shape[2], rgb.shape[1]) != wh:
        rgb, coverage = CF.resize_control(rgb, coverage, wh)
        photo, moving = CF.resize_control(photo, moving, wh)
    return rgb, coverage, photo, moving


def valid_weight(moving, k):
    # Ignore misaligned moving road users anywhere in the temporal/spatial cell.
    # Real-photo targets supervise visible content and holes with the same rule.
    invalid = torch.from_numpy(moving[CF.chunk_ticks(k)].any(axis=0)).float()
    return 1 - F.max_pool2d(invalid[None, None], 8)[None]


@torch.no_grad()
def clean_prefix(live, rgb, coverage, photo, target):
    live.reset()
    planes = []
    for k in range(target + 1):
        ticks = CF.chunk_ticks(k)
        context = live.packer.pack(k, rgb[ticks], coverage[ticks])
        pixels = torch.from_numpy(photo[ticks]).to(live.device).permute(3, 0, 1, 2)[None]
        clean = live.vs.encode("photo", pixels.float().div_(127.5).sub_(1))
        planes.append((clean, context))
    live.vs.reset()
    for clean, context in planes[:-1]:
        live._forward(clean, 0, context, commit=True)
    return planes[-1]


def backward(live, pair, k, t, generator, accum):
    weight = valid_weight(pair[3], k)
    if not weight.any():
        return None
    x0, context = clean_prefix(live, *pair[:3], k)
    epsilon = torch.randn(x0.shape, generator=generator).to(x0.device)
    noisy = torch.lerp(x0.float(), epsilon, CF.sigma_of(t)).to(live.dtype)
    weight = weight.to(x0.device).expand_as(x0)
    try:
        with live.cv.differentiable_step(**live.forward_kwargs(noisy, t, context)) as pred:
            loss = ((pred.float() - (epsilon - x0.float())).square() * weight).sum() / weight.sum()
            (loss / accum).backward()
        return loss.detach()
    finally:
        live.reset()


def build(root, wh, trainable=False):
    from train_vace_sim import load_codec

    L.check_env()
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("CF++ fine-tune requires native BF16")
    torch.cuda.reset_peak_memory_stats()
    vae = load_codec(DEVICE, DTYPE, disable_mmap=True).eval().requires_grad_(False)
    model, warm_sha = L.load_vace_with_lora(DEVICE, DTYPE, step=3000, trainable=trainable)
    parity = CF.swap_to_cf(model, DEVICE, root)
    if not parity["base_swapped_exactly"] or not parity["vace_branch_unchanged"]:
        raise RuntimeError("backbone swap failed verification")
    text = torch.zeros((1, 1, model.config.text_dim), device=DEVICE, dtype=DTYPE)
    return CF.LiveCF(model, vae, text, DEVICE, wh=wh), warm_sha


def provenance(live, warm_sha):
    return {"kind": "live-cft-v1", "wh": list(live.wh), "warm_sha256": warm_sha,
            "cf_sha256": CF.CF_SHA256, "revision": L.REV, "live": live.config,
            "code_sha256": CF.code_hashes() | {"live_cft.py": L.sha256_file(Path(__file__))}}


def memory():
    return dict(allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30, gpu=L.gpu_label(DEVICE))


def restore_lora(model, weights):
    slots = {k: p for k, p in model.named_parameters() if ".lora_" in k}
    if slots.keys() != weights.keys():
        raise ValueError("checkpoint has different LoRA keys")
    with torch.no_grad():
        for k, p in slots.items():
            if p.shape != weights[k].shape:
                raise ValueError(f"{k}: checkpoint LoRA shape differs")
            p.copy_(weights[k])


def train(a):
    from train_vace_sim import save_checkpoint

    paths = pair_files(a.pairs)
    print(f"DATA {len(paths)} clips from {a.pairs}, {a.wh[0]}x{a.wh[1]}", flush=True)
    live, warm_sha = build(a.out, a.wh, trainable=True)
    identity = provenance(live, warm_sha) | {
        "pairs": str(a.pairs), "pair_count": len(paths),
        "pair_manifest": hashlib.sha256("\n".join(str(p) for p in paths).encode()).hexdigest(),
        "accum": ACCUM, "lr": LR, "warmup": WARMUP, "seed": a.seed,
    }
    live.packer.precompute_zero(PLANES)
    live.packer.zero_caches.clear()
    live.model.train()
    live.model.enable_gradient_checkpointing()
    params = {k: p for k, p in live.model.named_parameters() if p.requires_grad}
    if not params or not all(k.startswith("vace_blocks.") and ".lora_" in k for k in params):
        raise RuntimeError("expected only VACE LoRA trainables")
    optimizer = torch.optim.AdamW(params.values(), lr=LR)
    rng = random.Random(a.seed)
    generator = torch.Generator().manual_seed(a.seed)
    latest = a.out / "resume.pt"
    complete = 0

    def save(step, path):
        save_checkpoint(path, params, optimizer, step, identity, rng, generator)

    if not a.probe:
        gate = json.loads(a.gate.read_text())
        if (gate["identity"] != identity or gate["gpu"] != L.gpu_label(DEVICE)
                or gate["status"] != "pass" or gate["grad_norm_min"] <= 0):
            raise RuntimeError("memory check failed or differs from this pilot configuration")
        milestones = sorted(a.out.glob("checkpoint-*.pt"))
        saved = torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else None
        if milestones and (saved is None or saved["step"] < int(milestones[-1].stem.split("-")[-1])):
            saved = torch.load(milestones[-1], map_location="cpu", weights_only=True)
        if saved is not None:
            if saved["identity"] != identity:
                raise ValueError("resume configuration changed")
            restore_lora(live.model, saved["lora"])
            optimizer.load_state_dict(saved["optimizer"])
            rng.setstate(saved["rng"])
            generator.set_state(saved["generator"])
            complete = saved["step"]
            del saved
        else:
            save(0, a.out / "checkpoint-00000.pt")

    elapsed, norms = [], []
    first = complete + 1
    for step in range(first, 3 if a.probe else STEPS[-1] + 1):
        start = perf_counter()
        draw_state, noise_state = rng.getstate(), generator.get_state()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for attempt in range(80):
            if L.STOP or len(losses) == ACCUM:
                break
            k = PLANES - 1 if a.probe and step == 1 else rng.randrange(PLANES)
            t = rng.choice(live.first if k == 0 else live.later)
            loss = backward(live, load_pair(rng.choice(paths), a.wh), k, t, generator, ACCUM)
            if loss is not None:
                losses.append(loss)
        if L.STOP:
            rng.setstate(draw_state)
            generator.set_state(noise_state)
            break
        if len(losses) != ACCUM:
            raise RuntimeError("too few valid planes for an update")
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
        if norm <= 0:
            raise RuntimeError("zero adapter gradients")
        for group in optimizer.param_groups:
            group["lr"] = LR * min(step / WARMUP, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        complete = step
        elapsed.append(perf_counter() - start)
        norms.append(norm)
        if step == first or step % 10 == 0 or a.probe:
            peak = torch.cuda.max_memory_reserved() / 2**30
            print(f"UPDATE {step} loss={torch.stack(losses).mean().item():.6f} grad={norm:.5g} "
                  f"seconds={elapsed[-1]:.2f} mean={np.mean(elapsed):.2f} reserved_gib={peak:.3f}", flush=True)
        if not a.probe:
            if step in STEPS:
                save(step, a.out / f"checkpoint-{step:05d}.pt")
            if step % 25 == 0:
                save(step, latest)
    if L.STOP:
        if not a.probe:
            save(complete, latest)
        raise SystemExit(75)
    if a.probe:
        stats = memory()
        fits = a.target == "a6000" or stats["reserved_gib"] <= 16
        L.atomic_json(stats | {"identity": identity, "status": "pass" if fits else "over_budget",
                               "update_seconds": elapsed, "grad_norm_min": min(norms),
                               "slurm_job": os.environ.get("SLURM_JOB_ID")}, a.out / "memory.json")
        if not fits:
            raise SystemExit("832×480 exceeds the 16 GiB allocation budget")
    else:
        L.atomic_json(memory() | {"completed": complete, "mean_update_seconds": float(np.mean(elapsed)) if elapsed else None},
                      a.out / "training.json")


def measured(frames, selected, rgb, covered):
    thirds = CF.drift_metrics(frames, selected, rgb, covered)
    for name, idx in CF.thirds(selected).items():
        r, g, b = frames[idx].mean(axis=(0, 1, 2))
        thirds[name]["luminance"] = float(.2126 * r + .7152 * g + .0722 * b)
    return {"late_covered_mae": thirds["late"]["covered_mae"], "thirds": thirds,
            "luminance_drift": thirds["late"]["luminance"] - thirds["early"]["luminance"],
            "saturation_drift": thirds["late"]["saturation"] - thirds["early"]["saturation"]}


def palindrome_metrics(frames, selected):
    n = len(selected)
    visits = np.flatnonzero(selected)
    rows = []
    for part in np.array_split(visits, min(6, len(visits))):
        reverse = 2 * n - 1 - part
        rows.append({"separation_ticks": [int(s) for s in [min(reverse - part), max(reverse - part)]],
                     "pairs": len(part), "mae": float(np.abs(frames[part].astype(np.float32) - frames[reverse]).mean())})
    return rows


def read_render(path, drive, wh, expected=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.equal(saved["ticks"], drive["raw"]["ticks"]):
        raise ValueError(f"{path}: tick timeline differs")
    if not np.array_equal(saved["rendered"].numpy(), drive["selected"]):
        raise ValueError(f"{path}: accepted ticks differ")
    if expected is not None and saved["identity"] != expected:
        raise ValueError(f"{path}: render identity differs")
    frames = saved["rgb"].permute(0, 2, 3, 1).numpy()
    if (frames.shape[2], frames.shape[1]) != wh:
        frames, _ = CF.resize_control(frames, np.zeros(frames.shape[:3], dtype=bool), wh)
    return frames


def render(live, rgb, covered, seed, palindrome=False):
    if palindrome:
        rgb = np.concatenate([rgb, rgb[::-1]])
        covered = np.concatenate([covered, covered[::-1]])
    try:
        out = live.run(rgb, covered, len(rgb), "buffered", seed)
        if out is None:
            raise SystemExit(75)
        return out[0]
    finally:
        live.reset()


def compare_video(path, scene, step, selected, control, rows):
    from PIL import Image

    def frames():
        def thumbnail(frame):
            return np.asarray(Image.fromarray(frame).resize((416, 240), Image.Resampling.LANCZOS))

        for i, shown in L.held_indices(selected):
            layers = []
            for seed, row in rows.items():
                layers.append(L.tile(thumbnail(control[shown]), f"Seed {seed} | Buffered control"))
                for label, images in row:
                    layers.append(L.tile(thumbnail(images[shown]), f"Seed {seed} | {label}"))
            title = f"{scene} | update {step} | tick {i}"
            if i != shown:
                title += f" (holding accepted tick {shown})"
            yield L.grid(layers, 1 + len(next(iter(rows.values()))), title)
    L.write_mp4(frames(), path)


@torch.no_grad()
def evaluate(a):
    from realook_composite import verify_stamp

    checkpoint = a.out / f"checkpoint-{a.step:05d}.pt"
    root = a.out / "eval" / f"{a.step:05d}"
    for arm in CF.BIDIR_ARMS.values():
        for scene in CF.SCENES:
            if not (CF.BIDIR / arm / f"{scene}.pt").is_file():
                raise FileNotFoundError(f"CausVid reference missing: {arm}/{scene}")
    root.mkdir(parents=True, exist_ok=True)
    verify_stamp(CF.E.SPRITE_STAMP)
    live, warm_sha = build(root, a.wh)
    expected = provenance(live, warm_sha)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ckpt["step"] != a.step or not all(ckpt["identity"].get(k) == v for k, v in expected.items()):
        raise ValueError(f"{checkpoint}: checkpoint identity differs")
    restore_lora(live.model, ckpt["lora"])
    del ckpt
    checkpoint_sha = L.sha256_file(checkpoint)
    sprite = CF.E.load_sprite()
    drives = {scene: CF.E.drive_inputs(scene, sprite) for scene in CF.SCENES}
    for scene, drive in drives.items():
        ticks = drive["raw"]["ticks"].tolist()
        if ticks != list(range(ticks[0], ticks[0] + len(ticks))) or drive["selected"].sum() < 3:
            raise ValueError(f"{scene}: invalid timeline or too few accepted frames")
        if a.wh != CF.WH:
            drive["variants"] = {k: CF.resize_control(*v, a.wh) for k, v in drive["variants"].items()}
    causality = CF.stage_causality(live, drives, root)
    live.reset()
    if not causality["pass"]:
        raise RuntimeError(f"checkpoint {a.step}: causality test failed")
    summary = {"step": a.step, "checkpoint_sha256": checkpoint_sha, "identity": expected, "causality_pass": True,
               "covered_mae_units": "0 to 255, accepted ticks, splat coverage outside ego sprite",
               "seed_pairing": "CF++ initial and re-noise draws matched across updates; CausVid seeds are paired by ID",
               "palindrome": "Seed 0, forward then reverse. Grouping, noise and motion direction can differ between visits.",
               "drives": {}}
    keep = CF.E.sprite_keep(sprite)
    if a.wh != CF.WH:
        _, keep = CF.resize_control(np.zeros((1, *keep.shape, 3), np.uint8), keep[None], a.wh)
        keep = keep[0]
    base_path = a.out / "eval" / "00000"
    if a.step:
        base_report = json.loads((base_path / "report.json").read_text())
        base_sha = L.sha256_file(a.out / "checkpoint-00000.pt")
        if base_report["checkpoint_sha256"] != base_sha or base_report["identity"] != expected:
            raise ValueError("step-0 report identity differs")
    for scene, drive in drives.items():
        rgb, coverage = drive["variants"][True]
        splat, splat_covered = drive["variants"][False]
        selected = drive["selected"]
        covered = splat_covered & ~keep[None]
        row = summary["drives"][scene] = {"accepted_ticks": int(selected.sum()), "ticks": len(rgb), "seeds": {}}
        panels = {}
        for seed, arm in CF.BIDIR_ARMS.items():
            path = root / f"{scene}-seed{seed}.pt"
            render_id = {"checkpoint": checkpoint_sha, "seed": seed, "source": drive["source"], "wh": list(a.wh)}
            if path.exists():
                frames = read_render(path, drive, a.wh, render_id)
            else:
                frames = render(live, rgb, coverage, seed)
                L.atomic_torch_save({"ticks": drive["raw"]["ticks"], "rendered": torch.from_numpy(selected),
                                     "identity": render_id, "rgb": torch.from_numpy(frames).permute(0, 3, 1, 2)}, path)
            reference = read_render(CF.BIDIR / arm / f"{scene}.pt", drive, a.wh)
            reference_mae = measured(reference, selected, splat, covered)
            tuned = measured(frames, selected, splat, covered)
            seed_row = row["seeds"][seed] = {"cf": tuned, "causvid": reference_mae}
            panels[seed] = [("CausVid bidirectional", reference)]
            if a.step:
                base = read_render(base_path / path.name, drive, a.wh, render_id | {"checkpoint": base_sha})
                zero = measured(base, selected, splat, covered)
                seed_row["step0"] = zero
                start, now, teacher = [m["late_covered_mae"] for m in (zero, tuned, reference_mae)]
                if all(v is not None for v in (start, now, teacher)) and start > teacher:
                    seed_row["fraction_of_late_mae_gap_closed"] = (start - now) / (start - teacher)
                panels[seed].append(("CF++ update 0", base))
            panels[seed].append((f"CF++ update {a.step}", frames))
        pal = render(live, rgb, coverage, 0, palindrome=True)
        row["palindrome_mae"] = palindrome_metrics(pal, selected)
        n0, n1 = [panels[seed][-1][1] for seed in CF.BIDIR_ARMS]
        row["seed_spread_mae"] = float(np.abs(n0[selected].astype(np.float32) - n1[selected]).mean())
        if a.step:
            row["step0_palindrome_mae"] = base_report["drives"][scene]["palindrome_mae"]
            gaps = [metrics.get("fraction_of_late_mae_gap_closed") for metrics in row["seeds"].values()]
            row["mean_fraction_of_late_mae_gap_closed"] = float(np.mean(gaps)) if None not in gaps else None
        del pal
        compare_video(root / f"{scene}.mp4", scene, a.step, selected, np.where(coverage[..., None], rgb, 0), panels)
        print(f"DRIVE {scene} step={a.step} late_mae "
              f"{[m['cf']['late_covered_mae'] for m in row['seeds'].values()]}", flush=True)
    L.atomic_json(summary | {"memory": memory()}, root / "report.json")


def self_test():
    from copy import deepcopy

    from diffusers import AutoencoderKLWan
    from peft import LoraConfig
    from train_vace_sim import TARGET_MODULES

    torch.set_num_threads(2)
    model = L.tiny_vace()
    # The tiny VACE block's zero-initialized hint would hide upstream gradients.
    model.vace_blocks[0].proj_out.weight.data.normal_(std=0.02)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
    other = deepcopy(model)
    vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                          temperal_downsample=[False, True, True]).eval().requires_grad_(False)
    text = torch.zeros(1, 1, model.config.text_dim)
    plain = CF.LiveCF(model, vae, text, torch.device("cpu"), wh=(32, 32))
    check = CF.LiveCF(other, vae, text, torch.device("cpu"), wh=(32, 32))
    other.enable_gradient_checkpointing()
    rng = np.random.default_rng(12)
    rgb = rng.integers(0, 256, (17, 32, 32, 3), dtype=np.uint8)
    photo = rng.integers(0, 256, rgb.shape, dtype=np.uint8)
    coverage = rng.random(rgb.shape[:3]) > .4
    coverage[:, 8:16, 8:16] = False
    moving = np.zeros_like(coverage)
    moving[6, 1, 1] = True
    pair = rgb, coverage, photo, moving
    weight = valid_weight(moving, 2)
    assert weight.shape == (1, 1, 1, 4, 4)
    assert weight[0, 0, 0, 0, 0] == 0 and weight[0, 0, 0, 1, 1] == 1
    x0, ctx = clean_prefix(check, *pair[:3], 2)
    assert x0.shape == (1, 16, 1, 4, 4)
    assert check.cv.cached_positions() == [0, 1] and all(n == 2 for n in check.cv.appends())
    assert all(not x.requires_grad and x.grad_fn is None for x in check.cv.state.k + check.cv.state.v)
    assert torch.equal(ctx[0, 32:], CF.fold_mask(torch.from_numpy(~coverage[8]).float()))
    changed = rgb.copy()
    changed[9:] = 255 - changed[9:]
    x1, ctx1 = clean_prefix(check, changed, coverage, photo, 2)
    assert torch.equal(ctx, ctx1) and torch.equal(x0, x1)
    for k in (0, 2):
        t = (check.first if k == 0 else check.later)[-1]
        for m in (model, other):
            m.zero_grad(set_to_none=True)
        args = (pair, k, t)
        a = backward(plain, *args, torch.Generator().manual_seed(42), ACCUM)
        b = backward(check, *args, torch.Generator().manual_seed(42), ACCUM)
        assert torch.equal(a, b)
        found = False
        for p, q in zip(model.parameters(), other.parameters()):
            if p.requires_grad:
                assert p.grad is not None and torch.allclose(p.grad, q.grad, atol=2e-7, rtol=1e-5)
                found |= bool(q.grad.abs().sum() > 0)
            else:
                assert p.grad is None and q.grad is None
        assert found
    assert backward(check, (*pair[:3], np.ones_like(moving)), 4, check.later[0], torch.Generator(), ACCUM) is None
    assert not check.cv.cached_positions()
    palindrome = np.concatenate([rgb, rgb[::-1]])
    assert all(row["mae"] == 0 for row in palindrome_metrics(palindrome, np.ones(17, bool)))
    assert measured(rgb, np.ones(17, bool), rgb, coverage)["late_covered_mae"] == 0
    print("SELFTEST PASS: live mask phase, detached clean history, checkpointed LoRA gradient parity, valid holes, drift",
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("self-test", "probe", "train", "eval"))
    p.add_argument("--wh", choices=("832x480", "512x288"), default="832x480")
    p.add_argument("--out", type=Path)
    p.add_argument("--pairs", type=Path, default=CF.RUN / "pairs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", choices=("1g", "a6000"), default="1g")
    p.add_argument("--gate", type=Path)
    p.add_argument("--step", type=int, choices=STEPS)
    a = p.parse_args()
    a.out = a.out or CF.RUN / "live_cft" / a.wh
    a.wh = tuple(map(int, a.wh.split("x")))
    if a.mode == "self-test":
        self_test()
        return
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=True)
    a.probe = a.mode == "probe"
    if a.mode == "eval":
        if a.step is None:
            p.error("eval requires --step")
        evaluate(a)
    elif a.mode == "train" and a.gate is None:
        p.error("train requires --gate")
    else:
        try:
            train(a)
        except torch.cuda.OutOfMemoryError:
            if a.probe:
                L.atomic_json(memory() | {"status": "oom", "slurm_job": os.environ.get("SLURM_JOB_ID")},
                              a.out / "memory.json")
            raise


if __name__ == "__main__":
    main()
