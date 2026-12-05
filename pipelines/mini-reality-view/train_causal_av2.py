"""Causal VACE LoRA training & evaluation directly on Causal Forcing++ (framewise-2step) for AV2 photorealism.

Key algorithmic upgrades over pipelines/mini-reality-view/av2_lora.py:
  1. Trains directly on the frozen Causal Forcing++ 2-step causal backbone using CausalVACE with
     clean causal KV-cache prefixes (planes 0..k-1 committed at t=0) and EXACT inference timesteps.
  2. Prevents L2 regression-to-the-mean blur & moving-object degradation via Reliable-Cell Supervision
     + Frozen Teacher Flow Anchor:
       - High-evidence static cells: supervise toward ground-truth AV2 real photographs (eps - x0_photo).
       - Static hole cells: gentler photo supervision (weight 0.45) + frozen flow anchor (0.55) so holes
         learn AV2 road/sky/building appearance without washing out texture sharpness.
       - Moving / misaligned cells: anchor to frozen Causal Forcing++ teacher flow (adapter disabled),
         preserving crisp moving-vehicle generation and preventing causal drift.
  3. Trains at 640x368 (matching real-time >=10 FPS deployment) with clean morphological coverage masks
     matching FastAV2Frontend and 50% chase-hole augmentation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
from peft import LoraConfig
from PIL import Image, ImageDraw, ImageFont

import train_vace_sim as ref
from causal_vace_rt import (
    CausalVACE, StreamWanVAE, ControlPackerRT, RealTimeVACE,
    load_backbone_weights, load_vace_lora, build_vae,
    CF_SHIFT, CF_FIRST_STEPS, CF_LATER_STEPS, cf_warp, cf_sigma, chunk_ticks,
)

DTYPE = torch.bfloat16
FRAMES = 17
PLANES = 5
KEEP_U8 = 26       # alpha >= 0.10
RELIABLE_U8 = 102  # alpha >= 0.40 -> strong splat geometric evidence


def clean_coverage_mask(alpha_u8: np.ndarray, chase_alpha_u8: np.ndarray | None = None,
                        augment_holes: bool = False) -> np.ndarray:
    """Match FastAV2Frontend's morphological coverage cleanup on numpy [F, H, W] uint8 alpha."""
    cov = alpha_u8 >= KEEP_U8
    if augment_holes and chase_alpha_u8 is not None:
        cov = cov & (chase_alpha_u8 >= KEEP_U8)
    # 3x3 closing where alpha >= 10 (0.04) + isolated-dot suppression
    t_cov = torch.from_numpy(cov).float()[:, None]
    t_alpha = torch.from_numpy(alpha_u8)
    closed = -F.max_pool2d(-F.max_pool2d(t_cov, 3, stride=1, padding=1), 3, stride=1, padding=1)[:, 0]
    cov_t = (closed > 0.5) & (t_alpha >= 10)
    dens = F.avg_pool2d(cov_t.float()[:, None], 5, stride=1, padding=2)[:, 0]
    return (cov_t & (dens >= 0.28)).numpy()


def resize_clip(arr: np.ndarray, wh: tuple[int, int], is_mask: bool = False) -> np.ndarray:
    W, H = wh
    if (arr.shape[2], arr.shape[1]) == (W, H):
        return arr
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_CUBIC
    dtype = arr.dtype
    src = arr.astype(np.uint8) if dtype == np.bool_ else arr
    out = np.stack([cv2.resize(f, (W, H), interpolation=interp) for f in src], axis=0)
    return out.astype(bool) if dtype == np.bool_ else out


@torch.inference_mode()
def cmd_encode(args):
    W, H = map(int, args.wh.split("x"))
    device = torch.device("cuda")
    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=DTYPE,
                                               local_files_only=True).to(device).eval()
    vs = StreamWanVAE(vae_off, device)
    packer = ControlPackerRT(vs, (W, H))
    packer.precompute_zero(PLANES + 2)

    files = sorted(p for p in args.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if args.max_clips:
        files = files[:args.max_clips]
    if not files:
        raise ValueError(f"No .npz pairs found in {args.pairs}")
    args.out.mkdir(parents=True, exist_ok=True)

    done = skipped = 0
    t0 = perf_counter()
    for i, path in enumerate(files):
        dst = args.out / f"{path.stem}.pt"
        if dst.exists():
            done += 1
            continue
        with np.load(path, allow_pickle=False) as d:
            rgb = resize_clip(d["rgb"], (W, H), is_mask=False)
            target = resize_clip(d["target"], (W, H), is_mask=False)
            alpha = resize_clip(d["alpha"], (W, H), is_mask=True)
            moving = resize_clip(d["moving"].astype(bool), (W, H), is_mask=True)
            chase_alpha = resize_clip(d["chase_alpha"], (W, H), is_mask=True) if "chase_alpha" in d.files else None
            meta = json.loads(str(d["meta"]))

        augment = (not args.validation) and (random.Random(f"causal:{args.seed}:{path.stem}").random() < 0.5)
        cov = clean_coverage_mask(alpha, chase_alpha, augment_holes=augment)

        # Build causal 5-plane latent tensors (plane 0 = tick 0, plane k = ticks 4k-3..4k)
        vs.reset()
        x0s, ctxs, w_rels, w_holes, w_stats = [], [], [], [], []
        for k in range(PLANES):
            ticks = chunk_ticks(k)
            ctx_k = packer.pack_numpy(k, rgb[ticks], cov[ticks])  # [1, 96, 1, H/8, W/8]
            photo_t = torch.from_numpy(np.ascontiguousarray(target[ticks])).to(device).permute(3, 0, 1, 2)[None]
            x0_k = vs.encode("photo", photo_t.float().div_(127.5).sub_(1.0))  # [1, 16, 1, H/8, W/8]

            # Per-plane spatial cell masks at 1/8 resolution
            mov_any = torch.from_numpy(moving[ticks].any(axis=0)).float()[None, None]
            static_cell = (F.max_pool2d(mov_any, 8) == 0)  # [1, 1, H/8, W/8] bool

            # High splat evidence: majority of 8x8 patch has alpha >= RELIABLE_U8 and is covered
            rel_px = ((alpha[ticks] >= RELIABLE_U8) & cov[ticks]).mean(axis=0).astype(np.float32)
            rel_cell = (F.avg_pool2d(torch.from_numpy(rel_px)[None, None], 8) >= 0.65) & static_cell

            # Static hole cell: static & uncovered
            hole_px = (~cov[ticks]).mean(axis=0).astype(np.float32)
            hole_cell = (F.avg_pool2d(torch.from_numpy(hole_px)[None, None], 8) >= 0.5) & static_cell

            x0s.append(x0_k[0, :, 0].cpu())        # [16, h, w]
            ctxs.append(ctx_k[0, :, 0].cpu())      # [96, h, w]
            w_rels.append(rel_cell[0, 0])          # [h, w] bool
            w_holes.append(hole_cell[0, 0])        # [h, w] bool
            w_stats.append(static_cell[0, 0])      # [h, w] bool

        w_stat_all = torch.stack(w_stats, dim=0)  # [5, h, w]
        if not w_stat_all.any():
            skipped += 1
            continue

        payload = dict(
            x0=torch.stack(x0s, dim=0),             # [5, 16, h, w] bf16
            ctx=torch.stack(ctxs, dim=0),           # [5, 96, h, w] bf16
            w_rel=torch.stack(w_rels, dim=0),       # [5, h, w] bool
            w_hole=torch.stack(w_holes, dim=0),     # [5, h, w] bool
            w_stat=w_stat_all,                      # [5, h, w] bool
            wh=[W, H],
            log_id=meta["log_id"],
            augment=augment,
        )
        tmp = dst.with_suffix(".partial")
        torch.save(payload, tmp)
        tmp.replace(dst)
        done += 1
        if (i + 1) % 50 == 0 or (i + 1) == len(files):
            dt = perf_counter() - t0
            print(f"Encoded {done}/{len(files)} (skipped {skipped}) @ {W}x{H} in {dt:.1f}s ({done/max(dt,1e-3):.1f} clips/s)", flush=True)


def load_causal_cache(folder: Path, wh: tuple[int, int]):
    W, H = wh
    items = []
    for p in sorted(folder.glob("*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        if tuple(d["wh"]) != (W, H):
            raise ValueError(f"{p}: expected {W}x{H}, got {d['wh']}")
        items.append((p.stem, d))
    if not items:
        raise ValueError(f"No encoded causal clips in {folder}")
    return items


def causal_loss_step(
    cv: CausalVACE,
    model: WanVACETransformer3DModel,
    text: torch.Tensor,
    scales: torch.Tensor,
    clip: dict,
    k: int,
    t_val: float,
    generator: torch.Generator,
    hole_photo_w: float = 0.45,
    anchor_w: float = 0.55,
    use_anchor: bool = True,
    backward_div: float | None = None,
):
    """Run clean KV prefix 0..k-1, compute frozen teacher anchor (adapters off), then trainable causal step."""
    device = text.device
    dtype = text.dtype
    x0_all = clip["x0"].to(device=device, dtype=dtype)     # [5, 16, h, w]
    ctx_all = clip["ctx"].to(device=device, dtype=dtype)   # [5, 96, h, w]

    # 1. Commit clean causal prefix 0..k-1 into KV cache (no grad, current adapters active -> matches inference!)
    cv.reset()
    t_zero = torch.tensor([0.0], dtype=torch.float32, device=device)
    with torch.no_grad():
        for j in range(k):
            cv.commit(
                hidden_states=x0_all[j:j+1].permute(1, 0, 2, 3)[None],  # [1, 16, 1, h, w]
                timestep=t_zero,
                encoder_hidden_states=text,
                control_hidden_states=ctx_all[j:j+1].permute(1, 0, 2, 3)[None],
                control_hidden_states_scale=scales,
            )

    x0_k = x0_all[k:k+1].permute(1, 0, 2, 3)[None]    # [1, 16, 1, h, w]
    ctx_k = ctx_all[k:k+1].permute(1, 0, 2, 3)[None]  # [1, 96, 1, h, w]
    sigma = cf_sigma(t_val, CF_SHIFT)
    eps = torch.randn(x0_k.shape, generator=generator, device=device, dtype=torch.float32)
    noisy = torch.lerp(x0_k.float(), eps, sigma).to(dtype)
    v_photo = eps - x0_k.float()
    tt = torch.tensor([float(t_val)], dtype=torch.float32, device=device)

    # 2. Frozen teacher flow on the SAME clean KV cache (adapters temporarily disabled -> zero extra VRAM!)
    w_rel = clip["w_rel"][k].to(device=device)[None, None, None]    # [1, 1, 1, h, w]
    w_hole = clip["w_hole"][k].to(device=device)[None, None, None]
    w_stat = clip["w_stat"][k].to(device=device)[None, None, None]

    if use_anchor:
        with torch.no_grad():
            model.disable_adapters()
            v_ref = cv.step(
                hidden_states=noisy, timestep=tt, encoder_hidden_states=text,
                control_hidden_states=ctx_k, control_hidden_states_scale=scales,
            ).float()
            model.enable_adapters()
    else:
        v_ref = None

    # Build target & per-cell weights:
    #   - reliable static cells (high splat coverage, not moving): pure real photo target (weight 1.0)
    #   - remaining static covered cells (medium alpha, not moving): photo target (weight 0.6) + anchor (0.4)
    #   - static hole cells: photo target (hole_photo_w) + anchor (1 - hole_photo_w) -> sharp AV2 completion!
    #   - moving / dynamic cells: pure frozen CF++ teacher flow (anchor_w) -> crisp moving vehicles, no blur!
    w_med = w_stat & (~w_rel) & (~w_hole)
    w_dyn = ~w_stat

    if use_anchor:
        target = torch.where(
            w_rel, v_photo,
            torch.where(
                w_med, 0.60 * v_photo + 0.40 * v_ref,
                torch.where(
                    w_hole, hole_photo_w * v_photo + (1.0 - hole_photo_w) * v_ref,
                    v_ref,
                ),
            ),
        )
        cell_weight = torch.where(
            w_rel, torch.tensor(1.0, device=device),
            torch.where(
                w_med, torch.tensor(0.85, device=device),
                torch.where(
                    w_hole, torch.tensor(0.80, device=device),
                    torch.tensor(anchor_w, device=device),
                ),
            ),
        )
    else:
        target = v_photo
        cell_weight = w_stat.float()

    # 3. Trainable causal step! Backward MUST run inside differentiable_step so gradient checkpointing
    # recomputation still sees st.mode == "grad" and active rotary embeddings / KV cache.
    with cv.differentiable_step(
        hidden_states=noisy, timestep=tt, encoder_hidden_states=text,
        control_hidden_states=ctx_k, control_hidden_states_scale=scales,
    ) as pred:
        err = (pred.float() - target).square()
        denom = (cell_weight.sum() * pred.size(1)).clamp(min=1.0)
        loss = (err * cell_weight).sum() / denom
        if backward_div is not None:
            (loss / backward_div).backward()
        with torch.no_grad():
            stat_err = ((pred.float() - v_photo).square() * w_stat.float()).sum() / (w_stat.float().sum() * pred.size(1)).clamp(min=1.0)
    return loss.detach(), stat_err.detach()


def cmd_train(args):
    W, H = map(int, args.wh.split("x"))
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    train_clips = load_causal_cache(args.cache, (W, H))
    val_clips = load_causal_cache(args.val_cache, (W, H)) if args.val_cache else []
    print(f"Loaded {len(train_clips)} train clips, {len(val_clips)} val clips @ {W}x{H}", flush=True)

    model = WanVACETransformer3DModel.from_pretrained(args.vace, subfolder="transformer",
                                                       torch_dtype=DTYPE, local_files_only=True).to(device)
    n_swapped = load_backbone_weights(model, args.backbone)
    print(f"Swapped {n_swapped} base tensors from {args.backbone.name}", flush=True)

    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=ref.TARGET_MODULES))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert params and all(n.startswith("vace_blocks.") and ".lora_" in n for n in params)
    for p in params.values():
        p.data = p.data.float()
    print(f"Trainable VACE LoRA (rank={args.rank}): {sum(p.numel() for p in params.values())/1e6:.2f}M params", flush=True)

    model.enable_gradient_checkpointing()
    cv = CausalVACE(model, sink=1, window=4, rope="cache", fast_cross_attn=False)

    text = torch.zeros((1, 1, model.config.text_dim), device=device, dtype=DTYPE)
    scales = torch.full((len(model.config.vace_layers),), float(args.scale), dtype=DTYPE, device=device)

    first_ts = cf_warp(CF_FIRST_STEPS, CF_SHIFT)
    later_ts = cf_warp(CF_LATER_STEPS, CF_SHIFT)
    print(f"Causal timesteps: plane 0 -> {[round(t,1) for t in first_ts]}, planes 1..4 -> {[round(t,1) for t in later_ts]}", flush=True)

    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"

    def save_ckpt(step: int):
        path = args.out / f"checkpoint-{step:05d}.pt"
        payload = dict(
            step=step,
            lora={k: p.detach().cpu() for k, p in params.items()},
            lora_rank=args.rank,
            lora_alpha=args.rank,
            target_modules=ref.TARGET_MODULES,
            wh=[W, H],
            scale=args.scale,
            backbone=str(args.backbone.name),
            kind="causal-cf2-vace-lora-v1",
        )
        tmp = path.with_suffix(".partial")
        torch.save(payload, tmp)
        tmp.replace(path)
        print(f"Saved {path}", flush=True)

    @torch.no_grad()
    def eval_val(step: int):
        if not val_clips:
            return None
        model.eval()
        vgen = torch.Generator(device=device).manual_seed(7341)
        tot_loss, tot_stat, count = 0.0, 0.0, 0
        for _, clip in val_clips[:16]:
            for k, t_val in ((0, first_ts[1]), (2, later_ts[0]), (4, later_ts[1])):
                l, se = causal_loss_step(cv, model, text, scales, clip, k, t_val, vgen,
                                         hole_photo_w=args.hole_w, anchor_w=args.anchor_w, use_anchor=True)
                tot_loss += l.item()
                tot_stat += se.item()
                count += 1
        cv.reset()
        model.train()
        row = dict(event="val", step=step, val_loss=round(tot_loss / count, 5), val_static_mse=round(tot_stat / count, 5))
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        return row

    eval_val(0)
    t_start = perf_counter()
    order = []

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        # Linear warmup + cosine decay to 15% of peak lr
        if step <= args.warmup:
            lr = args.lr * (step / max(1, args.warmup))
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in optimizer.param_groups:
            g["lr"] = lr

        acc_loss, acc_stat = 0.0, 0.0
        for _ in range(args.grad_accum):
            if not order:
                order = list(range(len(train_clips)))
                rng.shuffle(order)
            _, clip = train_clips[order.pop()]
            # Sample plane k in 0..4 (slightly favoring k>=1 since steady inference is k>=1)
            k = rng.choices([0, 1, 2, 3, 4], weights=[0.22, 0.195, 0.195, 0.195, 0.195])[0]
            t_val = rng.choice(first_ts if k == 0 else later_ts)
            loss, stat_err = causal_loss_step(
                cv, model, text, scales, clip, k, t_val, gen,
                hole_photo_w=args.hole_w, anchor_w=args.anchor_w, use_anchor=True,
                backward_div=float(args.grad_accum),
            )
            cv.reset()
            acc_loss += loss.item() / args.grad_accum
            acc_stat += stat_err.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0).item()
        optimizer.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed = perf_counter() - t_start
            row = dict(
                event="train", step=step, loss=round(acc_loss, 5), static_mse=round(acc_stat, 5),
                grad_norm=round(grad_norm, 4), lr=round(lr, 7),
                s_per_step=round(elapsed / step, 2),
                vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            with metrics_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt(step)
            eval_val(step)


@torch.inference_mode()
def cmd_eval_photo(args):
    """Evaluate free-running causal generation on held-out AV2 validation photos (PSNR, SSIM, sharpness, visuals)."""
    W, H = map(int, args.wh.split("x"))
    device = torch.device("cuda")
    files = sorted(p for p in args.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))[:args.max_clips]
    if not files:
        raise ValueError(f"No pairs in {args.pairs}")

    model = WanVACETransformer3DModel.from_pretrained(args.vace, subfolder="transformer",
                                                       torch_dtype=DTYPE, local_files_only=True).to(device).eval()
    if args.lora is not None:
        model, _ = load_vace_lora(model, args.lora, merge=True)
    load_backbone_weights(model, args.backbone)
    vs = build_vae(args.vace, vae_mode=args.vae_mode, device=device, dtype=DTYPE)
    rt = RealTimeVACE(model, vs, wh=(W, H), scale=args.scale, sink=1, window=4, fp8=args.fp8, compile_blocks=False)

    tot_pix = tot_abs = tot_sq = 0
    hole_pix = hole_abs = hole_sq = 0
    sharp_pred, sharp_gt = [], []
    per_clip = []
    preview_rows = []

    for path in files:
        with np.load(path, allow_pickle=False) as d:
            rgb = resize_clip(d["rgb"], (W, H), is_mask=False)
            target = resize_clip(d["target"], (W, H), is_mask=False)
            alpha = resize_clip(d["alpha"], (W, H), is_mask=True)
            moving = resize_clip(d["moving"].astype(bool), (W, H), is_mask=True)
        cov = clean_coverage_mask(alpha, None, augment_holes=False)
        pred, _ = rt.run_sequence(rgb, cov, control="buffered", noise_id=args.seed, timer=False)

        static = ~moving
        holes = static & (~cov)
        diff = pred[static].astype(np.int32) - target[static].astype(np.int32)
        tot_pix += diff.shape[0]
        tot_abs += int(np.abs(diff).sum())
        tot_sq += int((diff * diff).sum())
        c_psnr = 10 * math.log10(255**2 / max((diff * diff).mean(), 1e-9))

        hdiff = pred[holes].astype(np.int32) - target[holes].astype(np.int32)
        if hdiff.shape[0]:
            hole_pix += hdiff.shape[0]
            hole_abs += int(np.abs(hdiff).sum())
            hole_sq += int((hdiff * hdiff).sum())

        # Laplacian variance sharpness ratio (higher closer to 1.0 = less over-smoothed!)
        mid = len(pred) // 2
        g_p = cv2.cvtColor(pred[mid], cv2.COLOR_RGB2GRAY)
        g_t = cv2.cvtColor(target[mid], cv2.COLOR_RGB2GRAY)
        sp = float(cv2.Laplacian(g_p, cv2.CV_64F).var())
        st = float(cv2.Laplacian(g_t, cv2.CV_64F).var())
        sharp_pred.append(sp)
        sharp_gt.append(st)

        per_clip.append(dict(clip=path.stem, static_psnr_db=round(c_psnr, 3), sharpness_ratio=round(sp / max(st, 1e-6), 3)))
        if len(preview_rows) < 6:
            preview_rows.append((path.stem, target[mid], np.where(cov[mid][..., None], rgb[mid], 0), pred[mid]))

    psnr_static = 10 * math.log10(255**2 / (tot_sq / (3 * tot_pix)))
    psnr_holes = 10 * math.log10(255**2 / (hole_sq / (3 * hole_pix))) if hole_pix else 0.0
    mae_static = tot_abs / (3 * tot_pix)
    sharp_ratio = float(np.mean(sharp_pred) / max(np.mean(sharp_gt), 1e-6))

    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(
        wh=[W, H], lora=str(args.lora) if args.lora else None, scale=args.scale,
        vae_mode=args.vae_mode, fp8=args.fp8, clips=len(files),
        static_psnr_db=round(psnr_static, 3),
        static_holes_psnr_db=round(psnr_holes, 3),
        static_mae=round(mae_static, 3),
        sharpness_ratio_vs_gt=round(sharp_ratio, 3),
        per_clip=per_clip,
    )
    (args.out / "eval_photo.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Save visual triptych (GT | Control | Pred)
    canvas = Image.new("RGB", (3 * W, len(preview_rows) * (H + 24)), "#111317")
    draw = ImageDraw.Draw(canvas)
    for r, (name, gt_im, ct_im, pr_im) in enumerate(preview_rows):
        y = r * (H + 24)
        draw.text((8, y + 4), f"{name} | GT / Control / Causal Pred", fill="white")
        for c, im in enumerate((gt_im, ct_im, pr_im)):
            canvas.paste(Image.fromarray(im), (c * W, y + 24))
    canvas.save(args.out / "eval_frames.jpg", quality=92)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_clip"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode")
    p_enc.add_argument("--pairs", type=Path, required=True)
    p_enc.add_argument("--out", type=Path, required=True)
    p_enc.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    p_enc.add_argument("--wh", type=str, default="640x368")
    p_enc.add_argument("--validation", action="store_true")
    p_enc.add_argument("--max-clips", type=int, default=0)
    p_enc.add_argument("--seed", type=int, default=0)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--cache", type=Path, required=True)
    p_tr.add_argument("--val-cache", type=Path, default=None)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    p_tr.add_argument("--backbone", type=Path, default=Path("/work/models/cf/framewise-2step.pt"))
    p_tr.add_argument("--wh", type=str, default="640x368")
    p_tr.add_argument("--rank", type=int, default=32)
    p_tr.add_argument("--steps", type=int, default=400)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--lr", type=float, default=4e-5)
    p_tr.add_argument("--warmup", type=int, default=40)
    p_tr.add_argument("--save-every", type=int, default=100)
    p_tr.add_argument("--scale", type=float, default=1.15)
    p_tr.add_argument("--hole-w", type=float, default=0.45)
    p_tr.add_argument("--anchor-w", type=float, default=0.55)
    p_tr.add_argument("--seed", type=int, default=0)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--pairs", type=Path, required=True)
    p_ev.add_argument("--out", type=Path, required=True)
    p_ev.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    p_ev.add_argument("--backbone", type=Path, default=Path("/work/models/cf/framewise-2step.pt"))
    p_ev.add_argument("--lora", type=Path, default=None)
    p_ev.add_argument("--wh", type=str, default="640x368")
    p_ev.add_argument("--vae-mode", choices=("official", "hybrid", "tae"), default="hybrid")
    p_ev.add_argument("--scale", type=float, default=1.15)
    p_ev.add_argument("--fp8", action="store_true")
    p_ev.add_argument("--max-clips", type=int, default=12)
    p_ev.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    torch.set_num_threads(4)
    {"encode": cmd_encode, "train": cmd_train, "eval": cmd_eval_photo}[args.cmd](args)
