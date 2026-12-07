"""Stage 4: Stage-2 Joint DiT LoRA + SR-832 Head Adversarial & High-Frequency Sharpness Refinement."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from mrv.wan_cond import vae_stats
from realitylens.engine import StreamLightTAE, TARGET_REGEX_45BLK, load_backbone_weights, load_vace_lora, save_lora
from realitylens.training import (
    DrivingResNetPerceptual,
    HD832SR2StepDataset,
    MultiScalePatchD,
    decode_clip_sr_differentiable,
    encode_clip_differentiable,
    laplacian_highfreq_loss,
    local_sharpness_matching_loss,
    run_2step_student,
    sobel_grad,
)

# Reuse exact noise/context/eval helpers from Stage 3
import importlib.util as _ilu

_s3_spec = _ilu.spec_from_file_location("stage3", Path(__file__).with_name("04_distill_2step_sr832.py"))
_s3 = _ilu.module_from_spec(_s3_spec)
_s3_spec.loader.exec_module(_s3)

DTYPE = torch.bfloat16
LAT_WH = (640, 368)
OUT_WH = (832, 480)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--backbone", type=Path, default=Path("/work/generator.pt"))
    parser.add_argument("--base-lora", type=Path, required=True)
    parser.add_argument("--stage1-lora", type=Path, required=True)
    parser.add_argument("--tae-path", type=Path, required=True)
    parser.add_argument("--depth-net", type=Path, default=Path("/work/models/df/depth_net.pth"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache640", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-dit", type=float, default=1.5e-5)
    parser.add_argument("--lr-sr", type=float, default=3.0e-4)
    parser.add_argument("--lr-d", type=float, default=2.0e-4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--scale", type=float, default=1.3)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    vae_off = AutoencoderKLWan.from_pretrained(args.vace, subfolder="vae", torch_dtype=DTYPE, local_files_only=True).to(device).eval()
    mean, std = vae_stats(vae_off, device)
    del vae_off
    torch.cuda.empty_cache()

    tae = StreamLightTAE(args.tae_path, mean, std, device=device, dtype=torch.float32, out_wh=OUT_WH)
    assert tae.sr_head is not None
    for p in tae.parameters():
        p.requires_grad_(False)
    for p in tae.sr_head.parameters():
        p.requires_grad_(True)
    for layer in list(tae.decoder)[-3:]:
        for p in layer.parameters():
            p.requires_grad_(True)
    sr_trainable = [p for p in tae.parameters() if p.requires_grad]

    with torch.no_grad():
        with torch.autocast("cuda", dtype=DTYPE):
            zero_lat = encode_clip_differentiable(tae, torch.zeros((1, 3, 17, LAT_WH[1], LAT_WH[0]), device=device)).permute(1, 0, 2, 3)[None].to(DTYPE)

    model = WanVACETransformer3DModel.from_pretrained(args.vace, subfolder="transformer", torch_dtype=DTYPE, local_files_only=True).to(device)
    model, _ = load_vace_lora(model, args.base_lora, merge=True)
    load_backbone_weights(model, args.backbone, prefer_key="generator")
    model, _ = load_vace_lora(model, args.stage1_lora, merge=False, trainable=True)
    dit_trainable = [p for p in model.parameters() if p.requires_grad]
    for p in dit_trainable:
        p.data = p.data.float()

    percep = DrivingResNetPerceptual(args.depth_net, device)
    disc = MultiScalePatchD().to(device)
    text = torch.zeros((1, 1, model.config.text_dim), dtype=DTYPE, device=device)
    scales = torch.full((len(model.config.vace_layers),), float(args.scale), dtype=DTYPE, device=device)

    train_loader = DataLoader(HD832SR2StepDataset(sorted((args.data / "train").glob("*.pt")), args.cache640), batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(HD832SR2StepDataset(sorted((args.data / "val").glob("*.pt")), args.cache640), batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    args.out.mkdir(parents=True, exist_ok=True)
    ev0 = _s3.evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid=args.out / "eval_step000.jpg")
    print(f"[STAGE-2 STEP 000] {json.dumps(ev0)}", flush=True)

    opt_g = torch.optim.AdamW([
        {"params": dit_trainable, "lr": args.lr_dit},
        {"params": sr_trainable, "lr": args.lr_sr},
    ], betas=(0.5, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-6)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=2e-5)

    t0, data_iter, history, best_score = perf_counter(), iter(train_loader), [dict(step=0, **ev0)], 1e9
    lh, lw, gan_warmup = LAT_WH[1] // 8, LAT_WH[0] // 8, 6

    for step in range(1, args.steps + 1):
        model.train()
        tae.sr_head.train()
        disc.train()
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        lg_s = ld_s = 0.0

        for acc_i in range(args.grad_accum):
            try:
                ctrl_rgb, mask_f, z_teach, rgb_teach, rgb_real, seed_id = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                ctrl_rgb, mask_f, z_teach, rgb_teach, rgb_real, seed_id = next(data_iter)

            ctrl_rgb, mask_f = ctrl_rgb.to(device, non_blocking=True), mask_f[0].to(device, non_blocking=True)
            z_teach = z_teach.to(device, non_blocking=True)
            rgb_teach, rgb_real = rgb_teach[0].to(device, non_blocking=True), rgb_real[0].to(device, non_blocking=True)

            ctx_tae = _s3.build_tae_ctx(tae, ctrl_rgb, mask_f, zero_lat)
            x_init, eps1 = _s3.make_noise(int(seed_id.item()), lh, lw, device)
            prev_clean = z_teach[:, :, :1] if ((step + acc_i) % 2 == 1) else None
            sub = torch.linspace(0, 16, 6, device=device).long()

            x0_s = run_2step_student(model, x_init, eps1, ctx_tae, text, scales, prev_clean=prev_clean, use_ckpt=True)
            with torch.autocast("cuda", dtype=DTYPE):
                pred_rgb = torch.utils.checkpoint.checkpoint(
                    lambda z: decode_clip_sr_differentiable(tae, z, out_hw=(OUT_WH[1], OUT_WH[0])),
                    x0_s[0].permute(1, 0, 2, 3),
                    use_reentrant=False,
                )
                pred_c = pred_rgb.clamp(0.0, 1.0)
                gx_p, gy_p = sobel_grad(pred_c[sub])
                gx_g, gy_g = sobel_grad(rgb_teach[sub])
                loss_g = (
                    0.20 * F.l1_loss(x0_s, z_teach)
                    + 0.35 * F.l1_loss(pred_rgb[sub], rgb_teach[sub])
                    + 1.35 * percep(pred_c[sub], rgb_teach[sub])
                    + 0.55 * (F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g))
                    + 1.00 * laplacian_highfreq_loss(pred_c[sub], rgb_teach[sub])
                    + 0.85 * local_sharpness_matching_loss(pred_c[sub], rgb_teach[sub])
                )
                if step > gan_warmup:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    ramp = min(1.0, (step - gan_warmup) / 14.0)
                    (f1, f2), (ff1, ff2) = disc(pred_c[sub] * 2.0 - 1.0)
                    with torch.no_grad():
                        _, (rf1, rf2) = disc(rgb_teach[sub] * 2.0 - 1.0)
                    l_adv = -0.5 * (f1.mean() + f2.mean())
                    l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff1, rf1)) / len(ff1) + sum(F.l1_loss(a, b) for a, b in zip(ff2, rf2)) / len(ff2)
                    loss_g = loss_g + ramp * (0.14 * l_adv + 0.45 * l_fm)

            (loss_g / args.grad_accum).backward()
            if step > gan_warmup:
                for p in disc.parameters():
                    p.requires_grad_(True)
            lg_s += loss_g.item() / args.grad_accum

            real_ref = rgb_real[sub] if ((step + acc_i) % 2 == 0) else rgb_teach[sub]
            with torch.autocast("cuda", dtype=DTYPE):
                (r1, r2), _ = disc(real_ref * 2.0 - 1.0)
                (f1, f2), _ = disc(pred_c[sub].detach() * 2.0 - 1.0)
                loss_d = 0.5 * (F.relu(1.0 - r1).mean() + F.relu(1.0 + f1).mean() + F.relu(1.0 - r2).mean() + F.relu(1.0 + f2).mean())
            (loss_d / args.grad_accum).backward()
            ld_s += loss_d.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(dit_trainable + sr_trainable, 1.0)
        opt_g.step()
        sched_g.step()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        sched_d.step()

        if step % 10 == 0 or step == 1:
            print(f"step {step:03d}/{args.steps} lg={lg_s:.4f} ld={ld_s:.4f} elapsed={perf_counter()-t0:.1f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = _s3.evaluate(model, tae, percep, val_loader, zero_lat, text, scales, device, save_grid=args.out / f"eval_step{step:03d}.jpg")
            print(f"[EVAL step {step:03d}] {json.dumps(ev)}", flush=True)
            history.append(dict(step=step, **ev))
            meta = dict(step=step, lora_alpha=args.rank, target_modules=TARGET_REGEX_45BLK, student_steps=[1000, 522], scale=args.scale, wh=list(LAT_WH), out_wh=list(OUT_WH), **ev)
            save_lora(model, args.out / f"v4_joint_lora_s{step:03d}.pt", meta)
            sd_tae = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in tae.state_dict().items()}
            save_file(sd_tae, str(args.out / f"v4_joint_tae_s{step:03d}.safetensors"))
            sc = ev["val_percep_vs_teacher"] - 0.06 * min(ev["val_lap_pred"] / 600.0, 1.0)
            if sc < best_score:
                best_score = sc
                save_lora(model, args.out / "v4_joint_lora_best.pt", meta)
                save_file(sd_tae, str(args.out / "v4_joint_tae_best.safetensors"))

    (args.out / "v4_joint_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"DONE STAGE-2 JOINT REFINEMENT in {perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
