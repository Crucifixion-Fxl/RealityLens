"""Stage 1: Build native 832x480 offline 3-step teacher + true-HD (1550x2048 -> 832x480) AV2 camera dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from diffusers import WanVACETransformer3DModel

from realitylens.engine import StreamingCausVidRT, build_vae, chunk_ticks, load_backbone_weights, load_vace_lora
from realitylens.frontend import AV2FramePrefetcher, FastAV2Frontend, find_synced_10hz_clips, load_real_hd_front

EXCLUDED_LOGS = {"d5fa4d54-74ba-369c-a758-636441ad7f07"}
WH = (832, 480)
FRAMES = 17


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--av2-root", type=Path, default=Path("/av2_train"))
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--backbone", type=Path, default=Path("/work/generator.pt"))
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-drives", type=int, default=40)
    parser.add_argument("--val-drives", type=int, default=3)
    parser.add_argument("--clips-per-drive", type=int, default=2)
    parser.add_argument("--view", choices=("aerial", "tpv"), default="aerial")
    parser.add_argument("--scale", type=float, default=None)
    args = parser.parse_args()
    scale_val = (1.0 if args.view == "aerial" else 1.3) if args.scale is None else float(args.scale)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cudnn.benchmark = True

    drives = []
    for d in sorted(args.av2_root.iterdir()):
        if d.name in EXCLUDED_LOGS or not d.is_dir():
            continue
        cam_dir, cal_dir = d / "sensors/cameras", d / "calibration"
        if cal_dir.exists() and (cam_dir / "ring_front_center").exists():
            clips = find_synced_10hz_clips(cam_dir, FRAMES, max_clips=args.clips_per_drive)
            if len(clips) >= args.clips_per_drive:
                drives.append((d, clips))

    need = args.train_drives + args.val_drives
    assert len(drives) >= need, f"Need {need} drives, found {len(drives)}"
    selected = drives[:need]
    print(f"Selected {args.train_drives} train + {args.val_drives} val drives (from {len(drives)} valid synced)", flush=True)

    fe = FastAV2Frontend(wh=WH, view=args.view, fp16=True, graphs=False, compile_net=False)
    model = WanVACETransformer3DModel.from_pretrained(
        args.vace, subfolder="transformer", torch_dtype=dtype, local_files_only=True
    ).to(device).eval()
    model, _ = load_vace_lora(model, args.lora, merge=True)
    load_backbone_weights(model, args.backbone, prefer_key="generator")
    vs_off = build_vae(args.vace, vae_mode="official", device=device, dtype=dtype)
    rt = StreamingCausVidRT(
        model, vs_off, wh=WH, scale=scale_val, timesteps=(1000, 757, 522),
        win_latents=5, overlap_latents=1, fp8=True, compile_model=True,
        vace_reuse=False, tone_finish=False,
    )
    rt.warmup()

    (args.out / "train").mkdir(parents=True, exist_ok=True)
    (args.out / "val").mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    done, total = 0, need * args.clips_per_drive
    for di, (drive_dir, clips) in enumerate(selected):
        split = "train" if di < args.train_drives else "val"
        cam_dir, cal_dir = drive_dir / "sensors/cameras", drive_dir / "calibration"
        try:
            sizes = fe.set_calibration(cal_dir)
        except Exception as e:
            print(f"Skip {drive_dir.name}: cal error {e}", flush=True)
            continue

        loader = AV2FramePrefetcher(cam_dir, sizes)
        try:
            for ci, (st, cam7_paths, fc_paths) in enumerate(clips[:args.clips_per_drive]):
                clip_id = f"{drive_dir.name}_s{st:03d}"
                out_pt = args.out / split / f"{clip_id}.pt"
                if out_pt.exists():
                    done += 1
                    continue

                ctrl_rgb = np.zeros((FRAMES, WH[1], WH[0], 3), np.uint8)
                ctrl_cov = np.zeros((FRAMES, WH[1], WH[0]), bool)
                pending = loader.submit(cam7_paths[0])
                for i in range(FRAMES):
                    rgb_7 = loader.get(pending)
                    if i + 1 < FRAMES:
                        pending = loader.submit(cam7_paths[i + 1])
                    res = fe.render_chase_gpu(rgb_7, composite_ego=True)
                    ctrl_rgb[i] = res["rgb_u8"].cpu().numpy()
                    ctrl_cov[i] = res["keep"].cpu().numpy()

                rt.reset()
                for k in range(5):
                    ticks = chunk_ticks(k)
                    r_g = torch.from_numpy(np.ascontiguousarray(ctrl_rgb[ticks])).to(device)
                    c_g = torch.from_numpy(np.ascontiguousarray(ctrl_cov[ticks])).to(device)
                    rt.encode_plane(k, r_g, c_g)
                ctx_off = torch.cat(rt._ctx_hist[:5], dim=2)

                seed_id = di * 10 + ci
                rgb_teacher, _ = rt.denoise_and_decode_window(0, 0, 5, 0, noise_id=seed_id, timer=False)
                x0_teacher = torch.cat(rt._lat_hist[:5], dim=2).to(dtype).cpu()

                rgb_real_hd = load_real_hd_front(fc_paths, wh=WH)
                vs_off.reset()
                real_lats = []
                for k in range(5):
                    ticks = chunk_ticks(k)
                    vid = torch.from_numpy(np.ascontiguousarray(rgb_real_hd[ticks])).to(device)
                    vid = vid.permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0)
                    real_lats.append(vs_off.encode("real", vid))
                x0_real_hd = torch.cat(real_lats, dim=2).to(dtype).cpu()

                torch.save(dict(
                    clip_id=clip_id, seed_id=seed_id,
                    ctrl_rgb=ctrl_rgb, ctrl_cov=ctrl_cov, ctx_off=ctx_off.cpu(),
                    x0_teacher=x0_teacher, rgb_teacher=rgb_teacher,
                    rgb_real_hd=rgb_real_hd, x0_real_hd=x0_real_hd,
                ), out_pt)
                done += 1
                if done % 10 == 0 or done == 1:
                    sh_t = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in rgb_teacher])
                    sh_r = np.median([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in rgb_real_hd])
                    print(f"[{done:02d}/{total}] {split}/{clip_id} | elapsed={perf_counter()-t0:.1f}s | teacher_sharp={sh_t:.0f} real_hd_sharp={sh_r:.0f}", flush=True)
        finally:
            loader.close()

    print(f"BUILT {done} NATIVE 832x480 TEACHER+REAL-HD CLIPS in {perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
