"""Unified real-time streaming CLI for RealityLens (FastAV2Frontend -> StreamingCausVidRT / RealTimeVACE)."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from diffusers import WanVACETransformer3DModel

from realitylens.engine import (
    RealTimeVACE,
    StreamingCausVidRT,
    build_vae,
    chunk_ticks,
    load_backbone_weights,
    load_vace_lora,
    num_chunks,
    streaming_window_plan,
)
from realitylens.evaluation import verify_causality_causvid, verify_causality_cf2
from realitylens.frontend import AV2FramePrefetcher, FastAV2Frontend, list_av2_frame_paths


def _src_ticks_for_plane(k: int, n: int, control: str) -> tuple[list[int], list[int]]:
    ticks = chunk_ticks(k)
    src = [min(t, n - 1) for t in ticks]
    if control == "held":
        src = [src[0]] * len(src)
    elif control == "half" and len(src) == 4:
        src = [src[0], src[0], src[2], src[2]]
    return ticks, src


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("causvid", "cf2"), default="causvid")
    parser.add_argument("--log", type=Path, default=Path("/av2"))
    parser.add_argument("--out", type=Path, default=Path("/work"))
    parser.add_argument("--vace", type=Path, default=Path("/work/models/vace"))
    parser.add_argument("--backbone", type=Path, default=None)
    parser.add_argument("--lora", type=Path, default=None)
    parser.add_argument("--lora2", type=Path, default=None, help="Post-backbone 45-block delta LoRA")
    parser.add_argument("--tae-path", type=Path, default=None, help="Optional custom LightTAE v2 safetensors path")
    parser.add_argument("--wh", type=str, default=None)
    parser.add_argument("--out-wh", type=str, default=None, help="Optional SR output resolution (e.g. 832x480)")
    parser.add_argument("--start", type=int, default=48)
    parser.add_argument("--frames", type=int, default=65)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--control", choices=("buffered", "half", "held"), default="half")
    parser.add_argument("--vae-mode", choices=("official", "hybrid", "tae"), default="tae")
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--steps", type=str, default=None, help="Comma-separated denoising timesteps")
    parser.add_argument("--later-steps", type=str, default="1000,500", help="CF2 later-chunk timesteps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--vace-reuse", action="store_true")
    parser.add_argument("--no-tone-finish", action="store_true")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--flying", type=float, default=None)
    parser.add_argument("--view", choices=("aerial", "tpv"), default="aerial", help="Virtual camera preset")
    parser.add_argument("--cam-back", type=float, default=None, help="Override camera distance behind ego (m)")
    parser.add_argument("--cam-up", type=float, default=None, help="Override camera height above road (m)")
    parser.add_argument("--cam-pitch", type=float, default=None, help="Override camera downward pitch (deg)")
    parser.add_argument("--cam-hfov", type=float, default=None, help="Override camera horizontal FOV (deg)")
    parser.add_argument("--verify-causality", action="store_true")
    parser.add_argument("--save-control", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.backbone is None:
        args.backbone = Path("/work/generator.pt") if args.engine == "causvid" else Path("/work/models/cf/framewise-2step.pt")
    if args.wh is None:
        args.wh = "640x368"
    if args.scale is None:
        args.scale = (1.0 if args.view == "aerial" else 1.3) if args.engine == "causvid" else 1.0
    if args.window is None:
        args.window = 5 if args.engine == "causvid" else 3

    w, h = map(int, args.wh.split("x"))
    out_w, out_h = map(int, args.out_wh.split("x")) if args.out_wh else (w, h)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)

    t_init = perf_counter()
    cam_dir = args.log / "sensors/cameras" if (args.log / "sensors/cameras").exists() else args.log / "cameras"
    cal_dir = args.log / "calibration"

    fe = FastAV2Frontend(
        wh=(w, h),
        view=args.view,
        cam_back=args.cam_back,
        cam_up=args.cam_up,
        cam_pitch=args.cam_pitch,
        cam_hfov=args.cam_hfov,
        fp16=True,
        graphs=True,
        alpha_threshold=args.alpha,
        flying_spread=args.flying,
    )
    sizes = fe.set_calibration(cal_dir)
    schedule = list_av2_frame_paths(cam_dir, args.start, args.frames, args.stride)

    model = WanVACETransformer3DModel.from_pretrained(
        args.vace, subfolder="transformer", torch_dtype=dtype, local_files_only=True
    ).to(device).eval()
    if args.lora is not None:
        model, _ = load_vace_lora(model, args.lora, merge=True)
        print(f"Merged VACE LoRA: {args.lora}", flush=True)
    prefer_key = "generator" if args.engine == "causvid" else "generator_ema"
    n_swapped = load_backbone_weights(model, args.backbone, prefer_key=prefer_key)
    print(f"Loaded {args.engine} backbone {args.backbone.name}: {n_swapped} tensors", flush=True)
    if args.lora2 is not None:
        model, _ = load_vace_lora(model, args.lora2, merge=True)
        print(f"Merged Post-Backbone Delta LoRA: {args.lora2}", flush=True)

    vs = build_vae(
        args.vace,
        vae_mode=args.vae_mode,
        tae_path=args.tae_path,
        device=device,
        dtype=dtype,
        out_wh=(out_w, out_h) if (out_w, out_h) != (w, h) else None,
    )
    if getattr(vs, "sr_head", None) is None:
        out_w, out_h = w, h

    n = len(schedule)
    n_c = num_chunks(n)
    out_frames = np.zeros((n, out_h, out_w, 3), np.uint8)
    need_ctrl_copy = args.save_control or args.verify_causality
    ctrl_rgbs = np.zeros((n, h, w, 3), np.uint8) if need_ctrl_copy else None
    ctrl_covs = np.zeros((n, h, w), bool) if need_ctrl_copy else None

    plane_plans, all_needed_ticks = [], []
    for k in range(n_c):
        ticks, src_ticks = _src_ticks_for_plane(k, n, args.control)
        needed = list(dict.fromkeys(src_ticks))
        plane_plans.append((ticks, src_ticks, needed))
        all_needed_ticks.extend(needed)

    loader = AV2FramePrefetcher(cam_dir, sizes)
    try:
        h0 = loader.submit(schedule[0][3])
        _ = fe.render_chase_gpu(loader.get(h0), composite_ego=True)
        torch.cuda.synchronize()

        if args.engine == "causvid":
            ts = tuple(int(x) for x in args.steps.split(",")) if args.steps else (1000, 522)
            rt = StreamingCausVidRT(
                model, vs, wh=(w, h), scale=args.scale, timesteps=ts,
                win_latents=args.window, overlap_latents=1,
                fp8=args.fp8, compile_model=args.compile,
                vace_reuse=args.vace_reuse, tone_finish=(not args.no_tone_finish),
            )
            rt.warmup()
            print(
                f"Initialized StreamingCausVidRT in {perf_counter() - t_init:.2f}s "
                f"(wh={w}x{h} -> out={out_w}x{out_h}, steps={ts}, win={args.window}, control={args.control}, "
                f"vae={args.vae_mode}, fp8={args.fp8}, compile={args.compile})",
                flush=True,
            )

            rt.reset()
            w_rgb = torch.zeros((4, h, w, 3), dtype=torch.uint8, device=device)
            w_cov = torch.ones((4, h, w), dtype=torch.bool, device=device)
            rt.encode_plane(0, w_rgb[:1], w_cov[:1])
            rt.encode_plane(1, w_rgb, w_cov)
            w_lat = torch.zeros((1, 16, 1, h // 8, w // 8), dtype=dtype, device=device)
            for _ in range(3):
                vs.decode(w_lat)
            torch.cuda.synchronize()

            rt.reset()
            plan = streaming_window_plan(n_c, rt.win_latents, rt.overlap_latents)
            prefetch_depth = 8
            pending_q = deque()
            submit_pos = 0
            while submit_pos < min(prefetch_depth, len(all_needed_ticks)):
                pending_q.append(loader.submit(schedule[all_needed_ticks[submit_pos]][3]))
                submit_pos += 1
            encoded_upto = 0
            win_rows = []
            t_stream_start = perf_counter()

            for wi, (st, en, emit_from) in enumerate(plan):
                plane_events = []
                while encoded_upto < en:
                    ticks, src_ticks, needed = plane_plans[encoded_upto]
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev2 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    rendered_map = {}
                    for idx_t in needed:
                        rgb_7 = loader.get(pending_q.popleft())
                        if submit_pos < len(all_needed_ticks):
                            pending_q.append(loader.submit(schedule[all_needed_ticks[submit_pos]][3]))
                            submit_pos += 1
                        res = fe.render_chase_gpu(rgb_7, composite_ego=True)
                        rendered_map[idx_t] = (res["rgb_u8"], res["keep"])
                        if ctrl_rgbs is not None:
                            ctrl_rgbs[idx_t] = res["rgb_u8"].cpu().numpy()
                            ctrl_covs[idx_t] = res["keep"].cpu().numpy()
                    ev1.record()

                    chunk_rgb = torch.stack([rendered_map[t][0] for t in src_ticks], dim=0)
                    chunk_cov = torch.stack([rendered_map[t][1] for t in src_ticks], dim=0)
                    rt.encode_plane(encoded_upto, chunk_rgb, chunk_cov)
                    ev2.record()
                    plane_events.append((ev0, ev1, ev2))
                    encoded_upto += 1

                frames, row = rt.denoise_and_decode_window(wi, st, en, emit_from, noise_id=args.seed, timer=True)
                fe_ms_total = sum(a.elapsed_time(b) for a, b, _ in plane_events)
                enc_ms_total = sum(b.elapsed_time(c) for _, b, c in plane_events)
                row["frontend_ms"] = round(fe_ms_total, 2)
                row["enc_ms"] = round(enc_ms_total, 2)
                row["total_ms"] = round(enc_ms_total + row["denoise_ms"] + row["dec_ms"], 2)
                row["e2e_ms"] = round(fe_ms_total + row["total_ms"], 2)
                win_rows.append(row)

                emit_ticks = [t for p in range(emit_from, en) for t in chunk_ticks(p)]
                keep = [i for i, t in enumerate(emit_ticks) if t < n]
                out_frames[[emit_ticks[i] for i in keep]] = frames[keep]
                print(
                    f"win {wi:02d}/{len(plan)-1} (lat {st}..{en-1}, emit {row['frames']}f): "
                    f"fe={fe_ms_total:.1f}ms enc={enc_ms_total:.1f}ms den={row['denoise_ms']:.1f}ms "
                    f"dec={row['dec_ms']:.1f}ms -> e2e={row['e2e_ms']:.1f}ms ({1000*row['frames']/row['e2e_ms']:.2f} FPS)",
                    flush=True,
                )

            torch.cuda.synchronize()
            total_wall_s = perf_counter() - t_stream_start
            steady = win_rows[1:] if len(win_rows) > 1 else win_rows
            steady_e2e_ms_f = float(np.median([r["e2e_ms"] / r["frames"] for r in steady]))
            steady_fps = 1000.0 / steady_e2e_ms_f
            summary = dict(
                engine="causvid", wh=[w, h], out_wh=[out_w, out_h], frames=n, control=args.control,
                vae_mode=args.vae_mode, scale=args.scale, window=args.window, steps=list(ts),
                fp8=args.fp8, compile=args.compile,
                backbone=str(args.backbone.name), lora=str(args.lora.name) if args.lora else None,
                first_window_latency_ms=win_rows[0]["e2e_ms"],
                steady_ms_per_frame=dict(
                    frontend=round(float(np.median([r["frontend_ms"] / r["frames"] for r in steady])), 2),
                    vae_encode=round(float(np.median([r["enc_ms"] / r["frames"] for r in steady])), 2),
                    dit_denoise=round(float(np.median([r["denoise_ms"] / r["frames"] for r in steady])), 2),
                    vae_decode=round(float(np.median([r["dec_ms"] / r["frames"] for r in steady])), 2),
                    total=round(steady_e2e_ms_f, 2),
                ),
                steady_fps=round(steady_fps, 2),
                wall_fps=round(n / total_wall_s, 2),
                peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                windows=win_rows,
            )
            if args.verify_causality:
                for ticks, src_ticks, _ in plane_plans:
                    for t_dst, t_src in zip(ticks, src_ticks):
                        if t_dst < n:
                            ctrl_rgbs[t_dst] = ctrl_rgbs[t_src]
                            ctrl_covs[t_dst] = ctrl_covs[t_src]
                summary["causality"] = verify_causality_causvid(rt, ctrl_rgbs, ctrl_covs, control=args.control)
                print(f"CAUSALITY PASSED: {summary['causality']['passed']}", flush=True)
                assert summary["causality"]["passed"], f"Causality test failed: {summary['causality']}"
        else:
            later_steps = tuple(int(x) for x in args.later_steps.split(","))
            rt = RealTimeVACE(
                model, vs, wh=(w, h), scale=args.scale, sink=1, window=args.window,
                later_steps=later_steps, fp8=args.fp8, compile_blocks=args.compile,
            )
            warm_rgb = torch.zeros((4, h, w, 3), dtype=torch.uint8, device=device)
            warm_cov = torch.ones((4, h, w), dtype=torch.bool, device=device)
            rt.reset()
            rt.generate_chunk(0, warm_rgb[:1], warm_cov[:1], noise_id=0, commit=True, timer=False)
            rt.generate_chunk(1, warm_rgb, warm_cov, noise_id=0, commit=True, timer=False)
            torch.cuda.synchronize()

            rt.reset()
            pending = loader.submit(schedule[all_needed_ticks[0]][3])
            submit_pos = 1
            chunk_rows = []
            t_stream_start = perf_counter()
            for k, (ticks, src_ticks, needed) in enumerate(plane_plans):
                torch.cuda.synchronize()
                t_fe0 = perf_counter()
                rendered_map = {}
                for idx_t in needed:
                    rgb_7 = loader.get(pending)
                    if submit_pos < len(all_needed_ticks):
                        pending = loader.submit(schedule[all_needed_ticks[submit_pos]][3])
                        submit_pos += 1
                    res = fe.render_chase_gpu(rgb_7, composite_ego=True)
                    rendered_map[idx_t] = (res["rgb_u8"], res["keep"])
                    if ctrl_rgbs is not None:
                        ctrl_rgbs[idx_t] = res["rgb_u8"].cpu().numpy()
                        ctrl_covs[idx_t] = res["keep"].cpu().numpy()
                torch.cuda.synchronize()
                fe_ms = (perf_counter() - t_fe0) * 1e3
                chunk_rgb = torch.stack([rendered_map[t][0] for t in src_ticks], dim=0)
                chunk_cov = torch.stack([rendered_map[t][1] for t in src_ticks], dim=0)
                frames, _, row = rt.generate_chunk(k, chunk_rgb, chunk_cov, noise_id=args.seed, commit=(k + 1 < n_c), timer=True)
                row["frontend_ms"] = round(fe_ms, 2)
                row["e2e_ms"] = round(fe_ms + row["total_ms"], 2)
                chunk_rows.append(row)
                keep = [i for i, t in enumerate(ticks) if t < n]
                out_frames[[ticks[i] for i in keep]] = frames[keep]
            torch.cuda.synchronize()
            total_wall_s = perf_counter() - t_stream_start
            steady = chunk_rows[2:] if len(chunk_rows) > 3 else chunk_rows[1:]
            steady_e2e_ms_f = float(np.median([r["e2e_ms"] / r["frames"] for r in steady]))
            steady_fps = 1000.0 / steady_e2e_ms_f
            summary = dict(
                engine="cf2", wh=[w, h], out_wh=[out_w, out_h], frames=n, control=args.control,
                steady_fps=round(steady_fps, 2), wall_fps=round(n / total_wall_s, 2),
                peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                chunks=chunk_rows,
            )
            if args.verify_causality:
                summary["causality"] = verify_causality_cf2(rt, ctrl_rgbs, ctrl_covs, control=args.control)
                print(f"CAUSALITY PASSED: {summary['causality']['passed']}", flush=True)
                assert summary["causality"]["passed"], f"Causality test failed: {summary['causality']}"

        args.out.mkdir(parents=True, exist_ok=True)
        np.save(args.out / "generated.npy", out_frames)
        if args.save_control and ctrl_rgbs is not None:
            np.savez(args.out / "control.npz", rgb=ctrl_rgbs, coverage=ctrl_covs)
        (args.out / "timing_rt.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"DONE [{args.engine}]: {n} frames @ {out_w}x{out_h} (lat {w}x{h}) -> "
            f"steady {steady_fps:.2f} FPS ({steady_e2e_ms_f:.1f} ms/frame), "
            f"wall {summary['wall_fps']:.2f} FPS, VRAM {summary['peak_vram_gib']:.2f} GiB",
            flush=True,
        )
    finally:
        loader.close()


if __name__ == "__main__":
    main()
