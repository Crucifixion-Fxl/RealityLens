"""Live causvid replay, including engine-specific warm-up and timing."""
from time import perf_counter

import numpy as np
import torch

from realitylens.config import ReplayConfig
from realitylens.engine.streaming_causvid import StreamingCausVidRT
from realitylens.evaluation.causality import verify_causality_causvid
from realitylens.runtime.controls import CameraControls
from realitylens.runtime.timing import window_timings
from realitylens.temporal import emitted_frame_slice, streaming_window_plan


def _warm_codec(rt, codec, wh):
    """Prime the one-frame and four-frame codec paths without consuming replay state."""
    w, h = wh
    rt.reset()
    w_rgb = torch.zeros((4, h, w, 3), dtype=torch.uint8, device="cuda")
    w_cov = torch.ones((4, h, w), dtype=torch.bool, device="cuda")
    rt.encode_plane(0, w_rgb[:1], w_cov[:1])
    rt.encode_plane(1, w_rgb, w_cov)
    w_lat = torch.zeros((1, 16, 1, h // 8, w // 8), dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        codec.decode(w_lat)
    torch.cuda.synchronize()

    rt.reset()


def run_causvid(config: ReplayConfig, model, codec, controls: CameraControls, out_frames: np.ndarray, t_init: float):
    engine = config.engine
    w, h = engine.wh
    n = len(out_frames)
    n_c = len(controls.planes)
    out_h, out_w = out_frames.shape[1:3]
    ts = engine.timesteps
    rt = StreamingCausVidRT(
        model, codec, wh=(w, h), scale=engine.scale, timesteps=ts,
        win_latents=engine.win_latents, overlap_latents=engine.overlap_latents,
        fp8=engine.fp8, compile_model=engine.compile_model,
        vace_reuse=engine.vace_reuse, tone_finish=engine.tone_finish,
    )
    rt.warmup()
    print(
        f"Initialized StreamingCausVidRT in {perf_counter() - t_init:.2f}s "
        f"(wh={w}x{h} -> out={out_w}x{out_h}, steps={ts}, win={engine.win_latents}, control={engine.control}, "
        f"vae={engine.vae_mode}, fp8={engine.fp8}, compile={engine.compile_model})",
        flush=True,
    )

    _warm_codec(rt, codec, engine.wh)
    plan = streaming_window_plan(n_c, rt.win_latents, rt.overlap_latents)
    camera_frames = controls.prefetch(depth=8)
    encoded_upto = 0
    win_rows = []
    t_stream_start = perf_counter()

    for wi, (st, en, emit_from) in enumerate(plan):
        plane_events = []
        while encoded_upto < en:
            plane = controls.planes[encoded_upto]
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            rendered = controls.render(plane, camera_frames)
            ev1.record()
            chunk_rgb, chunk_cov = plane.stack(rendered)
            rt.encode_plane(encoded_upto, chunk_rgb, chunk_cov)
            ev2.record()
            plane_events.append((ev0, ev1, ev2))
            encoded_upto += 1

        frames, row = rt.denoise_and_decode_window(wi, st, en, emit_from, noise_id=engine.seed, timer=True)
        fe_ms_total = sum(a.elapsed_time(b) for a, b, _ in plane_events)
        enc_ms_total = sum(b.elapsed_time(c) for _, b, c in plane_events)
        row["frontend_ms"] = round(fe_ms_total, 2)
        row["enc_ms"] = round(enc_ms_total, 2)
        row["total_ms"] = round(enc_ms_total + row["denoise_ms"] + row["dec_ms"], 2)
        row["e2e_ms"] = round(fe_ms_total + row["total_ms"], 2)
        win_rows.append(row)

        destination = emitted_frame_slice(emit_from, en, n)
        out_frames[destination] = frames[:destination.stop - destination.start]
        print(
            f"win {wi:02d}/{len(plan)-1} (lat {st}..{en-1}, emit {row['frames']}f): "
            f"fe={fe_ms_total:.1f}ms enc={enc_ms_total:.1f}ms den={row['denoise_ms']:.1f}ms "
            f"dec={row['dec_ms']:.1f}ms -> e2e={row['e2e_ms']:.1f}ms ({1000*row['frames']/row['e2e_ms']:.2f} FPS)",
            flush=True,
        )

    torch.cuda.synchronize()
    total_wall_s = perf_counter() - t_stream_start
    summary = dict(
        engine="causvid", wh=[w, h], out_wh=[out_w, out_h], frames=n, control=engine.control,
        vae_mode=engine.vae_mode, scale=engine.scale, window=engine.win_latents, steps=list(ts),
        fp8=engine.fp8, compile=engine.compile_model,
        backbone=str(config.paths.backbone_path.name), lora=str(config.paths.lora_path.name) if config.paths.lora_path else None,
        peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        **window_timings(win_rows, n, total_wall_s),
    )
    if config.verify_causality:
        controls.expand_held_frames()
        summary["causality"] = verify_causality_causvid(rt, controls.rgb, controls.coverage, control=engine.control)
    return summary
