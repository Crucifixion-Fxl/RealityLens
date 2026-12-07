"""Live cf2 replay, including engine-specific warm-up and timing."""
from time import perf_counter

import numpy as np
import torch

from realitylens.config import ReplayConfig
from realitylens.engine.causal_forcing import RealTimeVACE
from realitylens.evaluation.causality import verify_causality_cf2
from realitylens.runtime.controls import CameraControls
from realitylens.runtime.timing import chunk_timings
from realitylens.temporal import emitted_frame_slice


def run_cf2(config: ReplayConfig, model, codec, controls: CameraControls, out_frames: np.ndarray):
    engine = config.engine
    w, h = engine.wh
    n = len(out_frames)
    n_c = len(controls.planes)
    out_h, out_w = out_frames.shape[1:3]
    rt = RealTimeVACE(
        model, codec, wh=(w, h), scale=engine.scale, sink=1, window=engine.win_latents,
        later_steps=engine.later_steps, fp8=engine.fp8, compile_blocks=engine.compile_model,
    )
    warm_rgb = torch.zeros((4, h, w, 3), dtype=torch.uint8, device="cuda")
    warm_cov = torch.ones((4, h, w), dtype=torch.bool, device="cuda")
    rt.reset()
    rt.generate_chunk(0, warm_rgb[:1], warm_cov[:1], noise_id=0, commit=True, timer=False)
    rt.generate_chunk(1, warm_rgb, warm_cov, noise_id=0, commit=True, timer=False)
    torch.cuda.synchronize()

    rt.reset()
    camera_frames = controls.prefetch(depth=1)
    chunk_rows = []
    t_stream_start = perf_counter()
    for k, plane in enumerate(controls.planes):
        torch.cuda.synchronize()
        t_fe0 = perf_counter()
        rendered = controls.render(plane, camera_frames)
        torch.cuda.synchronize()
        fe_ms = (perf_counter() - t_fe0) * 1e3
        chunk_rgb, chunk_cov = plane.stack(rendered)
        frames, _, row = rt.generate_chunk(k, chunk_rgb, chunk_cov, noise_id=engine.seed, commit=(k + 1 < n_c), timer=True)
        row["frontend_ms"] = round(fe_ms, 2)
        row["e2e_ms"] = round(fe_ms + row["total_ms"], 2)
        chunk_rows.append(row)
        destination = emitted_frame_slice(k, k + 1, n)
        out_frames[destination] = frames[:destination.stop - destination.start]
    torch.cuda.synchronize()
    total_wall_s = perf_counter() - t_stream_start
    summary = dict(
        engine="cf2", wh=[w, h], out_wh=[out_w, out_h], frames=n, control=engine.control,
        peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        **chunk_timings(chunk_rows, n, total_wall_s),
    )
    if config.verify_causality:
        summary["causality"] = verify_causality_cf2(rt, controls.rgb, controls.coverage, control=engine.control)
    return summary
