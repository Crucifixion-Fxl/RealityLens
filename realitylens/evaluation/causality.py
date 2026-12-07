"""Bit-identical future-perturbation causality verifiers for StreamingCausVidRT and RealTimeVACE."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from realitylens.temporal import chunk_ticks, cutoff_tick, num_chunks, streaming_window_plan


if TYPE_CHECKING:
    from realitylens.engine.causal_forcing import RealTimeVACE
    from realitylens.engine.streaming_causvid import StreamingCausVidRT


def verify_causality_cf2(rt: RealTimeVACE, rgb_a: np.ndarray, cov_a: np.ndarray, control: str = "buffered") -> dict:
    """Prove zero future-frame leakage: swap inputs at `t >= cut` and assert pre-cut bit identity."""
    n = min(len(rgb_a), 21)
    rgb_a, cov_a = rgb_a[:n], cov_a[:n]
    base_frames, _ = rt.run_sequence(rgb_a, cov_a, control=control, noise_id=0, timer=False)
    rng = np.random.default_rng(12345)
    rgb_other = rng.integers(0, 255, rgb_a.shape, dtype=np.uint8)
    cov_other = rng.random(cov_a.shape) > 0.5
    results, all_pass = [], True
    for cut in (1, 5, 9, 10, 12):
        if cut >= n:
            continue
        r, c = rgb_a.copy(), cov_a.copy()
        r[cut:], c[cut:] = rgb_other[cut:], cov_other[cut:]
        pert_frames, _ = rt.run_sequence(r, c, control=control, noise_id=0, timer=False)
        before_chunks = [k for k in range(num_chunks(n)) if cutoff_tick(k, control) < cut]
        pre_ticks = [t for k in before_chunks for t in chunk_ticks(k) if t < n]
        pre_ok = bool(np.array_equal(pert_frames[pre_ticks], base_frames[pre_ticks]))
        after_changed = bool(not np.array_equal(pert_frames[cut:], base_frames[cut:]))
        ok = pre_ok and after_changed
        all_pass &= ok
        results.append(dict(cut=cut, pre_ticks=len(pre_ticks), pre_bit_identical=pre_ok, after_changed=after_changed, ok=ok))
    return dict(engine="cf2", control=control, passed=all_pass, checks=results)


def verify_causality_causvid(rt: StreamingCausVidRT, rgb_a: np.ndarray, cov_a: np.ndarray, control: str = "half") -> dict:
    """Prove strict window-level causality: swapping inputs at `t >= cut` leaves earlier windows bit-identical."""
    n = min(len(rgb_a), 49)
    rgb_a, cov_a = rgb_a[:n], cov_a[:n]
    n_lat = num_chunks(n)
    plan = streaming_window_plan(n_lat, rt.win_latents, rt.overlap_latents)
    base_frames, _ = rt.run_sequence(rgb_a, cov_a, control=control, noise_id=0, timer=False)
    rng = np.random.default_rng(12345)
    rgb_other = rng.integers(0, 255, rgb_a.shape, dtype=np.uint8)
    cov_other = rng.random(cov_a.shape) > 0.5
    results, all_pass = [], True
    cuts = [17, 33] if n >= 34 else [17]
    for cut in cuts:
        if cut >= n:
            continue
        r, c = rgb_a.copy(), cov_a.copy()
        r[cut:], c[cut:] = rgb_other[cut:], cov_other[cut:]
        pert_frames, _ = rt.run_sequence(r, c, control=control, noise_id=0, timer=False)
        pre_ticks = []
        for st, en, emit_from in plan:
            if cutoff_tick(en - 1, control) < cut:
                for p in range(emit_from, en):
                    pre_ticks.extend(t for t in chunk_ticks(p) if t < n)
        pre_ok = bool(np.array_equal(pert_frames[pre_ticks], base_frames[pre_ticks]))
        after_changed = bool(not np.array_equal(pert_frames[cut:], base_frames[cut:]))
        ok = pre_ok and after_changed
        all_pass &= ok
        results.append(dict(cut=cut, pre_ticks=len(pre_ticks), pre_bit_identical=pre_ok, after_changed=after_changed, ok=ok))
    return dict(engine="causvid", control=control, passed=all_pass, checks=results)
