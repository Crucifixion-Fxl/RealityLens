"""Frame-to-latent mapping and sliding windows shared by training, inference and evaluation."""
from __future__ import annotations


def chunk_ticks(k: int) -> list[int]:
    return [0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))


def num_chunks(n_ticks: int) -> int:
    return 1 + (max(n_ticks - 1, 0) + 3) // 4


def source_ticks(k: int, frame_count: int, control: str) -> list[int]:
    """Select control frames for a latent, padding the final plane at the clip boundary."""
    ticks = [min(t, frame_count - 1) for t in chunk_ticks(k)]
    if control == "held":
        return [ticks[0]] * len(ticks)
    if control == "half" and len(ticks) == 4:
        return [ticks[0], ticks[0], ticks[2], ticks[2]]
    return ticks


def cutoff_tick(k: int, control: str) -> int:
    return source_ticks(k, 4 * k + 1, control)[-1]


def emitted_frame_slice(first_plane: int, end_plane: int, frame_count: int) -> slice:
    """Clip the contiguous decoder output to the requested, unpadded frame range."""
    start = max(0, 4 * first_plane - 3)
    stop = max(0, 4 * end_plane - 3)
    return slice(min(start, frame_count), min(stop, frame_count))


def streaming_window_plan(n_latents: int, win_latents: int = 5, overlap_latents: int = 1) -> list[tuple[int, int, int]]:
    """Return list of `(start_lat, end_lat, emit_from_lat)` for strictly causal prefix-pinned sliding windows."""
    if n_latents <= win_latents:
        return [(0, n_latents, 0)]
    if not 0 <= overlap_latents < win_latents:
        raise ValueError("A sliding window needs 0 <= overlap_latents < win_latents")
    plan = [(0, win_latents, 0)]
    emitted = win_latents
    while emitted < n_latents:
        st = emitted - overlap_latents
        en = min(st + win_latents, n_latents)
        if en - st < win_latents and en >= win_latents:
            st = en - win_latents
        plan.append((st, en, emitted))
        emitted = en
    return plan
