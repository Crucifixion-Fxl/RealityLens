"""Summarize live replay telemetry using the original engine-specific warm-up exclusions."""
from statistics import median


def _median_per_frame(rows, field):
    return median(row[field] / row["frames"] for row in rows)


def window_timings(windows, frame_count, elapsed):
    steady = windows[1:] or windows
    fields = {
        "frontend": "frontend_ms",
        "vae_encode": "enc_ms",
        "dit_denoise": "denoise_ms",
        "vae_decode": "dec_ms",
        "total": "e2e_ms",
    }
    per_frame = {name: _median_per_frame(steady, field) for name, field in fields.items()}
    return {
        "first_window_latency_ms": windows[0]["e2e_ms"],
        "steady_ms_per_frame": {name: round(ms, 2) for name, ms in per_frame.items()},
        "steady_fps": round(1000.0 / per_frame["total"], 2),
        "wall_fps": round(frame_count / elapsed, 2),
        "windows": windows,
    }


def chunk_timings(chunks, frame_count, elapsed):
    steady = chunks[2:] if len(chunks) > 3 else (chunks[1:] or chunks)
    return {
        "steady_fps": round(1000.0 / _median_per_frame(steady, "e2e_ms"), 2),
        "wall_fps": round(frame_count / elapsed, 2),
        "chunks": chunks,
    }
