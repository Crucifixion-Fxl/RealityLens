"""Video sharpness, temporal seam smoothness, and PSNR evaluation metrics."""
from __future__ import annotations

import cv2
import numpy as np


def lap_sharpness(frames: np.ndarray, eval_wh: tuple[int, int] | None = None) -> float:
    """Median grayscale Laplacian variance across frames (optionally normalized to `eval_wh`)."""
    vals = []
    for f in frames:
        if eval_wh is not None and (f.shape[1], f.shape[0]) != eval_wh:
            f = cv2.resize(f, eval_wh, interpolation=cv2.INTER_CUBIC)
        vals.append(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    return float(np.median(vals))


def chunk_seam_ratio(frames: np.ndarray, hop: int = 16) -> float:
    """Ratio of mean L1 frame-diff at chunk boundaries vs interior ticks (1.0 = seamless)."""
    diffs = np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
    seams = [diffs[i] for i in range(hop, len(diffs), hop)]
    non = [diffs[i] for i in range(len(diffs)) if (i == 0 or i % hop != 0)]
    return float(np.mean(seams) / max(np.mean(non), 1e-6)) if seams else 1.0


def psnr_vs_ref(pred: np.ndarray, ref: np.ndarray) -> float:
    """Compute PSNR (dB) between two `[T, H, W, 3]` uint8 sequences (resizing `pred` if needed)."""
    m = min(len(pred), len(ref))
    w, h = ref.shape[2], ref.shape[1]
    a = np.stack([
        cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) if (f.shape[1], f.shape[0]) != (w, h) else f
        for f in pred[:m]
    ])
    mse = float(np.mean((a.astype(np.float32) - ref[:m].astype(np.float32)) ** 2))
    return float(10.0 * np.log10(255.0 ** 2 / max(mse, 1e-6)))
