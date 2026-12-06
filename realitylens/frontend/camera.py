"""Virtual chase/aerial camera presets and intrinsics/extrinsics builders."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ChaseCameraPreset:
    """Pose and lens parameters for a virtual follow camera in ego coordinates (x fwd, y left, z up)."""

    back: float
    up: float
    pitch_deg: float
    hfov_deg: float
    cull_rear_corridor: bool


VIEW_PRESETS: dict[str, ChaseCameraPreset] = {
    # High aerial drone chase view (sweeping road overview + sky horizon + ego car in lower-center)
    "aerial": ChaseCameraPreset(
        back=11.5,
        up=6.0,
        pitch_deg=14.0,
        hfov_deg=78.0,
        cull_rear_corridor=False,
    ),
    # Legacy low third-person chase view (original TPV)
    "tpv": ChaseCameraPreset(
        back=7.5,
        up=2.4,
        pitch_deg=8.0,
        hfov_deg=60.0,
        cull_rear_corridor=True,
    ),
}


def build_chase_geometry(
    view: str = "aerial",
    wh: tuple[int, int] = (640, 368),
    back: float | None = None,
    up: float | None = None,
    pitch_deg: float | None = None,
    hfov_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return `(K, ego_to_cam, eye_ego, cull_rear_corridor)` for the requested virtual camera."""
    if view not in VIEW_PRESETS:
        raise ValueError(f"Unknown view preset {view!r}; expected one of {tuple(VIEW_PRESETS)}")
    preset = VIEW_PRESETS[view]
    b = preset.back if back is None else float(back)
    u = preset.up if up is None else float(up)
    p = preset.pitch_deg if pitch_deg is None else float(pitch_deg)
    fov = preset.hfov_deg if hfov_deg is None else float(hfov_deg)

    w, h = int(wh[0]), int(wh[1])
    fx = (w / 2.0) / math.tan(math.radians(fov / 2.0))
    k = np.array(
        [
            [fx, 0.0, w / 2.0],
            [0.0, fx, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cp = math.cos(math.radians(p))
    sp = math.sin(math.radians(p))
    c2e = np.eye(4, dtype=np.float64)
    c2e[:3, 0] = [0.0, -1.0, 0.0]   # image right = ego -y
    c2e[:3, 1] = [-sp, 0.0, -cp]    # image down
    c2e[:3, 2] = [cp, 0.0, -sp]     # optical axis pitched down by `p` degrees
    c2e[:3, 3] = [-b, 0.0, u]
    extr = np.linalg.inv(c2e)
    eye = c2e[:3, 3].copy()
    cull_rear = preset.cull_rear_corridor and (u < 3.5)
    return k, extr, eye, cull_rear
