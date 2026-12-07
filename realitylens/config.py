"""Typed configuration and runtime result schemas for RealityLens."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class FrontendConfig:
    """Configuration for the 7-camera DrivingForward + PBR EgoCar frontend."""
    wh: tuple[int, int] = (640, 368)
    view: Literal["aerial", "tpv"] = "aerial"
    cam_back: float | None = None
    cam_up: float | None = None
    cam_pitch: float | None = None
    cam_hfov: float | None = None
    fp16: bool = True
    use_cuda_graphs: bool = True
    compile_net: bool = True
    alpha_threshold: float | None = 0.10
    flying_spread: float | None = 0.18
    faint_opacity: float = 0.07
    harmonize_exposure: bool = True
    morph_clean: bool = True
    dynamic_ego: bool = True
    prefetch_workers: int = 7
    prefetch_ring: int = 10


@dataclass(frozen=True)
class EngineConfig:
    """Configuration for real-time streaming diffusion engines."""
    engine: Literal["causvid", "cf2"] = "causvid"
    wh: tuple[int, int] = (640, 368)
    out_wh: tuple[int, int] = (832, 480)
    control: Literal["buffered", "half", "held"] = "half"
    vae_mode: Literal["tae", "hybrid", "official"] = "tae"
    scale: float = 1.3
    win_latents: int = 5
    overlap_latents: int = 1
    timesteps: tuple[int, ...] = (1000, 522)
    later_steps: tuple[int, ...] = (1000, 500)
    fp8: bool = True
    compile_model: bool = True
    vace_reuse: bool = False
    tone_finish: bool = True
    seed: int = 0


@dataclass
class RunPaths:
    """Resolved filesystem paths for inference."""
    log_dir: Path
    out_dir: Path
    vace_dir: Path = Path("/work/models/vace")
    backbone_path: Path | None = None
    lora_path: Path | None = None
    lora2_path: Path | None = None
    tae_path: Path | None = None
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplayConfig:
    """One recorded drive and the options needed to replay it."""
    frontend: FrontendConfig
    engine: EngineConfig
    paths: RunPaths
    start: int = 48
    frames: int = 65
    stride: int = 2
    verify_causality: bool = False
    save_control: bool = False
