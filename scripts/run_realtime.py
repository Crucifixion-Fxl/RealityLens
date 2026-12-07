"""Unified real-time streaming CLI for RealityLens (FastAV2Frontend -> StreamingCausVidRT / RealTimeVACE)."""
from __future__ import annotations

import argparse
from pathlib import Path

from realitylens.config import EngineConfig, FrontendConfig, ReplayConfig, RunPaths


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


def replay_config(args: argparse.Namespace) -> ReplayConfig:
    wh = tuple(map(int, (args.wh or "640x368").split("x")))
    out_wh = tuple(map(int, args.out_wh.split("x"))) if args.out_wh else wh
    causvid = args.engine == "causvid"
    default_scale = 1.3 if causvid and args.view == "tpv" else 1.0
    return ReplayConfig(
        frontend=FrontendConfig(
            wh=wh, view=args.view, cam_back=args.cam_back, cam_up=args.cam_up,
            cam_pitch=args.cam_pitch, cam_hfov=args.cam_hfov,
            alpha_threshold=args.alpha, flying_spread=args.flying,
        ),
        engine=EngineConfig(
            engine=args.engine, wh=wh, out_wh=out_wh, control=args.control, vae_mode=args.vae_mode,
            scale=args.scale if args.scale is not None else default_scale,
            win_latents=args.window if args.window is not None else (5 if causvid else 3),
            timesteps=tuple(map(int, args.steps.split(","))) if causvid and args.steps else (1000, 522),
            later_steps=tuple(map(int, args.later_steps.split(","))) if not causvid else (1000, 500),
            fp8=args.fp8, compile_model=args.compile, vace_reuse=args.vace_reuse,
            tone_finish=not args.no_tone_finish, seed=args.seed,
        ),
        paths=RunPaths(
            log_dir=args.log, out_dir=args.out, vace_dir=args.vace,
            backbone_path=args.backbone,
            lora_path=args.lora, lora2_path=args.lora2, tae_path=args.tae_path,
        ),
        start=args.start, frames=args.frames, stride=args.stride,
        verify_causality=args.verify_causality, save_control=args.save_control,
    )


def main():
    config = replay_config(parse_args())
    from realitylens.runtime.pipeline import run_replay

    run_replay(config)


if __name__ == "__main__":
    main()
