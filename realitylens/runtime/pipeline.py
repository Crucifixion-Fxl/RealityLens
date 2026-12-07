"""Assemble the AV2 frontend and selected engine, replay a drive and save its outputs."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from diffusers import WanVACETransformer3DModel

from realitylens.config import EngineConfig, FrontendConfig, ReplayConfig, RunPaths
from realitylens.engine.codec import build_vae
from realitylens.engine.weights import load_backbone_weights, load_vace_lora
from realitylens.frontend import AV2FramePrefetcher, FastAV2Frontend, list_av2_frame_paths
from realitylens.runtime.causvid import run_causvid
from realitylens.runtime.cf2 import run_cf2
from realitylens.runtime.controls import CameraControls


def load_models(paths: RunPaths, engine: EngineConfig):
    """Merge the base adapter before the backbone swap and the refinement adapter after it."""
    dtype = torch.bfloat16
    device = torch.device("cuda")
    model = WanVACETransformer3DModel.from_pretrained(
        paths.vace_dir, subfolder="transformer", torch_dtype=dtype, local_files_only=True
    ).to(device).eval()
    if paths.lora_path is not None:
        model, _ = load_vace_lora(model, paths.lora_path, merge=True)
        print(f"Merged VACE LoRA: {paths.lora_path}", flush=True)

    prefer_key = "generator" if engine.engine == "causvid" else "generator_ema"
    count = load_backbone_weights(model, paths.backbone_path, prefer_key=prefer_key)
    print(f"Loaded {engine.engine} backbone {paths.backbone_path.name}: {count} tensors", flush=True)
    if paths.lora2_path is not None:
        model, _ = load_vace_lora(model, paths.lora2_path, merge=True)
        print(f"Merged Post-Backbone Delta LoRA: {paths.lora2_path}", flush=True)

    codec = build_vae(
        paths.vace_dir, vae_mode=engine.vae_mode, tae_path=paths.tae_path, device=device, dtype=dtype,
        out_wh=engine.out_wh if engine.out_wh != engine.wh else None,
    )
    return model, codec


def create_frontend(config: FrontendConfig):
    return FastAV2Frontend(
        wh=config.wh, view=config.view, cam_back=config.cam_back, cam_up=config.cam_up,
        cam_pitch=config.cam_pitch, cam_hfov=config.cam_hfov, fp16=config.fp16,
        graphs=config.use_cuda_graphs, compile_net=config.compile_net,
        alpha_threshold=config.alpha_threshold, flying_spread=config.flying_spread,
        faint_opacity=config.faint_opacity, harmonize_exposure=config.harmonize_exposure,
        morph_clean=config.morph_clean, dynamic_ego=config.dynamic_ego,
    )


def run_replay(config: ReplayConfig) -> dict:
    engine = config.engine
    if config.frontend.wh != engine.wh:
        raise ValueError("The frontend and engine must use the same control resolution")
    if config.paths.backbone_path is None:
        default = "/work/generator.pt" if engine.engine == "causvid" else "/work/models/cf/framewise-2step.pt"
        config = replace(config, paths=replace(config.paths, backbone_path=Path(default)))

    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)
    started = perf_counter()
    log = config.paths.log_dir
    cam_dir = log / "sensors/cameras" if (log / "sensors/cameras").exists() else log / "cameras"
    frontend = create_frontend(config.frontend)
    sizes = frontend.set_calibration(log / "calibration")
    schedule = list_av2_frame_paths(cam_dir, config.start, config.frames, config.stride)
    model, codec = load_models(config.paths, engine)
    width, height = engine.out_wh if getattr(codec, "sr_head", None) is not None else engine.wh
    output = np.zeros((len(schedule), height, width, 3), np.uint8)

    with closing(AV2FramePrefetcher(
        cam_dir, sizes, workers=config.frontend.prefetch_workers, ring=config.frontend.prefetch_ring
    )) as loader:
        controls = CameraControls(
            frontend, loader, schedule, engine.wh, engine.control, config.save_control or config.verify_causality
        )
        frontend.render_chase_gpu(loader.get(loader.submit(schedule[0][3])), composite_ego=True)
        torch.cuda.synchronize()
        if engine.engine == "causvid":
            summary = run_causvid(config, model, codec, controls, output, started)
        else:
            summary = run_cf2(config, model, codec, controls, output)

    if config.verify_causality:
        check = summary["causality"]
        print(f"CAUSALITY PASSED: {check['passed']}", flush=True)
        if not check["passed"]:
            raise AssertionError(f"Causality test failed: {check}")

    out_dir = config.paths.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "generated.npy", output)
    if config.save_control:
        np.savez(out_dir / "control.npz", rgb=controls.rgb, coverage=controls.coverage)
    (out_dir / "timing_rt.json").write_text(json.dumps(summary, indent=2) + "\n")
    ms_per_frame = 1000.0 / summary["steady_fps"]
    print(
        f"DONE [{engine.engine}]: {len(output)} frames @ {width}x{height} (lat {engine.wh[0]}x{engine.wh[1]}) -> "
        f"steady {summary['steady_fps']:.2f} FPS ({ms_per_frame:.1f} ms/frame), wall {summary['wall_fps']:.2f} FPS, "
        f"VRAM {summary['peak_vram_gib']:.2f} GiB",
        flush=True,
    )
    return summary
