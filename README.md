# RealityLens

[简体中文](README_ZH.md)

RealityLens turns seven synchronized Argoverse 2 (AV2) vehicle cameras into a video from a virtual camera following the car. The default aerial view uses the v6 checkpoints when installed. On a held-out drive, v6 generated 832×480 video at **30.44 FPS in steady state** on one RTX 4090.

[![Aerial v6 sample frame showing the car approaching an overpass](assets/aerial_v6.jpg)](assets/aerial_v6.mp4)

[Watch the full 19.7 s drive (v6)](assets/aerial_v6.mp4) · [Compare camera input, offline rendering and real-time output (v4)](assets/compare_v4_before_after.mp4)

## Run the demo

Prepare GPU-enabled Docker, the local runtime, base weights and AV2 reference drive using the [setup guide (Chinese)](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备). For aerial v6, place `v4_joint_lora_best.pt` and `v4_joint_tae_best.safetensors` in `outputs/mini-reality-view-rt/aerial_v6_joint_refine/`. The launcher loads these local checkpoints automatically.

```bash
GPU=0 bash run_demo.sh           # Aerial view, 65 frames on the Miami reference drive
VIEW=tpv GPU=0 bash run_demo.sh  # Lower chase camera
```

The script prints the path to `mini.mp4`. The same directory contains per-window timings in `timing_rt.json`.

## Method overview

[![Seven synchronized views are projected into a virtual camera, producing RGB and a hole mask. Both condition a two-step video diffusion model with overlapping latent windows.](assets/method_overview.png)](assets/method_overview.svg)

**Figure 1.** (a) DrivingForward predicts 3D Gaussians from the seven cameras. Rendering them from the virtual camera yields an RGB image and a hole mask. (b) The mask gates the RGB input and also conditions the denoiser. Adjacent full windows share the latent highlighted in gold. The decoder emits only new frames.

[Architecture](docs/ARCHITECTURE.md) · [Training scripts](scripts/train/)

## Measured performance

Aerial v6, 832×480, one RTX 4090. Steady FPS excludes the first window. Whole-clip FPS includes it and measures the streaming loop before MP4 export.

| Evaluation clip | Steady FPS | Whole-clip FPS | Peak GPU memory |
| --- | ---: | ---: | ---: |
| Miami holdout · 65 frames · causality check passed | 29.53 | 18.79 | 8.22 GiB |
| AV2 test · 197 frames · shown above | 30.44 | 21.04 | 8.25 GiB |

[Benchmark details and earlier versions](docs/BENCHMARKS.md) · [License](LICENSE) · [Third-party notices](NOTICE)
