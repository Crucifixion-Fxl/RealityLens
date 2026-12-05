<div align="center">

# RealityLens · Real-Time 33 FPS Driving World Model

**Single RTX 4090 · Native `832×480` HD · `32.8–33.0 FPS` · Strictly Causal · Zero Long-Horizon Drift**

<p>
  <b>English</b> &nbsp;|&nbsp; <a href="README_ZH.md"><b>简体中文</b></a>
</p>

[![Speed](https://img.shields.io/badge/RTX%204090-32.8--33.0%20FPS-brightgreen?style=for-the-badge)](docs/REPRODUCTION_AND_OPTIMIZATION.md)
[![Speedup](https://img.shields.io/badge/Speedup-22.2%C3%97%20vs%20Offline-blue?style=for-the-badge)](#-benchmark)
[![Resolution](https://img.shields.io/badge/Output-Native%20832%C3%97480-orange?style=for-the-badge)](#%EF%B8%8F-visual-comparison)
[![VRAM](https://img.shields.io/badge/Peak%20VRAM-8.29%20GiB-purple?style=for-the-badge)](#latency-breakdown-v4-default-16-frame-steady-window)
[![Causality](https://img.shields.io/badge/Causality-Bit--Identical%20Pass-success?style=for-the-badge)](#-causality-verification)

[Quick Start](#-quick-start) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & Changelog](docs/BENCHMARKS.md) · [1:1 Reproduction & Optimization Guide](docs/REPRODUCTION_AND_OPTIMIZATION.md) · [Repository Structure](#-repository-structure)

<br/>

![Real-Time 32.8 FPS Driving World Model Comparison](assets/teaser_compare.gif)

<sub><b>Left:</b> Raw AV2 Front Camera Input &nbsp;|&nbsp; <b>Middle:</b> Offline 3-Step Baseline (<code>832×480</code> @ <b>1.48 FPS</b>) &nbsp;|&nbsp; <b>Right:</b> <b>RealityLens v4 Real-Time Engine</b> (<code>832×480</code> @ <b>32.8 FPS, 22.2× Faster</b>)</sub>

</div>

---

## ✨ Highlights

**RealityLens** is a real-time 7-camera chase-view driving world model for **Argoverse 2 (AV2)**. Starting from an offline **DrivingForward + Wan2.1-VACE / CausVid** baseline (`675 ms/frame`, `1.48 FPS`, `~18.5 GiB` VRAM), we systematically re-engineered the streaming runtime and distilled the entire codec + 45-block generator end-to-end to run at **`32.8–33.0 FPS` at native `832×480` HD** on a **single RTX 4090** (`8.29 GiB` VRAM) with **bit-identical causality** and **zero long-horizon drift**:

- 🚀 **22.2× End-to-End Speedup (`30.3–30.5 ms/frame`)**: Single-process GPU-resident streaming with zero disk round-trips, `IMREAD_REDUCED_COLOR_2` half-DCT hardware JPEG prefetch, full-subnet `torch.compile` + CUDA Graphs, FP8 (`e4m3fn`) `torch._scaled_mm`, and non-blocking CUDA Event pipelining.
- 🎨 **Native `832×480` Photorealism (82% of Offline Sharpness)**: Replaces legacy `512×288` upscaled supervision with a native `832×480` Offline 3-Step Official Wan2.1 VAE Teacher + real `1550×2048 → 832×480` AV2 HD camera dataset, training a **True-HD `SR-832` PatchGAN Real-Time Decoder** (`2.5 ms/f`) and a **45-block Rank-64 jointly refined 2-step generator** that eliminates ego-car artifacts and single-step smear.
- 🔒 **Strict Causality & Zero Long-Horizon Drift**: 5-latent sliding causal windows (`overlap=1`, `16 frames/hop`) with RePaint prefix anchoring pass bit-identical future-perturbation causality verification (`CAUSALITY PASSED: True`) and sustain `33.03 FPS` across 121-frame (12.1 s) rollouts without darkening or sharpness decay.
- 🛠️ **Fully Reproducible Pipeline**: Includes every training, distillation, benchmarking, and causality-verification script plus a step-by-step [1:1 Reproduction & Optimization Guide](docs/REPRODUCTION_AND_OPTIMIZATION.md).

---

## 🖼️ Visual Comparison

### 1. AV2 Input vs Offline 3-Step (`1.48 FPS`) vs RealityLens v4 Real-Time (`32.8 FPS`)

![Side-by-Side Keyframe Comparison](assets/compare_v4_sheet.jpg)

> Full-resolution comparison video: [assets/compare_v4_before_after.mp4](assets/compare_v4_before_after.mp4)

### 2. 121-Frame (12.1 s) Long-Horizon Stability (`33.03 FPS`, Zero Autoregressive Drift)

![121-Frame Long Horizon Stability](assets/v4_long121_triptych.jpg)

### 3. `SR-832` PatchGAN Super-Resolution Real-Time Decoder (`2.5 ms/f` vs `30 ms/f` Official Wan2.1 VAE)

![SR-832 PatchGAN Decoder Comparison](assets/sr832_dec_compare.jpg)

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["7-Cam AV2 JPEGs<br/>(Half-DCT 1/2 Decode<br/>10-Slot Async Prefetch)"] --> B["FastAV2Frontend<br/>5-Cam Voxel Fusion + Batched Heads<br/>FP16 + torch.compile + CUDA Graph<br/>+ Live-Sky PBR EgoCar<br/>(11.5 ms/f)"]
    B --> C["Distilled LightTAE v2 Encoder<br/>cos = 0.9933 vs Wan2.1 VAE<br/>(1.1 ms/f)"]
    C --> D["StreamingCausVidRT<br/>45-Block Rank-64 Merged FP8 DiT<br/>2-Step (1000→522) + RePaint Anchor<br/>Fused QKV + Flash SDPA + Compile<br/>(15.4 ms/f)"]
    D --> E["True-HD LightTAE v2 Decoder<br/>+ Compiled ResidualSRHead (640→832)<br/>+ Zero-Shift Luma Micro-Detail<br/>(2.5 ms/f)"]
    E --> F["Native 832×480 HD Stream<br/>32.8–33.0 FPS | 8.29 GiB VRAM"]
```

---

## 📊 Benchmark

All measurements were taken on a **single NVIDIA RTX 4090 (24 GB)** on the strictly held-out AV2 Miami evaluation log (`d5fa4d54-74ba-369c-a758-636441ad7f07`, excluded from all training):

| Configuration | Output Res | Steady FPS (RTX 4090) | Latency / Frame | Speedup | Sharpness (`@832_lap`) | Peak VRAM | Causality |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline CausVid 3-Step (`Official VAE`) | `832×480` | `1.48 FPS` | `675.0 ms` | `1.0×` | `711.1` | `~18.5 GiB` | Non-causal |
| 3-Step Streaming (`Hybrid VAE`) | `832×480` | `10.09 FPS` | `99.1 ms` | `6.8×` | `~640` | `12.80 GiB` | Pass |
| `v3` Streaming (`512` data + old TAE) | `640×368` | `32.22 FPS` | `31.0 ms` | `21.8×` | `111.1` *(native `282.4`)* | `7.50 GiB` | Pass |
| **`v4` Default 65f (2-Step + SR-832)** | **`832×480`** | **`32.79 FPS`** | **`30.5 ms`** | **`22.2×`** | **`584.9`** | **`8.29 GiB`** | **✅ Pass** |
| **`v4` Long-Horizon 121f (12.1 s)** | **`832×480`** | **`33.03 FPS`** | **`30.3 ms`** | **`22.3×`** | **`544–587` (no decay)** | **`8.29 GiB`** | **✅ Zero Drift** |

### Latency Breakdown (`v4` Default, 16-Frame Steady Window)

| Stage | Per-Window (16f) | Per-Frame | Share | Key Optimizations |
| --- | :---: | :---: | :---: | --- |
| **7-Cam Frontend (`FastAV2Frontend`)** | `180.8 ms` | `11.3 ms/f` | 37.3% | `IMREAD_REDUCED_COLOR_2` half-DCT decode + 5-cam lossless culling + CUDA Graph |
| **Fast Encode (`StreamLightTAE Enc`)** | `17.9 ms` | `1.1 ms/f` | 3.7% | Causal distillation aligned to Official Wan2.1 VAE (`cos = 0.9933`) |
| **Core Denoise (`FP8 2-Step DiT`)** | `245.5 ms` | `15.3 ms/f` | 50.7% | `torch._scaled_mm` FP8 + Fused QKV + Flash SDPA + `torch.compile` |
| **SR Decode (`LightTAE Dec + SR-832`)** | `40.2 ms` | `2.5 ms/f` | 8.3% | Compiled 24-ch `ResidualSRHead` + zero-color-shift luma micro-detail (`<0.12 ms/f`) |
| **End-to-End Total** | **`484.4 ms`** | **`30.3 ms/f`** | **100%** | **`33.03 FPS` · Peak VRAM `8.29 GiB`** |

---

## ⚡ Quick Start

### 1. Environment & Pretrained Weights

This repository hosts lightweight source code and showcase media only. Please place the pretrained base weights and AV2 sensor data under `pipelines/mini-reality-view/models/`, `data/`, and `outputs/` following [docs/REPRODUCTION_AND_OPTIMIZATION.md](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备).

### 2. Run Real-Time Streaming Inference

```bash
# Default mode: Native 832x480 @ 32.8 FPS (set GPU=0 or your free GPU index)
GPU=0 bash run_demo.sh

# Enable strict bit-identical window causality verification
VERIFY_CAUSALITY=1 GPU=0 bash run_demo.sh

# 121-frame (12.1 s) long-horizon stability rollout (~33.0 FPS)
FRAMES=121 START=20 GPU=0 bash run_demo.sh

# Maximum-quality 3-step full-HD mode (~10.1 FPS, Hybrid VAE)
WH=832x480 OUT_WH=832x480 STEPS=1000,757,522 VAE_MODE=hybrid LORA2=none GPU=0 bash run_demo.sh

# Legacy offline modes (3-step CausVid / 24-step Wan VACE)
GPU=0 bash run_demo.sh mini 3
GPU=0 bash run_demo.sh mini 24
```

<details>
<summary><b>Environment Variables Reference (Click to expand)</b></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `GPU` | `3` | Target CUDA GPU index |
| `WH` | `640x368` | Latent diffusion resolution (multiple of 8) |
| `OUT_WH` | `832x480` | `SR-832` super-resolution output resolution |
| `STEPS` | `1000,522` | CausVid denoising timesteps (e.g., `1000,757,522` for 3-step) |
| `CONTROL` | `half` | Frontend cadence: `buffered` (10 Hz) / `half` (5 Hz) / `held` (2.5 Hz) |
| `VAE_MODE` | `tae` | `tae` (fast enc+dec) / `hybrid` (official enc + fast dec) / `official` |
| `TONE_FINISH` | `1` | `1` enables zero-color-shift luminance micro-detail finish; `0` disables |
| `VERIFY_CAUSALITY` | `0` | `1` runs bit-identical future-perturbation causality tests |
| `FRAMES` / `START` | `65` / `48` | Number of output frames and starting frame index |
| `AV2_LORA` / `LORA2` | Auto-detected | Pre-backbone VACE LoRA and post-backbone 45-block LoRA (`none` to disable) |

</details>

---

## 🔒 Causality Verification

Running `realtime_demo.py --verify-causality` perturbs all 7-camera inputs for `t >= 17` and `t >= 33` with random noise and asserts that every previously emitted frame is **bit-for-bit identical (`np.array_equal == True`)** to the unperturbed stream while post-cut frames respond properly.

---

## 📁 Repository Structure

```text
.
├── pyproject.toml                                # Python package metadata (`realitylens`)
├── run_demo.sh                                   # Unified entrypoint (v4 32.9 FPS streaming + legacy 3/24-step offline)
├── README.md / README_ZH.md                      # Bilingual documentation (English / 简体中文)
├── assets/                                       # Inline teaser GIF, comparison sheets & HD comparison video
├── docs/
│   ├── BENCHMARKS.md                             # ⭐ Chronological optimization changelog & verified performance log
│   ├── ARCHITECTURE.md                           # Modular package design & extension guide
│   └── REPRODUCTION_AND_OPTIMIZATION.md          # ⭐ Full 1:1 reproduction tutorial & optimization roadmap
├── realitylens/                                  # ⭐ Clean modular core package
│   ├── config.py                                 #   Typed configs (FrontendConfig, EngineConfig, RunPaths)
│   ├── frontend/                                 #   AV2 half-DCT prefetcher, G-buffer PBR EgoCar, compiled FastAV2Frontend
│   ├── engine/                                   #   FP8Linear, StreamLightTAE + ResidualSRHead, StreamingCausVidRT, RealTimeVACE
│   ├── training/                                 #   Perceptual/PatchGAN/Laplacian losses, differentiable causal codec, datasets
│   └── evaluation/                               #   Bit-identical causality verifiers & sharpness/seam/PSNR metrics
├── scripts/
│   ├── run_realtime.py                           # Streaming CLI runner (used by `run_demo.sh`)
│   ├── train/
│   │   ├── 01_build_hd832_teacher.py             # Stage 1: Native 832x480 3-step teacher + real AV2 HD dataset
│   │   ├── 02_train_hd832_codec.py               # Stage 2a: Near-lossless encoder (0.9933) + PatchGAN decoder
│   │   ├── 03_train_sr832_decoder.py             # Stage 2b: 640x368 → 832x480 ResidualSRHead PatchGAN
│   │   ├── 04_distill_2step_sr832.py             # Stage 3: 45-block Rank-64 2-step end-to-end distillation
│   │   └── 05_joint_refine_v4.py                 # Stage 4: Stage-2 DiT LoRA + SR-832 joint adversarial refinement
│   └── eval/
│       └── build_showcase.py                     # 3-panel Before/After video, stills & quantitative metrics
├── pipelines/mini-reality-view/                  # Legacy offline scripts + backward-compatible shims
└── third_party/
    ├── mini-reality-view/                        # Upstream mini-reality-view core library
    └── mini-av2-support/                         # AV2 calibration, PBR ego-car mesh & rasterization support
```

---

## 📖 Reproduction & Continued Optimization

For a complete, copy-pasteable **1:1 reproduction tutorial** (dataset generation, codec training, 45-block distillation, joint adversarial refinement, key engineering pitfalls) and an actionable roadmap for pushing further (**DMD2 score distillation, 10 Hz 3D Gaussian ego-pose re-rasterization for 40+ FPS, static FP8/NVFP4, dual-stream pipelining**), see:

👉 **[1:1 Reproduction & Optimization Guide (`docs/REPRODUCTION_AND_OPTIMIZATION.md`)](docs/REPRODUCTION_AND_OPTIMIZATION.md)**

---

## 🙏 Acknowledgments & License

- Built upon [mini-reality-view](third_party/mini-reality-view/), [DrivingForward](pipelines/mini-reality-view/frontend_src/), Wan2.1-VACE, CausVid, LightTAE v2, and the Argoverse 2 Sensor Dataset.
- See [LICENSE](LICENSE), [NOTICE](NOTICE), and [third_party/mini-av2-support/THIRD_PARTY.md](third_party/mini-av2-support/THIRD_PARTY.md) for licensing details.
