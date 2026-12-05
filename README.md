<div align="center">

# RealityLens

**Real-Time 33 FPS Native `832×480` Driving World Model on a Single RTX 4090**

<p><b>English</b> &nbsp;|&nbsp; <a href="README_ZH.md"><b>简体中文</b></a></p>

[![RTX 4090](https://img.shields.io/badge/RTX%204090-32.9--33.0%20FPS-brightgreen?style=flat-square)](docs/BENCHMARKS.md)
[![Speedup](https://img.shields.io/badge/Speedup-22.3%C3%97-blue?style=flat-square)](#-performance)
[![Output](https://img.shields.io/badge/Output-832%C3%97480%20HD-orange?style=flat-square)](#)
[![VRAM](https://img.shields.io/badge/VRAM-8.29%20GiB-purple?style=flat-square)](#-performance)
[![Causality](https://img.shields.io/badge/Causality-Bit--Identical-success?style=flat-square)](#-quick-start)

[Quick Start](#-quick-start) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & Visuals](docs/BENCHMARKS.md) · [1:1 Reproduction Guide](docs/REPRODUCTION_AND_OPTIMIZATION.md)

<br/>

![RealityLens 32.9 FPS Side-by-Side Demo](assets/teaser_compare.gif)

<sub><b>Left:</b> AV2 Input &nbsp;|&nbsp; <b>Mid:</b> Offline 3-Step (<code>832×480</code> @ <b>1.48 FPS</b>) &nbsp;|&nbsp; <b>Right:</b> <b>RealityLens v4</b> (<code>832×480</code> @ <b>32.9 FPS, 22.3× faster</b>) · <a href="assets/compare_v4_before_after.mp4">HD MP4</a> · <a href="assets/compare_v4_sheet.jpg">Keyframes</a> · <a href="assets/v4_long121_triptych.jpg">121f Zero-Drift</a></sub>

</div>

---

## 📊 Performance

Evaluated on **1× RTX 4090 (24 GB)**, strictly held-out AV2 Miami log (`d5fa4d54-74ba-369c-a758-636441ad7f07`):

![Speed vs Quality Pareto Frontier & Latency Breakdown](assets/benchmark_chart.png)

| Variant | Output | Steady FPS | Latency | `@832_lap` | VRAM | Causality / Drift |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline 3-Step (`Official VAE`) | `832×480` | `1.48` | `675.0 ms` | `711.1` | `~18.5 GiB` | Non-causal |
| `v3` Real-Time (`512` data) | `640×368` | `32.22` | `31.0 ms` | `111.1` | `7.50 GiB` | ✅ Pass |
| **`v4` Default 65f (`2-Step + SR-832`)** | **`832×480`** | **`32.94`** | **`30.4 ms`** | **`584.9`** | **`8.29 GiB`** | **✅ Bit-Identical** |
| **`v4` Long 121f (`12.1 s`)** | **`832×480`** | **`33.03`** | **`30.3 ms`** | **`544–587`** | **`8.29 GiB`** | **✅ Zero Drift** |

---

## 🏗️ Pipeline

```mermaid
flowchart LR
    A["7-Cam AV2<br/>Half-DCT Prefetch"] --> B["FastAV2Frontend<br/>5-Cam + CUDA Graph<br/>PBR Ego (11.3 ms/f)"]
    B --> C["LightTAE Enc<br/>cos=0.9933 (1.1 ms/f)"]
    C --> D["StreamingCausVidRT<br/>FP8 2-Step 45-Blk<br/>RePaint (15.3 ms/f)"]
    D --> E["SR-832 PatchGAN Dec<br/>640→832 + Luma<br/>(2.5 ms/f)"]
```

---

## ⚡ Quick Start

> Setup pretrained weights & AV2 data per [docs/REPRODUCTION_AND_OPTIMIZATION.md](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备):

```bash
GPU=0 bash run_demo.sh                        # Default: Native 832x480 @ 32.9 FPS
VERIFY_CAUSALITY=1 GPU=0 bash run_demo.sh     # + Bit-identical causality check
FRAMES=121 START=20 GPU=0 bash run_demo.sh    # 121-frame (12.1 s) zero-drift rollout
GPU=0 bash run_demo.sh mini 3                 # Legacy offline 3-step baseline
```

---

## 📚 Docs & Repo Layout

- **`realitylens/`** — Core package (`frontend/`, `engine/`, `training/`, `evaluation/`)
- **`scripts/`** — Streaming CLI (`run_realtime.py`) & 5-stage training (`train/01..05_*.py`)
- **[Architecture](docs/ARCHITECTURE.md)** · **[Benchmarks & Changelog](docs/BENCHMARKS.md)** · **[1:1 Reproduction & Optimization](docs/REPRODUCTION_AND_OPTIMIZATION.md)**

Built on [mini-reality-view](third_party/mini-reality-view/), [DrivingForward](pipelines/mini-reality-view/frontend_src/), Wan2.1-VACE, CausVid, LightTAE v2, and Argoverse 2. See [LICENSE](LICENSE) & [NOTICE](NOTICE).
