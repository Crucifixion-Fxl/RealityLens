<div align="center">

# RealityLens

**Real-Time 33 FPS Native `832×480` Driving World Model on a Single RTX 4090**

<p><b>English</b> &nbsp;|&nbsp; <a href="README_ZH.md"><b>简体中文</b></a></p>

[![Speed](https://img.shields.io/badge/RTX%204090-32.9--33.0%20FPS-brightgreen?style=for-the-badge)](docs/BENCHMARKS.md)
[![Speedup](https://img.shields.io/badge/Speedup-22.3%C3%97%20vs%20Offline-blue?style=for-the-badge)](#-performance)
[![Resolution](https://img.shields.io/badge/Output-Native%20832%C3%97480-orange?style=for-the-badge)](#%EF%B8%8F-visual-results)
[![VRAM](https://img.shields.io/badge/VRAM-8.29%20GiB-purple?style=for-the-badge)](#-performance)
[![Causality](https://img.shields.io/badge/Causality-Bit--Identical%20Pass-success?style=for-the-badge)](#-quick-start)

[Quick Start](#-quick-start) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [1:1 Reproduction & Optimization](docs/REPRODUCTION_AND_OPTIMIZATION.md)

<br/>

![RealityLens 32.9 FPS Side-by-Side Demo](assets/teaser_compare.gif)

<sub><b>Left:</b> AV2 Front Camera &nbsp;|&nbsp; <b>Middle:</b> Offline 3-Step (<code>832×480</code> @ <b>1.48 FPS</b>) &nbsp;|&nbsp; <b>Right:</b> <b>RealityLens v4</b> (<code>832×480</code> @ <b>32.9 FPS, 22.3× Faster</b>)</sub>

</div>

---

## 📊 Performance

Measured on **1× RTX 4090 (24 GB)** on the strictly held-out AV2 Miami log (`d5fa4d54-74ba-369c-a758-636441ad7f07`):

![Speed vs Quality Pareto Frontier & Latency Breakdown](assets/benchmark_chart.png)

| Variant | Output | Steady FPS | Latency | Sharpness (`@832_lap`) | VRAM | Causality / Drift |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline 3-Step (`Official VAE`) | `832×480` | `1.48` | `675.0 ms` | `711.1` *(100%)* | `~18.5 GiB` | Non-causal |
| `v3` Real-Time (`512` data) | `640×368` | `32.22` | `31.0 ms` | `111.1` *(native `282`)* | `7.50 GiB` | ✅ Pass |
| **`v4` Default 65f (`2-Step + SR-832`)** | **`832×480`** | **`32.94`** | **`30.4 ms`** | **`584.9` (`5.26×` v3)** | **`8.29 GiB`** | **✅ Bit-Identical** |
| **`v4` Long 121f (`12.1 s`)** | **`832×480`** | **`33.03`** | **`30.3 ms`** | **`544–587` (flat)** | **`8.29 GiB`** | **✅ Zero Drift** |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["7-Cam AV2 JPEGs<br/>Half-DCT + Async Prefetch"] --> B["FastAV2Frontend<br/>5-Cam Culling + CUDA Graph<br/>+ Live-Sky PBR Ego (11.3 ms/f)"]
    B --> C["LightTAE v2 Enc<br/>cos=0.9933 (1.1 ms/f)"]
    C --> D["StreamingCausVidRT<br/>FP8 2-Step 45-Blk Merged<br/>RePaint Anchor (15.3 ms/f)"]
    D --> E["SR-832 PatchGAN Dec<br/>640→832 + Luma Detail<br/>(2.5 ms/f)"]
```

- **24× Faster Frontend**: `IMREAD_REDUCED_COLOR_2` half-DCT decode, 5-camera lossless projection, fused Wigner-D SH-16 heads, CUDA Graphs, and baked G-buffer PBR ego car with live sky reflections.
- **FP8 2-Step Streaming Core**: 45-block Rank-64 LoRA merged into `e4m3fn` `torch._scaled_mm` weights (**`0 ms`** overhead), 5-latent RePaint causal windows (`16f/hop`), zero long-horizon drift.
- **True-HD `SR-832` Codec**: Encoder aligned to Official Wan2.1 VAE (`cos=0.9933`); compiled 24-ch `ResidualSRHead` (`+0.6 ms/f`) jointly refined with DrivingResNet Perceptual + PatchGAN directly against native `832×480` teachers.

---

## 🖼️ Visual Results

![AV2 Input vs Offline 3-Step vs RealityLens v4](assets/compare_v4_sheet.jpg)

<details>
<summary><b>More Visuals: 121-Frame Zero-Drift Rollout, SR-832 Decoder & HD MP4 (click to expand)</b></summary>

<br/>

**121-Frame (12.1 s) Stability @ 33.03 FPS**
![121-Frame Long Horizon Stability](assets/v4_long121_triptych.jpg)

**`SR-832` PatchGAN Decoder (`2.5 ms/f`) vs Official Wan2.1 VAE (`30 ms/f`)**
![SR-832 PatchGAN Decoder Comparison](assets/sr832_dec_compare.jpg)

Full-resolution side-by-side video: [assets/compare_v4_before_after.mp4](assets/compare_v4_before_after.mp4)

</details>

---

## ⚡ Quick Start

> Place pretrained base weights & AV2 data per [docs/REPRODUCTION_AND_OPTIMIZATION.md](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备), then run:

```bash
GPU=0 bash run_demo.sh                               # Default: Native 832x480 @ 32.9 FPS
VERIFY_CAUSALITY=1 GPU=0 bash run_demo.sh            # + Bit-identical causality verification
FRAMES=121 START=20 GPU=0 bash run_demo.sh           # 121-frame (12.1 s) zero-drift rollout
GPU=0 bash run_demo.sh mini 3                        # Legacy offline 3-step CausVid baseline
```

<details>
<summary><b>Key Environment Variables & Repository Map (click to expand)</b></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `GPU` / `FRAMES` / `START` | `3` / `65` / `48` | Target GPU index, clip length, starting tick |
| `WH` / `OUT_WH` | `640x368` / `832x480` | Latent diffusion resolution & SR output resolution |
| `STEPS` / `CONTROL` / `VAE_MODE` | `1000,522` / `half` / `tae` | Diffusion schedule, frontend cadence (`buffered`/`half`/`held`), VAE mode |
| `TONE_FINISH` / `VERIFY_CAUSALITY` | `1` / `0` | Luma micro-detail finish (`<0.12 ms/f`) & future-perturbation causality check |

```text
realitylens/         # Core package: config, frontend/, engine/, training/, evaluation/
scripts/             # run_realtime.py, train/01..05_*.py, eval/build_showcase.py
docs/                # ARCHITECTURE.md, BENCHMARKS.md, REPRODUCTION_AND_OPTIMIZATION.md
run_demo.sh          # Unified CLI entrypoint (v4 default + legacy mini 3 / 24)
```

</details>

---

## 📚 Documentation & License

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Modular `realitylens/` design, sequence diagram & extension hooks |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Per-commit chronological optimization & performance changelog |
| [docs/REPRODUCTION_AND_OPTIMIZATION.md](docs/REPRODUCTION_AND_OPTIMIZATION.md) | Copy-pasteable 1:1 training guide, pitfalls & 45–60 FPS roadmap |

Built on [mini-reality-view](third_party/mini-reality-view/), [DrivingForward](pipelines/mini-reality-view/frontend_src/), Wan2.1-VACE, CausVid, LightTAE v2, and Argoverse 2. See [LICENSE](LICENSE) & [NOTICE](NOTICE).
