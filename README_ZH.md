<div align="center">

# RealityLens

**单卡 RTX 4090 · 原生 `832×480` HD · `33 FPS` 实时因果驾驶世界模型**

<p><a href="README.md"><b>English</b></a> &nbsp;|&nbsp; <b>简体中文</b></p>

[![RTX 4090](https://img.shields.io/badge/RTX%204090-32.9--33.0%20FPS-brightgreen?style=flat-square)](docs/BENCHMARKS.md)
[![Speedup](https://img.shields.io/badge/Speedup-22.3%C3%97-blue?style=flat-square)](#-性能与延迟)
[![Output](https://img.shields.io/badge/Output-832%C3%97480%20HD-orange?style=flat-square)](#)
[![VRAM](https://img.shields.io/badge/VRAM-8.29%20GiB-purple?style=flat-square)](#-性能与延迟)
[![Causality](https://img.shields.io/badge/Causality-Bit--Identical-success?style=flat-square)](#-快速开始)

[快速开始](#-快速开始) · [架构设计](docs/ARCHITECTURE.md) · [性能志与图集](docs/BENCHMARKS.md) · [1:1 复现与优化教程](docs/REPRODUCTION_AND_OPTIMIZATION.md)

<br/>

![RealityLens 32.9 FPS Side-by-Side Demo](assets/teaser_compare.gif)

<sub><b>左：</b>AV2 前视原图 &nbsp;|&nbsp; <b>中：</b>离线 3-Step（<code>832×480</code> @ <b>1.48 FPS</b>） &nbsp;|&nbsp; <b>右：</b><b>RealityLens v4</b>（<code>832×480</code> @ <b>32.9 FPS，提速 22.3×</b>） · <a href="assets/compare_v4_before_after.mp4">高清对比视频</a> · <a href="assets/compare_v4_sheet.jpg">关键帧对比</a> · <a href="assets/v4_long121_triptych.jpg">121 帧零漂移</a></sub>

</div>

---

## 📊 性能与延迟

单卡 **RTX 4090 (24 GB)**、AV2 Miami 留出评测路线（`d5fa4d54-74ba-369c-a758-636441ad7f07`）实测：

![Speed vs Quality Pareto Frontier & Latency Breakdown](assets/benchmark_chart.png)

| 版本 | 输出分辨率 | 稳态 FPS | 单帧延迟 | `@832_lap` | 峰值显存 | 因果 / 稳定性 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 离线 3-Step (`Official VAE`) | `832×480` | `1.48` | `675.0 ms` | `711.1` | `~18.5 GiB` | 非因果 |
| 上代 `v3` (`512` 数据集) | `640×368` | `32.22` | `31.0 ms` | `111.1` | `7.50 GiB` | ✅ 通过 |
| **`v4` 默认 65 帧 (`2-Step + SR-832`)** | **`832×480`** | **`32.94`** | **`30.4 ms`** | **`584.9`** | **`8.29 GiB`** | **✅ 比特级通过** |
| **`v4` 长程 121 帧 (`12.1 s`)** | **`832×480`** | **`33.03`** | **`30.3 ms`** | **`544–587`** | **`8.29 GiB`** | **✅ 零漂移** |

---

## 🏗️ 管线架构

```mermaid
flowchart LR
    A["7 路 AV2<br/>半尺寸 DCT 预取"] --> B["FastAV2Frontend<br/>5 相机 + CUDA Graph<br/>PBR 自车 (11.3 ms/f)"]
    B --> C["LightTAE 编码<br/>cos=0.9933 (1.1 ms/f)"]
    C --> D["StreamingCausVidRT<br/>FP8 2-Step 45层合并<br/>RePaint (15.3 ms/f)"]
    D --> E["SR-832 PatchGAN 解码<br/>640→832 + 纯亮度锐化<br/>(2.5 ms/f)"]
```

---

## ⚡ 快速开始

> 请按 [1:1 复现教程 · 环境与权重准备](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备) 放置基座权重与 AV2 数据后运行：

```bash
GPU=0 bash run_demo.sh                        # 默认：原生 832×480 @ 32.9 FPS
VERIFY_CAUSALITY=1 GPU=0 bash run_demo.sh     # + 严格窗口级因果比特校验
FRAMES=121 START=20 GPU=0 bash run_demo.sh    # 121 帧（12.1 秒）长程零漂移实测
GPU=0 bash run_demo.sh mini 3                 # 兼容旧版离线 3-Step 基准
```

---

## 📚 文档与结构

- **`realitylens/`** — 核心模块化包（`frontend/`、`engine/`、`training/`、`evaluation/`）
- **`scripts/`** — 实时入口（`run_realtime.py`）与 5 阶段训练脚本（`train/01..05_*.py`）
- **[架构设计](docs/ARCHITECTURE.md)** · **[性能演进志](docs/BENCHMARKS.md)** · **[1:1 复现与进阶优化教程](docs/REPRODUCTION_AND_OPTIMIZATION.md)**

基于 [mini-reality-view](third_party/mini-reality-view/)、[DrivingForward](pipelines/mini-reality-view/frontend_src/)、Wan2.1-VACE、CausVid、LightTAE v2 与 Argoverse 2 构建。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
