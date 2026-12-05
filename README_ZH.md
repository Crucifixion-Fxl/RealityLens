<div align="center">

# RealityLens

**单卡 RTX 4090 · 原生 `832×480` HD · `33 FPS` 实时因果驾驶世界模型**

<p><a href="README.md"><b>English</b></a> &nbsp;|&nbsp; <b>简体中文</b></p>

[![Speed](https://img.shields.io/badge/RTX%204090-32.9--33.0%20FPS-brightgreen?style=for-the-badge)](docs/BENCHMARKS.md)
[![Speedup](https://img.shields.io/badge/Speedup-22.3%C3%97%20vs%20Offline-blue?style=for-the-badge)](#-性能与延迟)
[![Resolution](https://img.shields.io/badge/Output-Native%20832%C3%97480-orange?style=for-the-badge)](#%EF%B8%8F-画质对比)
[![VRAM](https://img.shields.io/badge/VRAM-8.29%20GiB-purple?style=for-the-badge)](#-性能与延迟)
[![Causality](https://img.shields.io/badge/Causality-Bit--Identical%20Pass-success?style=for-the-badge)](#-快速开始)

[快速开始](#-快速开始) · [架构设计](docs/ARCHITECTURE.md) · [性能演进志](docs/BENCHMARKS.md) · [1:1 复现与优化教程](docs/REPRODUCTION_AND_OPTIMIZATION.md)

<br/>

![RealityLens 32.9 FPS Side-by-Side Demo](assets/teaser_compare.gif)

<sub><b>左：</b>AV2 原始前视输入 &nbsp;|&nbsp; <b>中：</b>离线 3-Step（<code>832×480</code> @ <b>1.48 FPS</b>） &nbsp;|&nbsp; <b>右：</b><b>RealityLens v4</b>（<code>832×480</code> @ <b>32.9 FPS，提速 22.3×</b>）</sub>

</div>

---

## 📊 性能与延迟

在 **单卡 RTX 4090 (24 GB)**、AV2 Miami 留出路线（`d5fa4d54-74ba-369c-a758-636441ad7f07`，未参与任何训练）上实测：

![Speed vs Quality Pareto Frontier & Latency Breakdown](assets/benchmark_chart.png)

| 版本 | 输出分辨率 | 稳态 FPS | 单帧延迟 | 清晰度 (`@832_lap`) | 峰值显存 | 因果 / 稳定性 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 离线 3-Step (`Official VAE`) | `832×480` | `1.48` | `675.0 ms` | `711.1` *(100%)* | `~18.5 GiB` | 非因果 |
| 上代 `v3` (`512` 数据集) | `640×368` | `32.22` | `31.0 ms` | `111.1` *(原分 `282`)* | `7.50 GiB` | ✅ 通过 |
| **`v4` 默认 65 帧 (`2-Step + SR-832`)** | **`832×480`** | **`32.94`** | **`30.4 ms`** | **`584.9` (`5.26×` v3)** | **`8.29 GiB`** | **✅ 比特级通过** |
| **`v4` 长程 121 帧 (`12.1 s`)** | **`832×480`** | **`33.03`** | **`30.3 ms`** | **`544–587`（无衰减）** | **`8.29 GiB`** | **✅ 零漂移** |

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    A["7 路 AV2 JPEG<br/>半尺寸 DCT 异步预取"] --> B["FastAV2Frontend<br/>5 相机裁剪 + CUDA Graph<br/>+ 天空反射 PBR 自车 (11.3 ms/f)"]
    B --> C["LightTAE v2 编码<br/>cos=0.9933 (1.1 ms/f)"]
    C --> D["StreamingCausVidRT<br/>FP8 2-Step 45层合并<br/>RePaint 锚定 (15.3 ms/f)"]
    D --> E["SR-832 PatchGAN 解码<br/>640→832 + 纯亮度锐化<br/>(2.5 ms/f)"]
```

- **24× 前端提速**：`IMREAD_REDUCED_COLOR_2` 硬件半解码预取、5 相机无损体素投影、融合 Wigner-D SH-16 高斯头 + CUDA Graph，以及烘焙 G-buffer 实时天空反射 PBR 自车。
- **FP8 2-Step 因果去噪核心**：全 45 层 Rank-64 LoRA 合并进 `e4m3fn` `torch._scaled_mm` 权重（**`0 ms`** 额外开销），5-Latent RePaint 因果滑窗（`16 帧/跳`），121 帧长程零漂移。
- **True-HD `SR-832` 编解码器**：编码器对齐官方 Wan2.1 VAE（`cos=0.9933`）；编译态 24ch `ResidualSRHead`（`+0.6 ms/f`）结合驾驶域 ResNet 感知 + PatchGAN 与 DiT 联合微调，直出原生 `832×480`。

---

## 🖼️ 画质对比

![AV2 Input vs Offline 3-Step vs RealityLens v4](assets/compare_v4_sheet.jpg)

<details>
<summary><b>展开查看更多实测图：121 帧长程零漂移、SR-832 解码对比与高清视频</b></summary>

<br/>

**121 帧（12.1 秒）长程稳定性 @ `33.03 FPS`**
![121-Frame Long Horizon Stability](assets/v4_long121_triptych.jpg)

**`SR-832` PatchGAN 解码器（`2.5 ms/f`）vs 官方 Wan2.1 VAE（`30 ms/f`）**
![SR-832 PatchGAN Decoder Comparison](assets/sr832_dec_compare.jpg)

完整高清三栏对比视频：[assets/compare_v4_before_after.mp4](assets/compare_v4_before_after.mp4)

</details>

---

## ⚡ 快速开始

> 请先按 [1:1 复现教程 · 环境与权重准备](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备) 放置预训练基座与 AV2 数据，随后一键运行：

```bash
GPU=0 bash run_demo.sh                               # 默认：原生 832×480 @ 32.9 FPS
VERIFY_CAUSALITY=1 GPU=0 bash run_demo.sh            # + 严格窗口级因果比特校验
FRAMES=121 START=20 GPU=0 bash run_demo.sh           # 121 帧（12.1 秒）长程零漂移实测
GPU=0 bash run_demo.sh mini 3                        # 兼容旧版离线 3-Step CausVid 基准
```

<details>
<summary><b>展开查看常用环境变量与仓库结构</b></summary>

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `GPU` / `FRAMES` / `START` | `3` / `65` / `48` | 运行 GPU 编号、生成帧数、起始帧索引 |
| `WH` / `OUT_WH` | `640x368` / `832x480` | 潜空间扩散分辨率与 `SR-832` 超分输出分辨率 |
| `STEPS` / `CONTROL` / `VAE_MODE` | `1000,522` / `half` / `tae` | 去噪步长、前端采样频率（`buffered`/`half`/`held`）、VAE 模式 |
| `TONE_FINISH` / `VERIFY_CAUSALITY` | `1` / `0` | 零色偏纯亮度微观锐化（`<0.12 ms/f`）与未来帧扰动因果检验 |

```text
realitylens/         # 核心 Python 包：config、frontend/、engine/、training/、evaluation/
scripts/             # run_realtime.py、train/01..05_*.py、eval/build_showcase.py
docs/                # ARCHITECTURE.md、BENCHMARKS.md、REPRODUCTION_AND_OPTIMIZATION.md
run_demo.sh          # 统一入口脚本（默认 v4 32.9 FPS + 兼容离线 mini 3 / 24）
```

</details>

---

## 📚 深度文档与许可

| 文档 | 内容说明 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | `realitylens/` 模块化设计、流式时序图与二次开发扩展点 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | 按每次 Commit 递进记录的完整优化与性能演进日志 |
| [docs/REPRODUCTION_AND_OPTIMIZATION.md](docs/REPRODUCTION_AND_OPTIMIZATION.md) | 一比一可复制复现命令、核心踩坑实录与冲刺 `45–60 FPS` 路线图 |

基于 [mini-reality-view](third_party/mini-reality-view/)、[DrivingForward](pipelines/mini-reality-view/frontend_src/)、Wan2.1-VACE、CausVid、LightTAE v2 与 Argoverse 2 构建。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
