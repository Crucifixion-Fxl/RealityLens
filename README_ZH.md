<div align="center">

# RealityLens · Real-Time 33 FPS Driving World Model

**单卡 RTX 4090 · 原生 `832×480` HD · `32.8–33.0 FPS` · 严格窗口级因果 · 零长程漂移**

<p>
  <a href="README.md"><b>English</b></a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

[![Speed](https://img.shields.io/badge/RTX%204090-32.8--33.0%20FPS-brightgreen?style=for-the-badge)](docs/REPRODUCTION_AND_OPTIMIZATION.md)
[![Speedup](https://img.shields.io/badge/Speedup-22.2%C3%97%20vs%20Offline-blue?style=for-the-badge)](#-benchmark)
[![Resolution](https://img.shields.io/badge/Output-Native%20832%C3%97480-orange?style=for-the-badge)](#%EF%B8%8F-visual-comparison)
[![VRAM](https://img.shields.io/badge/Peak%20VRAM-8.29%20GiB-purple?style=for-the-badge)](#latency-breakdown-v4-默认配置每-16-帧稳态滑窗)
[![Causality](https://img.shields.io/badge/Causality-Bit--Identical%20Pass-success?style=for-the-badge)](#-causality-verification)

[快速开始](#-快速开始) · [架构指南](docs/ARCHITECTURE.md) · [性能演进志](docs/BENCHMARKS.md) · [1:1 复现与进阶优化教程](docs/REPRODUCTION_AND_OPTIMIZATION.md) · [项目结构](#-项目结构)

<br/>

![Real-Time 32.8 FPS Driving World Model Comparison](assets/teaser_compare.gif)

<sub><b>左：</b>AV2 原始前视相机输入 &nbsp;|&nbsp; <b>中：</b>离线 3-Step 基准（<code>832×480</code> @ <b>1.48 FPS</b>） &nbsp;|&nbsp; <b>右：</b><b>RealityLens v4 实时流式引擎</b>（<code>832×480</code> @ <b>32.8 FPS，提速 22.2×</b>）</sub>

</div>

---

## ✨ 核心亮点

**RealityLens** 面向 **Argoverse 2 (AV2) 7 相机环视跟车视角世界模型**，将原本离线耗时 `675 ms/帧`（`1.48 FPS`、`~18.5 GiB` 显存）的 **DrivingForward + Wan2.1-VACE / CausVid** 管线，系统性重构并端到端蒸馏为 **单卡 RTX 4090 上 `32.8–33.0 FPS`、原生 `832×480` 输出、严格因果且零长程漂移** 的实时流式世界模型：

- 🚀 **22.2× 端到端实时加速（`30.3–30.5 ms/帧`）**：单进程 GPU 常驻流式推理，消除前后端磁盘落盘；结合半尺寸硬件 DCT 预取、全子网 `torch.compile` + CUDA Graph、FP8 (`e4m3fn`) `torch._scaled_mm` 与无阻塞 CUDA Event 流水线。
- 🎨 **原生 `832×480` 高写实画质（清晰度达离线基准 82%）**：摒弃 `512×288` 放大目标，基于 43 条 AV2 路线构建原生 `832×480` 离线 3-Step 官方 Wan2.1 VAE 教师与真实 `1550×2048→832×480` 高清相机数据集，训练 **True-HD `SR-832` PatchGAN 实时解码器** 与 **全 45 层 Rank-64 联合对抗锐化 2-Step 生成器**，彻底消除早期版本的自车伪影与模糊涂抹。
- 🔒 **严格因果性 & 长程零漂移**：采用带 RePaint 前缀锚定的 5-Latent 因果滑窗（`overlap=1`，`16 帧/跳`），通过截断未来帧比特级一致性检验（`CAUSALITY PASSED: True`），121 帧（12.1 秒）连续生成无发暗、无清晰度衰减。
- 🛠️ **完整开源可复现**：提供从数据构建、快速编解码器蒸馏、SR-832 超分头训练、45 层 2-Step 端到端蒸馏到 Stage-2 联合对抗微调的全链路脚本与 [1:1 复现与继续优化指南](docs/REPRODUCTION_AND_OPTIMIZATION.md)。

---

## 🖼️ 效果对比

### 1. AV2 原图 vs 离线 3-Step (`1.48 FPS`) vs RealityLens v4 实时流式 (`32.8 FPS`)

![Side-by-Side Keyframe Comparison](assets/compare_v4_sheet.jpg)

> 完整高清对比视频可直接查看 [assets/compare_v4_before_after.mp4](assets/compare_v4_before_after.mp4)。

### 2. 121 帧（12.1 秒）长程稳定性验证（`33.03 FPS`，零自回归漂移）

![121-Frame Long Horizon Stability](assets/v4_long121_triptych.jpg)

### 3. `SR-832` PatchGAN 超分实时解码器效果（`2.5 ms/帧` 逼近 `30 ms/帧` 官方 Wan2.1 VAE）

![SR-832 PatchGAN Decoder Comparison](assets/sr832_dec_compare.jpg)

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    A["7-Cam AV2 JPEGs<br/>(Half-DCT 1/2 Decode<br/>10-Slot Async Prefetch)"] --> B["FastAV2Frontend<br/>5-Cam Voxel Fusion + Batched Heads<br/>FP16 + torch.compile + CUDA Graph<br/>+ Live-Sky PBR EgoCar<br/>(11.5 ms/f)"]
    B --> C["Distilled LightTAE v2 Encoder<br/>cos = 0.9933 vs Wan2.1 VAE<br/>(1.1 ms/f)"]
    C --> D["StreamingCausVidRT<br/>45-Block Rank-64 Merged FP8 DiT<br/>2-Step (1000→522) + RePaint Anchor<br/>Fused QKV + Flash SDPA + Compile<br/>(15.4 ms/f)"]
    D --> E["True-HD LightTAE v2 Decoder<br/>+ Compiled ResidualSRHead (640→832)<br/>+ Zero-Shift Luma Micro-Detail<br/>(2.5 ms/f)"]
    E --> F["Native 832×480 HD Stream<br/>32.8–33.0 FPS | 8.29 GiB VRAM"]
```

---

## 📊 基准评测

所有数据均在 **单卡 NVIDIA RTX 4090 (24 GB)**、AV2 Miami 留出评测路线（`d5fa4d54-74ba-369c-a758-636441ad7f07`，严格未参与任何训练）上实测得到：

| 方案 | 输出分辨率 | 稳态帧率 (RTX 4090) | 单帧延迟 | 加速比 | 清晰度 (`@832_lap`) | 峰值显存 | 因果校验 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 离线基准 CausVid 3-Step (`Official VAE`) | `832×480` | `1.48 FPS` | `675.0 ms` | `1.0×` | `711.1` | `~18.5 GiB` | 非因果 |
| 3-Step 实时流式 (`Hybrid VAE`) | `832×480` | `10.09 FPS` | `99.1 ms` | `6.8×` | `~640` | `12.80 GiB` | 通过 |
| `v3` 实时流式 (`512` 数据集 + 旧 TAE) | `640×368` | `32.22 FPS` | `31.0 ms` | `21.8×` | `111.1` *(原分 `282.4`)* | `7.50 GiB` | 通过 |
| **`v4` 默认 65 帧（2-Step + SR-832）** | **`832×480`** | **`32.79 FPS`** | **`30.5 ms`** | **`22.2×`** | **`584.9`** | **`8.29 GiB`** | **✅ Pass** |
| **`v4` 长程 121 帧（12.1 秒）** | **`832×480`** | **`33.03 FPS`** | **`30.3 ms`** | **`22.3×`** | **`544–587`（零衰减）** | **`8.29 GiB`** | **✅ 零漂移** |

### Latency Breakdown (`v4` 默认配置，每 16 帧稳态滑窗)

| 模块 | 单窗耗时 (16 帧) | 折合单帧延迟 | 占比 | 关键优化手段 |
| --- | :---: | :---: | :---: | --- |
| **7 相机前端 (`FastAV2Frontend`)** | `180.8 ms` | `11.3 ms/f` | 37.3% | `IMREAD_REDUCED_COLOR_2` 硬件半解码 + 5 相机无损裁剪 + CUDA Graph |
| **快速编码 (`StreamLightTAE Enc`)** | `17.9 ms` | `1.1 ms/f` | 3.7% | 因果蒸馏对齐官方 Wan2.1 VAE (`cos = 0.9933`) |
| **核心去噪 (`FP8 2-Step DiT`)** | `245.5 ms` | `15.3 ms/f` | 50.7% | `torch._scaled_mm` FP8 + Fused QKV + Flash SDPA + `torch.compile` |
| **超分解码 (`LightTAE Dec + SR-832`)** | `40.2 ms` | `2.5 ms/f` | 8.3% | 编译态 24ch `ResidualSRHead` + 零色偏纯亮度微观锐化 (`<0.12 ms/f`) |
| **端到端总计 (End-to-End)** | **`484.4 ms`** | **`30.3 ms/f`** | **100%** | **`33.03 FPS` · 峰值显存 `8.29 GiB`** |

---

## ⚡ 快速开始

### 1. 环境与权重准备

本仓库仅托管轻量代码与展示素材，预训练基座权重与 AV2 数据需按 [1:1 复现教程 · 环境与数据准备](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备) 放置到 `pipelines/mini-reality-view/models/`、`data/` 与 `outputs/`。

### 2. 一键运行实时流式推理

```bash
# 默认模式：原生 832×480 @ 32.8 FPS（GPU=3 可按需改为 GPU=0）
GPU=0 bash run_demo.sh

# 启用严格窗口级因果性比特校验（验证修改 t>=cut 输入不影响 cut 之前任意像素）
VERIFY_CAUSALITY=1 GPU=0 bash run_demo.sh

# 121 帧（12.1 秒）长程稳定性测试（~33.0 FPS）
FRAMES=121 START=20 GPU=0 bash run_demo.sh

# 最高精 3-Step 全高清模式（~10.1 FPS，Hybrid VAE）
WH=832x480 OUT_WH=832x480 STEPS=1000,757,522 VAE_MODE=hybrid LORA2=none GPU=0 bash run_demo.sh

# 兼容旧版离线模式（3-Step CausVid / 24-Step Wan VACE）
GPU=0 bash run_demo.sh mini 3
GPU=0 bash run_demo.sh mini 24
```

<details>
<summary><b>常用环境变量配置一览（点击展开）</b></summary>

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `GPU` | `3` | 指定运行 GPU 编号 |
| `WH` | `640x368` | 潜空间扩散分辨率（`8` 的倍数） |
| `OUT_WH` | `832x480` | `SR-832` 超分输出分辨率 |
| `STEPS` | `1000,522` | CausVid 去噪时间步（如 `1000,757,522` 为 3-Step） |
| `CONTROL` | `half` | 前端采样策略：`buffered` (10 Hz) / `half` (5 Hz) / `held` (2.5 Hz) |
| `VAE_MODE` | `tae` | `tae` (全快速编解码) / `hybrid` (官方编码+快速解码) / `official` |
| `TONE_FINISH` | `1` | `1` 开启零色偏纯亮度微观锐化；`0` 关闭 |
| `VERIFY_CAUSALITY` | `0` | `1` 开启严格因果性截断测试 |
| `FRAMES` / `START` | `65` / `48` | 回放帧数与起始索引 |
| `AV2_LORA` / `LORA2` | 自动检测默认权重 | 分别指定前置 VACE LoRA 与后置 45 层蒸馏 LoRA（设为 `none` 禁用） |

</details>

---

## 🔒 严格因果性校验

`realtime_demo.py --verify-causality` 会在推理结束后自动执行截断扰动测试：将 `t >= 17` 与 `t >= 33` 之后的所有 7 路相机输入替换为随机噪声，验证此前已发射窗口的全部输出帧与基准输出 **逐比特完全一致 (`np.array_equal == True`)**，且截断之后输出正常响应变化。

---

## 📁 项目结构

```text
.
├── pyproject.toml                                # Python 包元数据 (`realitylens`)
├── run_demo.sh                                   # 统一入口（默认 v4 32.9 FPS 实时流式 + 兼容离线 3/24 步）
├── README.md / README_ZH.md                      # 中英文双语文档
├── assets/                                       # README 展示动图、对比长图与高清对比视频
├── docs/
│   ├── BENCHMARKS.md                             # ⭐ 按 Commit 递进记录的完整性能与画质演进志
│   ├── ARCHITECTURE.md                           # 模块化架构设计与二次开发扩展点指南
│   └── REPRODUCTION_AND_OPTIMIZATION.md          # ⭐ 一比一完整复现教程 & 进阶画质/速度优化路线图
├── realitylens/                                  # ⭐ 清晰解耦的核心 Python 包
│   ├── config.py                                 #   类型化配置 (FrontendConfig, EngineConfig, RunPaths)
│   ├── frontend/                                 #   AV2 半解码预取、G-buffer PBR 自车、编译态 FastAV2Frontend
│   ├── engine/                                   #   FP8Linear、StreamLightTAE + SR-832、StreamingCausVidRT、RealTimeVACE
│   ├── training/                                 #   驾驶域感知/PatchGAN/高频损失、可微因果编解码、数据集封装
│   └── evaluation/                               #   严格比特级因果检验与清晰度/接缝/PSNR 指标
├── scripts/
│   ├── run_realtime.py                           # 实时流式推理 CLI（`run_demo.sh` 默认入口）
│   ├── train/
│   │   ├── 01_build_hd832_teacher.py             # Stage 1：构建原生 832×480 离线 3-Step 教师 + 真实 AV2 高清数据集
│   │   ├── 02_train_hd832_codec.py               # Stage 2a：原生 832×480 近无损编码器 (0.9933) 与 PatchGAN 解码器
│   │   ├── 03_train_sr832_decoder.py             # Stage 2b：640×368 → 832×480 ResidualSRHead PatchGAN 训练
│   │   ├── 04_distill_2step_sr832.py             # Stage 3：全 45 层 Rank-64 2-Step 端到端蒸馏
│   │   └── 05_joint_refine_v4.py                 # Stage 4：Stage-2 DiT LoRA + SR-832 超分头联合对抗锐化微调
│   └── eval/
│       └── build_showcase.py                     # 三栏对比视频、关键帧与长程指标生成脚本
├── pipelines/mini-reality-view/                  # 离线旧版管线与向后兼容垫片
└── third_party/
    ├── mini-reality-view/                        # 上游 mini-reality-view 核心依赖代码
    └── mini-av2-support/                         # AV2 相机标定、自车 PBR 网格与光栅化支持
```

---

## 📖 复现与进阶优化指南

想从零一比一复现本仓库的全部训练与加速链路，或继续将画质/速度推向更高上限（如 **DMD2/Score Distillation、FP4/Blackwell、10 Hz 3D 高斯位姿重投影、前后端双流异步流水线**），请直接阅读：

👉 **[完整一比一复现与进阶优化教程 (`docs/REPRODUCTION_AND_OPTIMIZATION.md`)](docs/REPRODUCTION_AND_OPTIMIZATION.md)**

---

## 🙏 致谢与许可

- 上游架构与基础组件致谢：[mini-reality-view](third_party/mini-reality-view/)、[DrivingForward](pipelines/mini-reality-view/frontend_src/)、Wan2.1-VACE、CausVid、LightTAE v2 与 Argoverse 2 Sensor Dataset。
- 许可证请参见根目录 [LICENSE](LICENSE)、[NOTICE](NOTICE) 及 [third_party/mini-av2-support/THIRD_PARTY.md](third_party/mini-av2-support/THIRD_PARTY.md)。
