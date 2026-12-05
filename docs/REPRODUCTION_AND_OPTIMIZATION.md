# RealityLens · 1:1 完整复现与进阶优化教程

本文档提供 **RealityLens (`v4`, 原生 `832×480` @ `32.8–33.0 FPS`)** 从零开始的一比一复现命令、每阶段预期指标、关键踩坑实录，以及继续将画质推近离线 `100%` 甚至冲击 `45–60 FPS` 的工程优化路线图。

---

## 目录

1. [环境与基础权重准备](#1-环境与基础权重准备)
2. [一比一全流程复现（Step 0 → Step 5）](#2-一比一全流程复现step-0--step-5)
3. [核心工程踩坑实录（避免重复踩雷）](#3-核心工程踩坑实录避免重复踩雷)
4. [进阶优化路线图（继续提升画质与帧率）](#4-进阶优化路线图继续提升画质与帧率)

---

## 1. 环境与基础权重准备

### 1.1 软硬件要求
- **GPU**：单卡 NVIDIA RTX 4090 (24 GB) 或同等 Ada / Hopper / Blackwell 架构 GPU（支持 FP8 `e4m3fn` `torch._scaled_mm`）
- **基础环境**：PyTorch `2.9.0+cu130`、`diffusers 0.35.2`、`flash_attn 2.7.4`、`triton 3.4.0`、`peft`、`opencv-python`、`safetensors`、`ffmpeg`
- **容器运行时**：示例脚本默认使用 `local/orv-full:25.10`（含 `/workspace/.venv/bin/python`）；若在宿主机直接运行，只需将 `docker run ...` 替换为直接执行对应 `/workspace/.venv/bin/python /pipeline/*.py` 命令即可。

> **重要环境变量提示**：当以非 root 用户（`--user "$(id -u):$(id -g)"`）运行 `torch.compile` 时，必须传入：
> ```bash
> -e USER=orv -e LOGNAME=orv -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton
> ```
> 并将 `$PWD/tmp/inductor_cache` 挂载到 `/inductor`，以便跨进程复用 Inductor / Triton 编译缓存。

### 1.2 所需目录与基础权重布局

本仓库代码与权重解耦，复现前请准备以下目录（均已写入 `.gitignore`）：

```text
├── data/
│   ├── av2-reference/d5fa4d54-74ba-369c-a758-636441ad7f07/   # Miami 留出评测路线（严格不参与训练！）
│   │   ├── calibration/
│   │   └── sensors/cameras/ring_{front_center,front_left,front_right,side_left,side_right,rear_left,rear_right}/
│   └── av2-sensor/train/                                     # ≥43 条 AV2 Sensor 官方训练路线（含 7 相机与标定）
├── pipelines/mini-reality-view/
│   ├── generator.pt                                          # CausVid 1.3B 预训练基座权重 (~5.3 GB)
│   └── models/
│       ├── vace/                                             # Wan2.1-VACE-1.3B (transformer + official vae)
│       ├── df/depth_net.pth                                  # DrivingForward ResNet-18 深度/高斯权重（兼作驾驶域感知特征提取器）
│       └── lightvae/lighttaew2_1_v2.safetensors              # 原始 LightTAE v2.1 初始权重
└── outputs/mini-reality-view-rt/
    └── av2_base_664/checkpoint-00250.pt                      # 前置 AV2 VACE Rank-16 基础 LoRA（可由 av2_lora.py / run_av2_full.sh 训得）
```

---

## 2. 一比一全流程复现（Step 0 → Step 5）

下面所有命令均在仓库根目录执行，单卡 RTX 4090 全程总耗时约 **70 分钟**。请先设置公共变量（按需修改 `GPU`）：

```bash
export ROOT="$(pwd -P)"
export GPU=3   # 按你的空闲卡编号修改，如 GPU=0
mkdir -p "$ROOT/tmp/inductor_cache"
```

---

### Step 0：生成离线基准（`Before`，可选对照）

```bash
GPU=$GPU bash run_demo.sh mini 3
```
- **预期基准**：`832×480`，`1.48 FPS`（`~675 ms/帧`），`lap_sharp ≈ 711.1`，峰值显存 `~18.5 GiB`。

---

### Step 1：构建原生 `832×480` HD 教师 + 真实 AV2 高清相机数据集（约 8.5 分钟）

核心脚本：[01_build_hd832_teacher.py](../scripts/train/01_build_hd832_teacher.py)

从 `data/av2-sensor/train` 中自动筛选 40 条训练路线 + 3 条验证路线（每条取 2 个严格 7 相机时间同步的 10 Hz 17 帧片段，共 86 片段，**严格排除评测路线 `d5fa4d54-74ba-369c-a758-636441ad7f07`**），保存：
- 原生 `832×480` 跟车控制图与覆盖掩码（`ctrl_rgb`, `ctrl_cov`）
- 官方 Wan2.1 VAE 上下文（`ctx_off`）
- 离线 `832×480` 3-Step CausVid 教师潜变量与官方 VAE 解码帧（`x0_teacher`, `rgb_teacher`）
- 原始 `1550×2048 → 832×480` 中心裁切高清前摄实拍帧与官方 VAE 潜变量（`rgb_real_hd`, `x0_real_hd`）

```bash
OUT="$ROOT/tmp/mini-reality-view-av2/hd832_teacher"
mkdir -p "$OUT"

docker run --rm --network=none --gpus "device=$GPU" --shm-size=6g --user "$(id -u):$(id -g)" \
  -e HOME=/work -e USER=orv -e LOGNAME=orv \
  -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton \
  -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/repo:/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
  -v "$ROOT/realitylens:/repo/realitylens:ro" \
  -v "$ROOT/scripts:/repo/scripts:ro" \
  -v "$ROOT/.venv:/workspace/.venv:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/deps:/orvdeps:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/lib:/local-libs:ro" \
  -v "$ROOT/third_party/mini-reality-view:/mini:ro" \
  -v "$ROOT/third_party/mini-av2-support:/rv:ro" \
  -v "$ROOT/data/av2-sensor/train:/av2_train:ro" \
  -v "$ROOT/pipelines/mini-reality-view:/pipeline:ro" \
  -v "$ROOT/pipelines/mini-reality-view/models:/work/models:ro" \
  -v "$ROOT/pipelines/mini-reality-view/deps:/work/deps:ro" \
  -v "$ROOT/pipelines/mini-reality-view/frontend_src:/work/frontend_src:ro" \
  -v "$ROOT/pipelines/mini-reality-view/generator.pt:/work/generator.pt:ro" \
  -v "$ROOT/outputs/mini-reality-view-rt/av2_base_664/checkpoint-00250.pt:/lora.pt:ro" \
  -v "$ROOT/tmp/inductor_cache:/inductor" \
  -v "$OUT:/out" \
  -w /work --entrypoint /bin/bash local/orv-full:25.10 -ec '
    export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
    /workspace/.venv/bin/python /repo/scripts/train/01_build_hd832_teacher.py \
      --lora /lora.pt --out /out --train-drives 40 --val-drives 3 --clips-per-drive 2
  '
```

- **验收标准**：输出 `80` 个 `train/*.pt` 与 `6` 个 `val/*.pt`，无跳帧，`teacher_sharp ≈ 460–940`。

---

### Step 2a：训练原生 `832×480` 近无损编码器 + True-HD PatchGAN 解码器（约 12 分钟）

核心脚本：[02_train_hd832_codec.py](../scripts/train/02_train_hd832_codec.py)

先对齐 `StreamLightTAE.encoder` 至官方 Wan2.1 VAE 的 `832×480` 潜空间（6 轮），再使用 `L1 + DrivingResNetPerceptual + Sobel + Laplacian + SSIM + MultiScalePatchD` 训练解码器（12 轮）。

```bash
OUT="$ROOT/outputs/mini-reality-view-rt/hd832_codec"
mkdir -p "$OUT"

docker run --rm --network=none --gpus "device=$GPU" --shm-size=6g --user "$(id -u):$(id -g)" \
  -e HOME=/work -e USER=orv -e LOGNAME=orv \
  -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton \
  -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/repo:/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
  -v "$ROOT/realitylens:/repo/realitylens:ro" \
  -v "$ROOT/scripts:/repo/scripts:ro" \
  -v "$ROOT/.venv:/workspace/.venv:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/deps:/orvdeps:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/lib:/local-libs:ro" \
  -v "$ROOT/third_party/mini-reality-view:/mini:ro" \
  -v "$ROOT/third_party/mini-av2-support:/rv:ro" \
  -v "$ROOT/pipelines/mini-reality-view:/pipeline:ro" \
  -v "$ROOT/pipelines/mini-reality-view/models:/work/models:ro" \
  -v "$ROOT/pipelines/mini-reality-view/deps:/work/deps:ro" \
  -v "$ROOT/tmp/mini-reality-view-av2/hd832_teacher:/hd832:ro" \
  -v "$ROOT/tmp/inductor_cache:/inductor" \
  -v "$OUT:/out" \
  -w /work --entrypoint /bin/bash local/orv-full:25.10 -ec '
    export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
    /workspace/.venv/bin/python /repo/scripts/train/02_train_hd832_codec.py \
      --init-tae /work/models/lightvae/lighttaew2_1_v2.safetensors \
      --data /hd832 --out /out --enc-epochs 6 --dec-epochs 12
  '

cp "$OUT/lighttaew2_1_v2_hd832_rt.safetensors" \
   "$ROOT/pipelines/mini-reality-view/models/lightvae/lighttaew2_1_v2_av2_rt.safetensors"
```

- **验收标准**：`val_cos_keep ≥ 0.993`（`val_mae_keep ≤ 0.059`），`val_psnr_db ≈ 28.97 dB`，`val_lap_pred ≈ 460+`。

---

### Step 2b：训练 `640×368 → 832×480` `ResidualSRHead` 超分 PatchGAN 解码器（约 12 分钟）

核心脚本：[03_train_sr832_decoder.py](../scripts/train/03_train_sr832_decoder.py)

冻结 Step 2a 已达 `0.9933` 的编码器，自动缓存 86 个 `640×368` 官方 VAE 教师潜变量到 `tmp/mini-reality-view-av2/hd832_lat640`，并联合训练解码器与 24 通道残差超分头 `ResidualSRHead`（`+0.6 ms/f`），直出原生 `832×480`。

```bash
OUT="$ROOT/outputs/mini-reality-view-rt/hd832_sr_codec"
CACHE="$ROOT/tmp/mini-reality-view-av2/hd832_lat640"
mkdir -p "$OUT" "$CACHE"

docker run --rm --network=none --gpus "device=$GPU" --shm-size=6g --user "$(id -u):$(id -g)" \
  -e HOME=/work -e USER=orv -e LOGNAME=orv \
  -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton \
  -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/repo:/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
  -v "$ROOT/realitylens:/repo/realitylens:ro" \
  -v "$ROOT/scripts:/repo/scripts:ro" \
  -v "$ROOT/.venv:/workspace/.venv:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/deps:/orvdeps:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/lib:/local-libs:ro" \
  -v "$ROOT/third_party/mini-reality-view:/mini:ro" \
  -v "$ROOT/third_party/mini-av2-support:/rv:ro" \
  -v "$ROOT/pipelines/mini-reality-view:/pipeline:ro" \
  -v "$ROOT/pipelines/mini-reality-view/models:/work/models:ro" \
  -v "$ROOT/pipelines/mini-reality-view/deps:/work/deps:ro" \
  -v "$ROOT/tmp/mini-reality-view-av2/hd832_teacher:/hd832:ro" \
  -v "$CACHE:/cache640" \
  -v "$ROOT/tmp/inductor_cache:/inductor" \
  -v "$OUT:/out" \
  -w /work --entrypoint /bin/bash local/orv-full:25.10 -ec '
    export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
    /workspace/.venv/bin/python /repo/scripts/train/03_train_sr832_decoder.py \
      --data /hd832 --cache640 /cache640 --out /out --epochs 14
  '

cp "$OUT/lighttaew2_1_v2_hd832_sr.safetensors" \
   "$ROOT/pipelines/mini-reality-view/models/lightvae/lighttaew2_1_v2_av2_rt.safetensors"
```

- **验收标准**：原生 `832×480` 清晰度较双线性放大暴涨 **3.26×**（`val_lap_pred: 112.5 → 366.9`），`val_percep` 从 `0.1994` 降至 `0.1803`；查看 `$OUT/sr832_dec_compare.jpg` 确认与原生 `832×480` 官方 VAE 高度接近。

---

### Step 3：全 45 层 Rank-64 2-Step (`1000 → 522`) 端到端蒸馏（约 25 分钟）

核心脚本：[04_distill_2step_sr832.py](../scripts/train/04_distill_2step_sr832.py)

开放全部 30 层 Base Block + 15 层 VACE Block 的 Rank-64 LoRA（95.85M 参数，部署时合并进 FP8 权重零额外开销），同时包含 50% RePaint 首帧前缀锚定模拟（与流式滑窗完全一致），穿过冻结的 `SR-832` 解码器在原生 `832×480` 像素空间端到端监督。

```bash
OUT="$ROOT/outputs/mini-reality-view-rt/hd832_2step_sr"
mkdir -p "$OUT"

docker run --rm --network=none --gpus "device=$GPU" --shm-size=6g --user "$(id -u):$(id -g)" \
  -e HOME=/work -e USER=orv -e LOGNAME=orv \
  -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton \
  -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/repo:/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
  -v "$ROOT/realitylens:/repo/realitylens:ro" \
  -v "$ROOT/scripts:/repo/scripts:ro" \
  -v "$ROOT/.venv:/workspace/.venv:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/deps:/orvdeps:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/lib:/local-libs:ro" \
  -v "$ROOT/third_party/mini-reality-view:/mini:ro" \
  -v "$ROOT/third_party/mini-av2-support:/rv:ro" \
  -v "$ROOT/pipelines/mini-reality-view:/pipeline:ro" \
  -v "$ROOT/pipelines/mini-reality-view/models:/work/models:ro" \
  -v "$ROOT/pipelines/mini-reality-view/deps:/work/deps:ro" \
  -v "$ROOT/pipelines/mini-reality-view/generator.pt:/work/generator.pt:ro" \
  -v "$ROOT/outputs/mini-reality-view-rt/av2_base_664/checkpoint-00250.pt:/base_lora.pt:ro" \
  -v "$ROOT/tmp/mini-reality-view-av2/hd832_teacher:/hd832:ro" \
  -v "$ROOT/tmp/mini-reality-view-av2/hd832_lat640:/cache640:ro" \
  -v "$ROOT/tmp/inductor_cache:/inductor" \
  -v "$OUT:/out" \
  -w /work --entrypoint /bin/bash local/orv-full:25.10 -ec '
    export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
    /workspace/.venv/bin/python /repo/scripts/train/04_distill_2step_sr832.py \
      --base-lora /base_lora.pt \
      --tae-path /work/models/lightvae/lighttaew2_1_v2_av2_rt.safetensors \
      --data /hd832 --cache640 /cache640 --out /out \
      --steps 140 --grad-accum 4 --lr-g 3.5e-5 --lr-d 1.5e-4 --rank 64
  '
```

- **验收标准**：`val_lat_cos` 从 `0.8923` 升至 `0.922+`，`val_percep_vs_teacher` 从 `0.3263` 降至 `0.2844`，`val_psnr_vs_teacher ≈ 19.67 dB`。

---

### Step 4：Stage-2 DiT LoRA + `SR-832` 超分头联合对抗锐化微调（约 13 分钟）

核心脚本：[05_joint_refine_v4.py](../scripts/train/05_joint_refine_v4.py)

消除 Step 2b（在 3-Step 官方潜变量上训练 `SR-832`）与实时 2-Step 学生潜变量之间的域偏移，联合微调 45 层 DiT LoRA 与 `SR-832` 超分尾部，降低回归平滑权重、加大感知/拉普拉斯/局域高频能量与 PatchGAN 对抗权重。

```bash
OUT="$ROOT/outputs/mini-reality-view-rt/v4_joint_refine"
mkdir -p "$OUT"

docker run --rm --network=none --gpus "device=$GPU" --shm-size=6g --user "$(id -u):$(id -g)" \
  -e HOME=/work -e USER=orv -e LOGNAME=orv \
  -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton \
  -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/repo:/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
  -v "$ROOT/realitylens:/repo/realitylens:ro" \
  -v "$ROOT/scripts:/repo/scripts:ro" \
  -v "$ROOT/.venv:/workspace/.venv:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/deps:/orvdeps:ro" \
  -v "$ROOT/tmp/mini-reality-view-runtime/lib:/local-libs:ro" \
  -v "$ROOT/third_party/mini-reality-view:/mini:ro" \
  -v "$ROOT/third_party/mini-av2-support:/rv:ro" \
  -v "$ROOT/pipelines/mini-reality-view:/pipeline:ro" \
  -v "$ROOT/pipelines/mini-reality-view/models:/work/models:ro" \
  -v "$ROOT/pipelines/mini-reality-view/deps:/work/deps:ro" \
  -v "$ROOT/pipelines/mini-reality-view/generator.pt:/work/generator.pt:ro" \
  -v "$ROOT/outputs/mini-reality-view-rt/av2_base_664/checkpoint-00250.pt:/base_lora.pt:ro" \
  -v "$ROOT/outputs/mini-reality-view-rt/hd832_2step_sr/hd832_2step_sr_best.pt:/stage1_lora.pt:ro" \
  -v "$ROOT/outputs/mini-reality-view-rt/hd832_sr_codec/lighttaew2_1_v2_hd832_sr.safetensors:/init_tae.safetensors:ro" \
  -v "$ROOT/tmp/mini-reality-view-av2/hd832_teacher:/hd832:ro" \
  -v "$ROOT/tmp/mini-reality-view-av2/hd832_lat640:/cache640:ro" \
  -v "$ROOT/tmp/inductor_cache:/inductor" \
  -v "$OUT:/out" \
  -w /work --entrypoint /bin/bash local/orv-full:25.10 -ec '
    export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
    /workspace/.venv/bin/python /repo/scripts/train/05_joint_refine_v4.py \
      --base-lora /base_lora.pt --stage1-lora /stage1_lora.pt \
      --tae-path /init_tae.safetensors \
      --data /hd832 --cache640 /cache640 --out /out \
      --steps 70 --grad-accum 4 --lr-dit 1.5e-5 --lr-sr 3.0e-4 --lr-d 2.0e-4 --rank 64
  '

# 部署联合微调后的 SR-832 编解码器权重
cp "$OUT/v4_joint_tae_best.safetensors" \
   "$ROOT/pipelines/mini-reality-view/models/lightvae/lighttaew2_1_v2_av2_rt.safetensors"
```

---

### Step 5：端到端实时验收（帧率、严格因果性、121 帧长程稳定性）

```bash
# 1. 默认 65 帧 + 严格因果校验（预期 steady >= 32.5 FPS, CAUSALITY PASSED: True, 832x480）
VERIFY_CAUSALITY=1 GPU=$GPU bash run_demo.sh

# 2. 121 帧（12.1 秒）长程稳定性测试（预期 steady ~33.0 FPS, 零漂移）
FRAMES=121 START=20 GPU=$GPU bash run_demo.sh
```

---

## 3. 核心工程踩坑实录（避免重复踩雷）

在将系统从 `1.48 FPS` 推至 `33.0 FPS` 且画质拉齐离线 `832×480` 的过程中，以下 6 条实测结论最值得牢记：

1. **后置 45 层 LoRA 的合并顺序绝不能错**：`--lora2` 同时修改 30 层 base blocks 与 15 层 VACE blocks，必须在 `load_backbone_weights(generator.pt)` **之后** 合并；否则 `swap_backbone` 会静默覆盖掉所有 30 层 base block 的 LoRA 权重。
2. **绝不要开启 `--vace-reuse`（跨步复用 step-0 VACE hints）**：尽管可省 33% FLOPs，但 `vace_blocks` 强依赖 `(timestep, hidden_states)`，复用 `t=1000` 特征给 `t=522` 会导致严重油画涂抹感。
3. **长程跟车不要用自回归 Frame-wise CF++ (`framewise-2step.pt`)**：在 >2 秒的长程 rollout 上会出现明显变暗与模糊漂移；而 `StreamingCausVidRT`（5-Latent 滑窗 + RePaint 前缀锚定）在 121 帧以上依然零漂移。
4. **原生 `832×480` 1-Step vs `640×368` 2-Step + `SR-832`**：二者单窗耗时几乎完全相等（均约 `485–495 ms / 16 帧`，`~32–33 FPS`），但 2-Step 迭代去噪在动态车辆、壁画笔触和遮挡补全上的几何稳定性远胜 1-Step，搭配编译态 `SR-832` 残差超分头实现了速度与清晰度的双赢。
5. **不要低估 CPU 预取与同步开销**：7 路 `2048×1550` 全尺寸 JPEG 解码 + PCIe 上传曾吃掉 `~35 ms/窗`，改为 `cv2.IMREAD_REDUCED_COLOR_2`（半尺寸硬件 DCT 解码仍远高于 `640×352` 前端输入）+ 10 槽位缓冲 + CUDA Event 无阻塞计时后，白捡 `+2.5–3.0 FPS`。
6. **避免在 `AV2Heads` 上盲目上 TensorRT FP16**：高斯头中的 `softplus(beta=100)` 在纯 FP16 下易溢出产生数值误差；采用 `FP16 autocast` 网络主体 + `FP32` 几何/裁剪/光栅化 + `torch.compile + CUDA Graph` 既快又稳。

---

## 4. 进阶优化路线图（继续提升画质与帧率）

如果你希望在这个 `33 FPS` 基线上继续迭代，以下方向投入产出比最高：

### A. 画质向离线 100% 甚至超越离线逼近（`lap_sharp: 585 → 700+`）

1. **扩大 HD 教师数据规模（最直接提点）**
   - 当前仅用了 40 条 AV2 路线（80 个片段）。将 `build_hd832_teacher.py` 的 `--train-drives` 扩至 **200–400 条路线**（覆盖多天气、逆光、复杂路口、高密度车流），并把 `train_hd832_2step_sr.py` 扩至 `400–600 steps`，泛化与细节锐度将显著再上一台阶。
2. **引入 DMD2 / Score Distillation 替代回归损失**
   - 当前 Stage-1 的 `L1 + MSE` 回归项仍会对高频随机纹理（树叶、柏油颗粒）取条件期望均值。若在 Stage-2 引入 **DMD2（Distribution Matching Distillation，含 fake-score 估计器 + 真实 Wan2.1/CausVid score 梯度）**，可在保持 2-Step（甚至 1-Step）速度的前提下彻底消除回归平滑，逼近甚至超越离线 3-Step 锐度。
3. **升级 `SR-832` 超分头为“时序感知 PixelShuffle Head”**
   - 当前 `ResidualSRHead` 为纯逐帧 2D 卷积；引入前 1 帧隐特征门控（`_MemBlock` 风格，耗时仅 `+0.2 ms/f`）可进一步消除高频纹理的帧间微抖，同时可配合更大容量 32ch `PixelShuffle` 输出更锐利的远景文字与车牌边缘。
4. **进一步降低滑窗接缝比（`seam_ratio: 1.75 → ~1.10`）**
   - 在 `StreamingCausVidRT.denoise_and_decode_window` 中将 `overlap_latents` 从 `1` 增至 `2`（或在 overlap 潜平面上做 2 帧软混合 / 训练时提高 `n_pin=1` 采样比例至 `80%`），可让 16 帧滑窗边界在视频回放中完全不可察觉。

### B. 推理速度继续冲向 `45–60 FPS`（或支持原生 `832×480` 2-Step 实时）

1. **10 Hz 3D 高斯自车位姿重投影（把前端从 `11.3 ms/f` 砍半至 `5.6 ms/f`，同时动作丝滑度翻倍！）**
   - `FastAV2Frontend` 当前以 5 Hz（每 2 帧运行一次神经网络）驱动 10 Hz 视频。如果改为 **2.5 Hz 神经网络重建 3D 高斯点云 + 中间帧仅对已有 3D 高斯做 SE(3) 相机位姿重光栅化（`~2.0 ms/帧`）**，既能把前端耗时直接砍掉 **`~5.7 ms/f`（总速冲上 `40+ FPS`）**，又能把控制帧率从 5 Hz 提升到真正丝滑的 **10 Hz**！
2. **静态校准 FP8 / W4A8 / Blackwell NVFP4 量化**
   - 当前 `FP8Linear` 每层前向都动态计算激活 `abs().amax()`；改用校准后的静态激活 scale（或 TensorRT-LLM / FP4 核函数）可将 2-Step DiT 从 `15.3 ms/f` 压至 **`~9–11 ms/f`**，使 **原生 `832×480` 2-Step（甚至 3-Step）直接跑到 `35–45 FPS`**。
3. **前后端双流异步流水线（Pipeline Parallelism）**
   - 在双 GPU 或多 CUDA Stream 场景下，让 `FastAV2Frontend`（`180 ms/窗`）提前并行计算窗口 `w+1` 的 3D 高斯控制图，同时 `StreamingCausVidRT`（`245 ms/窗`）去噪当前窗口 `w`，端到端吞吐将直接逼近 DiT 单模块上限（**`~55–65 FPS`**）。
