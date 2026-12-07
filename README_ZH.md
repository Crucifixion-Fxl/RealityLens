# RealityLens

[English](README.md)

RealityLens 将 Argoverse 2（AV2）的七路同步车载画面合成为跟车视频，默认使用高位航拍视角。装好 v6 权重后，单张 RTX 4090 在一段未参与训练的道路视频上，以 **30.44 FPS 的稳态速度**生成 832×480 画面。

[![v6 航拍视角：车辆正驶向前方的高架桥](assets/aerial_v6.jpg)](assets/aerial_v6.mp4)

[观看完整的 19.7 秒路测视频（v6）](assets/aerial_v6.mp4) · [对比相机输入、离线渲染和实时输出（v4）](assets/compare_v4_before_after.mp4)

## 运行演示

先按[环境与权重准备指南](docs/REPRODUCTION_AND_OPTIMIZATION.md#1-环境与基础权重准备)配置支持 GPU 的 Docker、本地运行环境、基础权重和 AV2 参考路段数据。要使用航拍 v6，请将 `v4_joint_lora_best.pt` 和 `v4_joint_tae_best.safetensors` 放入 `outputs/mini-reality-view-rt/aerial_v6_joint_refine/`，启动脚本会自动加载。

```bash
GPU=0 bash run_demo.sh           # 高位航拍，默认使用 Miami 参考路段的 65 帧
VIEW=tpv GPU=0 bash run_demo.sh  # 切换到较低的追车视角
```

脚本会打印生成视频 `mini.mp4` 的路径。同目录下的 `timing_rt.json` 记录了每个窗口的推理耗时。

## 算法总览

[![七路同步图像投影到虚拟相机，得到 RGB 渲染图和空洞掩码；再以两者为条件，通过滑动窗口进行两步去噪并解码为视频。](assets/method_overview.png)](assets/method_overview.svg)

**图 1.**（a）DrivingForward 从七路相机图像预测三维高斯，再从虚拟相机视角渲染出 RGB 图像和空洞掩码，白色表示缺失区域。（b）掩码既用于遮住 RGB 输入中的空洞，也作为去噪条件。相邻的完整窗口共享金色标出的潜变量，解码器只输出新增帧。

[架构说明](docs/ARCHITECTURE.md) · [训练脚本](scripts/train/)

## 实测性能

以下均为航拍 v6 在单张 RTX 4090 上生成 832×480 视频的结果。稳态帧率从第二个推理窗口算起。整段帧率包含首个窗口，计时截止于推理结束、导出 MP4 之前。

| 评测片段 | 稳态帧率（FPS） | 整段帧率（FPS） | 峰值显存 |
| --- | ---: | ---: | ---: |
| Miami 留出路段 · 65 帧 · 通过因果性校验 | 29.53 | 18.79 | 8.22 GiB |
| AV2 测试路段 · 197 帧 · 上方演示 | 30.44 | 21.04 | 8.25 GiB |

[完整评测与历史版本](docs/BENCHMARKS.md) · [许可证](LICENSE) · [第三方声明](NOTICE)
