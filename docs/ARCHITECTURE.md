# RealityLens Architecture Guide

This document explains the modular design of the `realitylens` package so contributors can easily read, profile, extend, or swap any individual stage of the real-time world model pipeline.

---

## 1. High-Level Package Map

```text
realitylens/
├── config.py                     # Replay, engine, camera and path configuration
├── temporal.py                   # Frame indices, control sampling and overlapping latent windows
├── runtime/                      # Live replay orchestration
│   ├── pipeline.py               # Assemble models, open the drive and save frames and timings
│   ├── controls.py               # Prefetch camera frames and render each distinct control once per plane
│   ├── causvid.py                # Windowed denoising and per-window timing
│   ├── timing.py                 # Steady-state GPU timing per emitted frame
│   └── cf2.py                    # Chunked denoising and per-chunk timing
├── frontend/                     # Stage A: 7-Camera AV2 Perception & Aerial/Chase-View 3DGS Rendering
│   ├── av2_loader.py             #   Timestamp sync, 10 Hz clip discovery, half-DCT async AV2FramePrefetcher
│   ├── camera.py                 #   Virtual camera presets (`aerial` high drone follow & `tpv` low chase)
│   ├── ego_car.py                #   LiveSkyEnv (7-cam reflection map) + baked G-buffer DynamicEgoRenderer
│   └── drivingforward.py         #   Full 7-cam projection, GPU frustum culling, SH-1 AV2Heads, CUDA Graph FastAV2Frontend
├── engine/                       # Stage B: Real-Time Causal Video Diffusion & Fast Streaming Codecs
│   ├── weights.py                #   CausVid/CF++ backbone swapping, LoRA merging/saving
│   ├── fp8.py                    #   FP8Linear (e4m3fn torch._scaled_mm), CompiledBidirSelfAttn, ConstCrossAttn, Luma Micro-Detail
│   ├── codec.py                  #   StreamLightTAE v2, ResidualSRHead (640->832), StreamWanVAE, HybridStreamVAE, ControlPackerRT
│   ├── streaming_causvid.py      #   StreamingCausVidRT (5-latent RePaint causal sliding-window engine, default)
│   └── causal_forcing.py         #   CausalVACE & RealTimeVACE (KV-cached frame-wise CF++ alternative engine)
├── training/                     # Stage C: Reusable Loss Functions, Differentiable Codec & Datasets
│   ├── distillation.py           # Noise, conditioning and teacher validation shared by training stages 04 and 05
│   ├── losses.py                 #   DrivingResNetPerceptual, MultiScalePatchD, Sobel, SSIM, Laplacian & local-energy matching
│   ├── diff_codec.py             #   Bit-exact differentiable causal encode/decode/SR-decode & checkpointed 2-step VACE forward
│   └── datasets.py               #   HD832CodecDataset, SR832Dataset, HD832SR2StepDataset
└── evaluation/                   # Stage D: Causality Verification & Video Quality Metrics
    ├── causality.py              #   Bit-identical future-perturbation verifiers (CausVid & CF++)
    └── metrics.py                #   lap_sharpness, chunk_seam_ratio, psnr_vs_ref
```

---

## 2. End-to-End Streaming Data Flow

The [CLI](../scripts/run_realtime.py) converts flags into a `ReplayConfig` and calls [run_replay](../realitylens/runtime/pipeline.py). For camera I/O or prefetch changes, start with [CameraControls](../realitylens/runtime/controls.py). For window placement or source-frame selection, edit the shared [temporal rules](../realitylens/temporal.py). The live runners own device synchronization and timing. Model math lives in the engine modules.

Run `python -m unittest discover -s tests` in the project’s PyTorch environment to check control-frame reuse, final-window padding and timing aggregation. These tests run on the CPU.

```mermaid
sequenceDiagram
    participant CPU as AV2FramePrefetcher (7 Threads + CUDA Stream)
    participant FE as FastAV2Frontend (FP16 + CUDA Graph)
    participant ENC as StreamLightTAE Encoder (1.1 ms/f)
    participant DIT as StreamingCausVidRT FP8 2-Step (15.3 ms/f)
    participant DEC as LightTAE Dec + Compiled SR-832 (2.5 ms/f)

    Note over CPU: Pre-fill 8-tick prefetch queue (half-DCT 1/2 JPEG decode)
    loop For each 16-frame causal sliding window (5 latents, overlap=1)
        CPU->>FE: Async H2D + GPU antialias resize [7, 3, 352, 640]
        FE->>FE: Replay CUDA Graph -> 7-cam 3D Gaussians + culling + raster + PBR EgoCar
        FE->>ENC: Chase RGB + Keep Mask [4, 368, 640] (5 Hz via control=half)
        ENC->>DIT: Pack VACE context [1, 96, 5, 46, 80] (no CPU sync!)
        DIT->>DIT: Step 0 (t=1000) -> RePaint prefix pin -> Step 1 (t=522)
        DIT->>DEC: Emit 4 fresh latent planes [1, 16, 1, 46, 80] each
        DEC->>DEC: Causal decode -> 64-ch ResidualSRHead -> 832x480 + Luma micro-detail
    end
```

---

## 3. Extension Points for Future Research

| Goal | File to Edit | Hook / Interface |
| --- | --- | --- |
| Add a new multi-camera dataset (nuScenes / Waymo) | `realitylens/frontend/av2_loader.py` | Implement `list_*_frame_paths` & rig calibration loader returning `[7, 3, 352, 640]` |
| Upgrade to 10 Hz ego-pose 3DGS re-rasterization | `realitylens/frontend/drivingforward.py` | Cache `(xyz, rot, scale, opac, sh)` from `predict_fields()` and re-call `self.sf.render()` with shifted chase extrinsics |
| Swap FP8 dynamic scaling for static FP8 / NVFP4 | `realitylens/engine/fp8.py` | Replace `FP8Linear.forward()` |
| Upgrade `ResidualSRHead` (e.g., temporal PixelShuffle) | `realitylens/engine/codec.py` & `realitylens/training/diff_codec.py` | Keep `StreamLightTAE.decode()` and `decode_clip_sr_differentiable()` bit-exact |
| Add DMD2 / Score-Distillation trainer | `scripts/train/` | Reuse `realitylens.training.{losses, diff_codec, datasets}` directly |
