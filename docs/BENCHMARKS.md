# RealityLens Performance & Quality Changelog

Chronological benchmark log tracking every optimization milestone on **1× NVIDIA RTX 4090 (24 GB)** against the strictly held-out AV2 Miami evaluation log (`d5fa4d54-74ba-369c-a758-636441ad7f07`).

---

## Milestone 0 · Offline Baseline (`1.48 FPS`)

- **Pipeline**: Multi-process disk-coupled DrivingForward (`frontend.py`) + Official Wan2.1 VAE (`backend.py`) + 3-step CausVid (`1000, 757, 522`)
- **Output Resolution**: `832×480`
- **Measured Performance**:
  - End-to-End Speed: **`1.48 FPS`** (`675.0 ms/frame` — Frontend `~310 ms/f`, Encode `~26 ms/f`, 3-Step DiT `~309 ms/f`, Official VAE Decode `~30 ms/f`)
  - Sharpness (`@832_lap`): **`711.1`** (Photorealism Reference = 100%)
  - Chunk Seam Ratio: **`1.064`**
  - Peak VRAM: **`~18.5 GiB`**
  - Causality: Non-causal (offline full-clip join)

---

## Milestone 1 · Compiled 7-Cam `FastAV2Frontend` + PBR EgoCar (`24×` Frontend Speedup)

- **Key Changes** (`realitylens/frontend/`):
  - Multi-threaded async OpenCV JPEG prefetcher (`AV2FramePrefetcher`) overlapping tick `t+1` H2D upload
  - 5-camera lossless projection culling (rear cams 5–6 contribute to 360° voxel fusion, skipped in forward chase frustum -> `-29%` grid-sample FLOPs)
  - Fused `AV2Heads` with folded Wigner-D SH-16 + FP16 autocast + `torch.compile` + CUDA Graph capture
  - Tighter side-camera flying-pixel threshold (`0.75×` on cams 3–4) + baked screen-space G-buffer `DynamicEgoRenderer` with live 7-camera `LiveSkyEnv` reflections (`<0.8 ms/render`)
- **Measured Impact**:
  - Frontend Latency: `310 ms/f` → **`25.4 ms/f` @ 10 Hz** / **`12.8 ms/f` @ 5 Hz (`control=half`)** (**`12×–24×` speedup**)
  - Zero flying-pixel streaks on side cars; photorealistic sky/cloud reflections on ego glass & clear-coat paint

---

## Milestone 2 · FP8 `StreamingCausVidRT`, CausalVACE CF++, and `StreamLightTAE v2` (`10.09 FPS` @ 832×480 3-Step)

- **Key Changes** (`realitylens/engine/`, `realitylens/evaluation/`, `scripts/run_realtime.py`):
  - Single-process GPU-resident streaming runtime (zero disk round-trips between frontend and diffusion backend)
  - Per-channel weight + dynamic per-token activation FP8 (`e4m3fn` `torch._scaled_mm`) + Fused QKV + `ConstCrossAttnProcessor` + `CompiledBidirSelfAttnProcessor` + full-model `torch.compile`
  - 5-latent sliding causal windows (`overlap=1`, `16 frames/hop`) with RePaint prefix anchoring and bit-identical future-perturbation causality verifier (`verify_causality_causvid`)
  - Stateful causal `StreamLightTAE v2` & `HybridStreamVAE` (`23×` faster decode vs Official Wan2.1 VAE)
- **Measured Impact**:
  - `832×480` 3-Step Hybrid Streaming: `1.48 FPS` → **`10.09 FPS`** (`99.1 ms/f`, **`6.8×` speedup**, `12.80 GiB` VRAM, `CAUSALITY PASSED: True`)
  - Long-Horizon Finding: Frame-wise CF++ (`framewise-2step.pt`) drifts dark after ~2 s; `StreamingCausVidRT` (`generator.pt`) achieves **zero autoregressive drift** across 121+ frames
