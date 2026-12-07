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

---

## Milestone 3 · `v3` Bottleneck Diagnosis & Native `832×480` HD Teacher Dataset (`86` Clips)

- **Key Changes** (`realitylens/training/`, `scripts/train/01_build_hd832_teacher.py`):
  - Shared driving-domain ResNet-18 perceptual extractor (`DrivingResNetPerceptual`), dual-scale Spectral-Norm `MultiScalePatchD`, explicit 3×3 `laplacian_highfreq_loss`, and bit-exact differentiable causal codec (`diff_codec.py`)
  - 6-arm native `832×480` diagnostic uncovered why previous `v3` (`640×368`, `32.22 FPS`, `@832_lap=111.1` / `native 282.4`) lagged Offline (`711.1`) by ~2×: legacy `512×288` training targets + `2.0×` LightTAE decoder softening (`291.7` vs `579.7` on identical latents)
  - Built 86 strictly 7-camera-synced 10 Hz native `832×480` clips (40 train + 3 val drives, strictly excluding Miami eval log) pairing Offline 3-Step Official-VAE teacher frames (`teacher_sharp=460–944`) with true `1550×2048 → 832×480` AV2 front-camera frames

---

## Milestone 4 · True-HD `832×480` Encoder Alignment (`0.9933`) & `ResidualSRHead` PatchGAN Decoder (`+3.26×` SR Sharpness)

- **Key Changes** (`scripts/train/02_train_hd832_codec.py`, `scripts/train/03_train_sr832_decoder.py`):
  - Stage 2a (`02_train_hd832_codec.py`): Aligned `StreamLightTAE.encoder` directly to Official Wan2.1 VAE at native `832×480`, then trained decoder with DrivingResNet Perceptual + Sobel + Laplacian + PatchGAN
  - Stage 2b (`03_train_sr832_decoder.py`): Added 24-channel 64→3 `ResidualSRHead` (`+0.6 ms/frame`) decoding `640×368` latents straight into crisp native `832×480` RGB
- **Measured Impact (Held-Out Val Set)**:
  - Encoder alignment (`val_cos_keep`): `0.9904` → **`0.9933`** (`val_mae_keep`: `0.0702` → **`0.0583`**)
  - Native `832×480` Decoder PSNR: `28.20 dB` → **`28.97 dB`**, `val_lap_pred`: `373.5` → **`465.7`**
  - `640×368 → 832×480` SR Sharpness: Bilinear `112.5` → **SR-832 PatchGAN `366.9` (`3.26×` sharper!)**, `val_percep`: `0.1994` → **`0.1803`**

---

## Milestone 5 · 45-Block Rank-64 2-Step SR-832 Distillation & Stage-2 Joint Adversarial Refinement

- **Key Changes** (`scripts/train/04_distill_2step_sr832.py`, `scripts/train/05_joint_refine_v4.py`):
  - Head-to-head ablation proved `640×368` 2-step + `SR-832` (`32.9–33.0 FPS`) strictly outperforms native `832×480` 1-step (`32.3 FPS`) on moving cars, murals, and occlusion inpainting at identical runtime cost
  - Stage 3 (`04_distill_2step_sr832.py`): End-to-end 2-step (`1000 → 522`) Rank-64 LoRA across all 45 blocks (30 Base + 15 VACE, `95.85M` params, merges into FP8 with **`0.00 ms`** extra latency) with 50% RePaint prefix pinning
  - Stage 4 (`05_joint_refine_v4.py`): Jointly fine-tuned 45-block DiT LoRA + `ResidualSRHead` + final decoder layers on live 2-step student latents to close the 3-step→2-step latent distribution gap
- **Measured Impact**:
  - `val_lat_cos`: `0.8923` → **`0.9247`** (`val_lat_l1`: `0.2383` → **`0.1943`**)
  - `val_percep_vs_teacher`: `0.3263` → **`0.2843`**; `psnr_vs_offline` on Miami: **`18.55 dB`** (raw)
  - Completely eliminated `v3` ego-car side-mirror and rear-bumper artifacts

---

## Milestone 6 · Final `v4` Pipeline Optimization & Modular Verification (`32.94–33.03 FPS` @ Native `832×480`)

- **Key Changes** (`run_demo.sh`, `realitylens/`, `scripts/eval/build_showcase.py`):
  - Upgraded `AV2FramePrefetcher` to `cv2.IMREAD_REDUCED_COLOR_2` (half-DCT hardware JPEG decode) + 10-slot pinned ring buffer (`-35 ms/window`, **`+2.5–3.0 FPS`** free speedup)
  - Replaced 12 mid-window `torch.cuda.synchronize()` barriers with non-blocking CUDA Event timing
  - Compiled `ResidualSRHead` with `torch.compile` and integrated `<0.12 ms/f` zero-color-shift luminance micro-detail finish (`photographic_finish_gpu`)
  - Refactored entire runtime into modular `realitylens/` package with backward-compatible shims in `pipelines/mini-reality-view/`
- **Final Verified Metrics on Miami Held-Out Route (RTX 4090 / GPU 3)**:
  - **65-Frame Default (`VERIFY_CAUSALITY=1`)**:
    - Output: Native **`832×480`**
    - Steady Speed: **`32.94 FPS`** (`30.4 ms/f`, peak window `33.04 FPS` — **`22.3×` faster than Offline**, **`+0.72 FPS` faster than `v3`**)
    - Breakdown: Frontend `11.3 ms/f` + Encode `1.1 ms/f` + FP8 2-Step DiT `15.3 ms/f` + SR-832 Decode `2.5 ms/f`
    - Peak VRAM: **`8.29 GiB`** | Causality: **`CAUSALITY PASSED: True`**
    - Sharpness (`@832_lap`): **`584.9`** (**`2.07×`** vs `v3` native `282.4`, **`5.26×`** vs `v3` `@832_lap=111.1`, **82%** of Offline `711.1`)
    - Refactor Equivalence vs Pre-Refactor `v4`: **PSNR `32.50 dB`** (median pixel diff `1.0/255`, zero regression)
  - **121-Frame Long-Horizon Stability (`12.1 s`)**:
    - Steady Speed: **`33.03 FPS`** (`30.3 ms/f`, peak `33.29 FPS`)
    - Sharpness (`t=0..4s / 4..8s / 8..12s`): **`587.0 / 557.2 / 544.2`** | Mean Luma: **`109.8 / 97.6 / 104.6`** (**Zero Drift**)

---

## Milestone 7 · Full 7-Camera Aerial View (`--view aerial`) & Zero-Loss 7-Cam Acceleration (`30.4–31.2 FPS`)

- **Key Changes** (`realitylens/frontend/{camera.py,drivingforward.py,ego_car.py}`, `realitylens/config.py`, `scripts/run_realtime.py`, `run_demo.sh`):
  - Expanded depth decode, `AV2Heads`, Wigner-D SH rotation, flying-pixel culling, 3DGS rasterization, and `LiveSkyEnv` ground color to **all 7 AV2 cameras** (`ring_front_*`, `ring_side_*`, `ring_rear_*`)
  - Added modular virtual camera presets (`camera.py`): default **`aerial`** high drone follow (`back=11.5m, up=6.0m, pitch=14°, hfov=78°`) + backward-compatible **`tpv`** (`VIEW=tpv`) + CLI/env overrides (`CAM_BACK / CAM_UP / CAM_PITCH / CAM_HFOV`)
  - Added **aerial sightline guard** (`x < 0 & z > 2.4m` sky-blocker culling + `4.5m` lens clearance) to eliminate mis-projected rear-camera sky curtains while preserving rear-camera road and vehicle geometry
  - Implemented 3 zero-loss 7-camera speed optimizations:
    1. **GPU Frustum Pre-Culling** inside `_network_forward` CUDA Graph (`1.11M → ~737K` Gaussians before `nonzero`/gather/raster)
    2. **Cached Zero-Alloc `GaussianRasterizer`** with preallocated zero/white buffers (removes per-frame `requires_grad=True` and background tensor allocations)
    3. **`SH_DEGREE = 1` (4 coeffs vs 16)** after verifying `gs.sh_mask` weights degrees 2–3 to `0.0016–0.0062` (`43.88 dB` PSNR vs deg-3, `4×` less SH memory bandwidth, `-280 MB` VRAM)
- **Measured Impact (RTX 4090 / GPU 3)**:
  - Full 7-Cam `tpv` (`VERIFY_CAUSALITY=1`): `29.80 FPS` (`8.39 GiB`) → **`31.23 FPS`** (peak `31.44 FPS`, **`8.22 GiB`**, `CAUSALITY PASSED: True`)
  - Full 7-Cam `aerial` (`VERIFY_CAUSALITY=0`): `28.58 FPS` (`8.39 GiB`) → **`29.97 FPS`** (65f) / **`30.44 FPS`** (197f unseen long rollout, peak **`30.65 FPS`**, **`8.22–8.24 GiB`**)

---

## Milestone 8 · Aerial `v5` Clean Culling + `scale=1.0` + 170-Clip End-to-End Distillation

- **Diagnosis & Breakthrough**:
  - Visual ablation (`Wan2.1-VACE 24-step` vs `CausVid 3-step/4-step` across `scale=0.85..1.3`) revealed that inheriting TPV's `scale=1.3` + `alpha=0.10` forced diffusion to copy obliquely stretched side-camera 3DGS splats (causing wall/mural hallucinations and smeared passing side sedans)
  - Switching aerial mode to **Clean Aerial Culling** (`alpha_threshold=0.25`, `flying_spread=0.14` front / `0.08` side & rear) + **`scale=1.0`** eliminated side-car melting, mural hallucinations, and upper-left sky artifacts while lifting teacher sharpness to `lap = 793–859`
- **Full 5-Stage Retrain on 170 Diverse Aerial Clips (`80` train + `5` val AV2 drives)**:
  - Stage 1 (`01_build_hd832_teacher.py --view aerial --scale 1.0`): `170` native `832×480` clips (`teacher_sharp = 664–1270`, 20.4 min)
  - Stage 2a (`02_train_hd832_codec.py`): `val_psnr_db` **`29.05 dB`** (`+1.63 dB` vs v4 aerial), `val_percep` **`0.1484`**, `val_cos_keep` **`0.9919`**
  - Stage 2b (`03_train_sr832_decoder.py`): `val_psnr_db` **`27.70 dB`** (`+1.54 dB` vs v4 aerial), `val_percep` **`0.1779`**, `val_lap_pred` `143.3 → 333.0` (`2.32×`)
  - Stage 3 (`04_distill_2step_sr832.py`, 280 steps, `scale=1.0`): `val_lat_cos` `0.8092 → 0.8618`, `val_percep` `0.3947 → 0.3457`
  - Stage 4 (`05_joint_refine_v4.py`, 120 steps, `scale=1.0`): `val_lat_cos` **`0.8651`**, `val_percep` **`0.3426`**, `val_lap_pred` `185.2 → 222.3`
- **Final Verified Aerial `v5` Metrics (RTX 4090 / GPU 3)**:
  - **65-Frame Held-Out Miami (`VERIFY_CAUSALITY=1` / `0`)**:
    - Steady Speed: **`29.46 FPS`** (with causality copy) / **`29.97 FPS`** (production, peak **`30.50 FPS`**) | VRAM: **`8.22 GiB`** | **`CAUSALITY PASSED: True`**
    - Chunk Seam Ratio: `1.67` (zero-shot) → `1.62` (aerial v4) → **`1.58`** (aerial v5)
  - **197-Frame Strictly Unseen `av2-sensor/test` Rollout (`0f0cdd79-bc6c-35cd-9d99-7ae2fc7e165c`, `19.7 s`, 13 windows)**:
    - Steady Speed: **`30.44 FPS`** (`32.9 ms/f`, peak **`30.65 FPS`**, ALL 11 full windows `> 30.0 FPS`) | VRAM: **`8.24 GiB`** (flat)
    - 4-Quarter Stability (`0–5s / 5–10s / 10–15s / 15–20s`): Sharpness **`[667.7, 483.0, 519.4, 495.0]`** | Luma **`[141.1, 102.8, 111.4, 103.0]`** (**Zero Drift** across sunlit avenue → overpass shadow → downtown skyscrapers)

---

## Milestone 9 · Aerial `v6` Full Local Dataset Scaling (`874` Clips / `203` Drives, `+1.1 dB` Fidelity)

- **Key Changes** (`realitylens/frontend/av2_loader.py`, `scripts/train/{01,04,05}_*.py`, `run_demo.sh`):
  - Upgraded `find_synced_10hz_clips()` to slide across every continuous 7-camera-synced run (`hop=14` frames @ 10 Hz) instead of taking only the first clip per run, and enabled multi-root ingestion (`av2-sensor/train` + `av2-sensor/val`, strictly keeping `d5fa4d54` and all `av2-sensor/test` unseen)
  - Expanded aerial training pool **`5.3×`** from `160` clips (`80` drives) → **`854` train clips (`197` drives, `14,518` frames) + `20` val clips (`6` disjoint val drives)**
- **Full 5-Stage Training Progression (`aerial_v6_*`, RTX 4090 / GPU 3)**:
  - Stage 1 (`01_build_hd832_teacher.py`): `874` native `832×480` clean `scale=1.0` clips (`76.0 min`, pre-seeded with 160 v5 clips)
  - Stage 2a (`02_train_hd832_codec.py`, 3+5 ep): `val_cos_keep` **`0.9934`** (all-time high, `mae=0.0550`), `val_psnr_db` **`30.06 dB`** (**`+1.03 dB`**, first time >30 dB!), `val_percep` **`0.1524`**
  - Stage 2b (`03_train_sr832_decoder.py`, 8 ep): `val_psnr_db` **`28.78 dB`** (**`+1.09 dB`** vs v5, beating bilinear `28.77 dB` at **`2.94×`** sharpness `94.6 → 278.4`), `val_percep` `0.2051 → 0.1839`
  - Stage 3 (`04_distill_2step_sr832.py`, 600 steps, `scale=1.0`): `val_lat_cos` `0.8106 →` **`0.8719`**, `val_psnr_vs_teacher` `16.68 →` **`18.06 dB`** (**`+1.10 dB`** vs v5!)
  - Stage 4 (`05_joint_refine_v4.py`, 240 steps, `scale=1.0`): `val_lat_cos` **`0.8748`** (all-time high), `val_lat_l1` **`0.2369`**, `val_percep` **`0.3500`**
- **Final Verified Aerial `v6` Metrics (RTX 4090 / GPU 3)**:
  - **65-Frame Held-Out Miami (`VERIFY_CAUSALITY=1`)**: **`29.53 FPS`** (peak `30.03 FPS`) | VRAM: **`8.22 GiB`** | **`CAUSALITY PASSED: True`**
  - **197-Frame Strictly Unseen `av2-sensor/test` Rollout (`19.7 s`, 13 windows)**: **`30.44 FPS`** (`32.9 ms/f`, peak **`30.67 FPS`**) | VRAM: **`8.25 GiB`** (flat) | 4-Quarter Sharpness **`[606.1, 462.4, 473.7, 439.0]`** | Luma **`[141.6, 102.3, 113.5, 102.8]`** (**Zero Drift**, cleaner vehicle silhouettes & eliminates unseen side-edge hallucinations)
