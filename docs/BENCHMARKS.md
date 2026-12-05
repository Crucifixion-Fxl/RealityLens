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
