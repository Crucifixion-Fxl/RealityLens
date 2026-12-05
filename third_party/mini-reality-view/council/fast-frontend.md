# Fast splat front end (live track): DrivingForward-SF chase control, 552 → 88–91 ms/tick on one A6000

Code: `scripts/ffgs_fast.py` (fast path + exporter + self-tests), `scripts/fast_bench.py` (step-by-step ladder),
`slurm/realook_fast.sh`. Deployed on mlp in `scripts_fast/`. Results: `runs/realook/fast_frontend/`
(`profile_{a6000,2080ti}.json`, `table_{a6000,2080ti}.md`, `stills/`, `kernels_*.txt`, `selftest_*.json`,
`tf32_study_a6000.json`). Scene-0468, the same 40 timed ticks (+3 warm-up) for every variant. The reference is the
current `ffgs_chase.py --clean --full-alpha` path (SingleFrame), run in the same process on the same GPU.

## Default
fp32, CUDA graphs, cudnn.benchmark, sparse voxel fusion, OpenCV JPEG decode (checked identical to Pillow), tick t+1
decoded and copied to the GPU while tick t runs. The output is the same control: same splat count to within a few
points, RGB MAE ≤ 0.06/255 over all 184 ticks of the drive.

| A6000, ms/tick (median) | 512x288 | 832x480 |
|---|---|---|
| baseline (export tick, unsynced) | 552 | 581 |
| **fast default: pipelined (decode t+1 during t), frames to CPU** | **90.1** | **88.4** |
| fast default: frames already in host memory (live car) | 92.6 | 90.1 |
| fast default: frames already on the GPU | 87.9 | 85.3 |
| fast default: one cold tick from JPEG files (no prefetch) | 114.5 | 110.2 |
| fp16 option, pipelined | 83.2 | 79.6 |
| fp16 + jit heads + graphs (ladder) | 78.5 | – |

2080 Ti: 134.7 / 134.1 ms default (baseline 526 / 568); fp16 116 / 114 ms. The 2080 Ti has no TF32 and runs fp32 at a
third of the A6000's rate.

Peak memory: 1.88 GiB, down from 4.1 GiB in the original profile (2.7 GiB in this process).

## Step by step (A6000, 512x288, unsynced tick median, ms)

| step | tick | what changed |
|---|---|---|
| 0 baseline | 551.8 | `ffgs_chase` export tick |
| 1 threaded Pillow decode + exact GPU Lanczos | 275.4 | GPU Lanczos is Pillow's fixed-point arithmetic, bit for bit |
| 1b + prefetch t+1 | 258.8 | |
| 1c OpenCV decode + async H2D copy | 223.6 | OpenCV == Pillow decode on 43/43 ticks; 19 vs 47 ms with 6 threads |
| 2a drop the duplicate coverage render | 219.3 | |
| 2 one GPU path (batched heads, folded SH, one cull/gather, cached rig geometry) | 112.7 | |
| 2b sparse voxel fusion | 91.1 | only (camera, voxel) samples that can be non-zero: 173k of 1.2M |
| 3 fp16 autocast (depth net + heads) | 82.3 | |
| 4 cudnn.benchmark | 84.2 | no gain |
| 5 CUDA graphs (fp16) / (fp32) | 82.0 / 91.4 | gain on the eager-launch-bound A6000 node is small after 2b |
| 5c/5d jit.trace heads (no graphs / graphs) | 79.8 / 78.5 | works on torch 1.12; ~2–4 ms |
| 6 network input 512x288 / 448x256 | 60.5 / 51.7 | **fails** the gate: RGB MAE 22.6 / 26.6, ~36–41% of alpha pixels moved |
| channels_last | – | slower on the A6000 (v2 run), cuDNN BAD_PARAM on the 2080 Ti: dropped |
| nvjpeg (torchvision 0.13) | 140.5 | slow, not exact (MAE 0.44/255 at the input), fails on the 2080 Ti: dropped |
| TensorRT / torch2trt | – | not tried: not in the venv; the graphs + sparse path already meets ≤100 ms |

Per-stage table (synchronised stages, as in the original profile), A6000 512x288:

| stage | baseline | fast default (fp32 + graphs) |
|---|---|---|
| image read + resize | 334.6 | 1.2 decode wait + 5.7 resize (OpenCV in threads, overlapped; GPU Lanczos) |
| to_gpu | 6.9 | 0.1 (rig matrices cached) |
| depth net | 58.3 | 30.7 eager (9.1 encoder, 6.2 voxel, 2.7 project, 7.1 reduce, 5.5 decoder) |
| depth maps | 1.3 | 1.7 |
| Gaussian heads | 140.5 | 40.4 eager (26.3 U-Net, 14.1 full-res heads) |
| network as one CUDA graph | – | 71.1 (the three rows above + culls) |
| gather_flying + cull | 11.1 | 2.5 |
| rasterize | 4.9 | 7.1* |
| coverage (unpremultiply) | 4.6 | 5.7* |
| coverage_alpha_export (duplicate) | 4.5 | removed |
| unpremultiply + u8 + to_cpu | 0.8 | 5.6* |
| sum of synchronised stages | 568.0 | 99.1 (91.4 unsynced) |

\* After a graph replay the synchronised clock charges extra time to the small render ops (the unsynced tick does
not show it: 91.4 ms ≈ 71 + 6 + 2.5 + 10). The eager path renders in 5.1 + 4.9 + 0.3 ms.

## What the fast path changes (all exact up to float rounding)
1. **Image input.** Pillow's LANCZOS resize is re-implemented on the GPU with the same fixed-point weights. It runs as
   banded fp32 GEMMs with each weight split into two halves of 11 bits or fewer, so every partial sum is an integer
   below 2^24 and is exact. Bit-identical to Pillow (self-test on noise, patterns and real nuScenes JPEGs, plus the
   GPU self-test against `SingleFrame.batch`). JPEGs are decoded by OpenCV on 6 threads, which gives byte-identical
   output to Pillow (43/43 bench ticks, every self-test tick, first tick of each drive in the exporter, with a
   fallback to Pillow). They are copied to the GPU on a side stream while the previous tick runs.
2. **Coverage.** One coverage render serves both the un-premultiply and the exported alpha.
3. **Batching.** The six cameras go through the Gaussian heads as one batch. GroupNorm is per sample, so the math is
   the same. The four heads' 3x3 convs are fused into one, and so are the small 1x1 convs.
4. **SH.** The rasterizer runs at SH degree 3 and reads only 16 of the 25 coefficients. This was checked: rendering
   with 16 coefficients is bit-identical to rendering with 25. The SH head is cut to 48 outputs, and the per-camera
   Wigner-D rotation and sh_mask are folded into its weights, so the per-pixel `rotate_sh` pass is gone.
5. **Voxel fusion geometry.** The voxel projections, masks and sampling grids depend only on the fixed rig, so they
   are computed once per rig. The fusion is then sparse. VFNet zeroes every voxel not seen by exactly 1 or 2
   cameras, and the invalid camera samples are exact zeros. So only the valid (camera, voxel) samples are taken:
   173k instead of 1.2M on this rig, which cuts peak memory from 3.8 to 1.9 GiB.
6. **Gather and culls.** The CUDA graph emits view-independent fields and masks. For one view, its lens and tail
   rules are applied before the same single compaction. For pairs, `gather_common` compacts the valid source
   splats once and `cull_view` applies either the chase rules or the 1 m target-camera clearance per view.

## Correctness (gate: against the current `--clean` path, same ticks)
- **2080 Ti** (no TF32), fp32 default, full drive of 184 ticks:
  - 512x288: RGB MAE ≤ 0.0007/255, alpha max error 0.0039, no pixel off by more than 0.05.
  - 832x480: RGB MAE ≤ 0.0002/255, alpha max error 0.0094, no pixel off by more than 0.05.
  - Self-test: same splat count and same cull stats on every tick. Rot, scale and opacity match exactly, xyz to
    1.5e-5 m, SH to 2e-8.
- **A6000**, fp32 default, full drive:
  - 512x288: RGB MAE mean 0.022 / max 0.056 (u8 levels), alpha MAE 1e-4. Alpha max error 0.92, on ≤ 0.17% of pixels.
  - 832x480: RGB MAE max 0.063, alpha max error 0.99, ≤ 0.17% of pixels.
  - Cause: cuDNN TF32 (on by default for convolutions on Ampere). It moves depth by up to 0.56%, so a few splats per
    tick cross a cull threshold.
  - `tf32_study_a6000.json` (8 ticks) confirms it:
    - TF32 off for both paths: worst RGB MAE 0.000183 u8, largest RGB difference 7 u8 levels, alpha max 0.00352.
    - The reference against itself with TF32 on vs off: RGB MAE 0.098, alpha max 0.82 on 0.2% of pixels. That is 3x
      larger than fast vs reference with TF32 on (MAE 0.030, alpha max 0.73).
  - So the A6000 differences are below the reference's own TF32 noise.
- **fp16** (A6000): RGB MAE ≤ 0.31/255, which passes the 2/255 gate. But about 0.5% of pixels move by more than 0.05
  alpha, with a max of 0.985, where a splat crosses a cull threshold. It is reported, and it is not the default.
- **Smaller network input**: fails (RGB MAE 22–27/255, fewer splats → holes). Not adopted.
- **Stills**: `stills/a6000_5_default_832_832x480_t0100.png` and the fp32 512 still are visually identical to the
  reference. The diff panel (x8) is black except for isolated edge pixels. `stills/*_3_fp16_*` show the fp16 edge
  flips, and `stills/*_6_net_*` the holes.
- The **exporter** (`ffgs_fast.py --out ... --chase-wh 832x480`, job 3771747, 2080 Ti) wrote all five drives in the
  `ffgs_chase` format to `runs/realook/ffgs-fast-832x480`.

## FPS with the video model in parallel
DrivingForward (torch 1.12 / CUDA 11.3) cannot run on the H200, so the natural split is front end on an A6000 and the
video model on an H200 slice, pipelined. The front end gives 11.1 fps (90 ms, fp32) or 12.6 fps (79.6 ms, fp16 at
832). The CausVid 2-step model part was ~9.4 fps on a 1g slice (Live Step 1). So the pair runs at ~9 fps, limited by
the video model, and the front end is no longer the blocker. Moving each 832x480 control (1.6 MB RGB + alpha) between
nodes adds transfer latency but not throughput.

On one shared A6000 the two serialise: about 1000 / (88 + video ms per frame). With the 12–17 fps A6000 estimate for
the model (60–80 ms), that is ~6–7 fps. 10 fps on one GPU would need the front end at ≤ 40 ms (PLAN-realook-live.md).

## Exporter fix validation

A6000 jobs 3771820 and 3771834 used `scripts_fast5/`. The real CLI exported and reloaded 20 chase frames from
scene-0468 at 512x288. The six compared frames with the default TF32 settings had worst RGB MAE 0.02909 u8,
RGB max 205 u8, alpha max 0.70403, and kept-splat counts differed by at most five. The export median was 103.1 ms.
Two paired timing passes over 18 prefetched ticks each gave 92.3 ms/tick for the original and 89.5 for the fix.
The corrected final benchmark measured 89.7 ms/tick with prefetch and rendered the missing references with
cuDNN benchmarking disabled.

With TF32 disabled, five motion-compensated ticks from `scene-0761_060.npz` matched kept-splat and cull counts
for both views. Worst RGB MAE, RGB max, and alpha max were 0.000947 u8, 113 u8, and 0.003865 for chase, and
0.001598 u8, 216 u8, and 0.002963 for CAM_FRONT. The largest CAM_FRONT RGB change was one pixel at the
0.02 opacity cutoff. The per-tick rig rebuild plus both renders took 157 ms eager or 2.81 s with graph recapture,
excluding source decoding and upload. JIT re-traced on a rig change, and copied maps survived another replay.
Evidence is in `runs/realook/fastfix-a6000-3771820/` and `runs/realook/fastfix-retime-3771834/`.

## Risks
- **A6000 TF32 noise:** a handful of splats per tick differ from the reference (alpha max error near 1 on ≤ 0.17% of
  pixels). It is below the reference's own TF32 noise, but it is not bit-identical. Setting
  `torch.backends.cudnn.allow_tf32 = False` in both paths (and `voxel_tf32=False` in the fast path) reduces
  the differences at some cost to speed.
- **Rig changes:** pass the current intrinsics and camera-to-source-ego matrices to `set_rig` each tick. A change
  rebuilds voxel geometry, refolds SH, and refreshes the trace and graph when enabled. This includes motion
  compensation that changes the matrices every tick.
- **Lanczos self-test:** the GPU Lanczos is exact for Pillow 9.5's algorithm. A Pillow upgrade that changed its
  coefficients would show up in `--self-test-cpu`.
- **OpenCV decode:** it is checked against Pillow per drive in the exporter, not per tick.
- **CUDA graphs:** they hold the network's memory permanently (included in the 1.88 GiB peak). With other variants
  in one process, the 2080 Ti ran out of memory, so the final numbers run in a fresh process.
- **Borrowed network maps:** with graphs, `network()` returns tensors that the next replay overwrites. Use
  `network(..., copy=True)` to keep the maps. The compacted fields and rendered frames have their own storage.
- **SH-16 truncation:** it relies on the renderer using SH degree 3, which it does today (`sh_degree=3` in
  `gaussian_renderer.render`).
