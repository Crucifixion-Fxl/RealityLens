# Plan: make the real-look chase view live (3 Dec)

Owner: "1 and 2 are important":
1. far fewer denoising steps (24 → 2–4);
2. causal, frame-by-frame generation (no 17-frame lookahead).

Design by Astra (xhigh, sources verified), written up by Claude, for Neon's review.

## Where we are
- Offline, ~0.8 fps:
  - DrivingForward-SF splats: 0.23 s/frame on a 2080 Ti (DrivingForward's paper reports 0.29 s on an A6000).
  - Wan2.1-VACE-1.3B + our r16 LoRA (runs/realook/fit-warm3e5/checkpoint-03000.pt): 24 UniPC steps, 17-frame windows, ~1.0 s/frame on an A6000.
  - Sprite composite: ~0.
- Target: 10 fps at 512x288, a few frames of latency acceptable, one GPU if possible.
- Realistic hardware:
  - A full H100/H200-class GPU makes 10 fps credible.
  - One A6000 is unlikely to reach it.
  - The splat front end must drop to ≤ 40 ms/tick (about 5.7x faster than today).

## Steps (fastest credible route)
1. **Today: paired few-step test plus front-end profile.** ~2 A6000 GPU-hours.
   - Same ticks (scene-0468, scene-0043, --first 22), same checkpoint, cleaned controls, saved noise. Three arms:
     - (a) the teacher at 24 steps;
     - (b) plain UniPC at 4 steps;
     - (c) the released **CausVid bidirectional checkpoint 2** backbone with OUR trained VACE branch, using its own 3-step sampler. Timesteps [1000, 757, 522], clean-latent prediction then re-noise; not `--sample_steps 3`.
   - Profile the splat predictor's stages on an A6000.
   - Buys: how much look is lost to fewer steps vs to swapping the backbone; whether the front end can feed 10 Hz.
2. **Causal transfer without training.**
   - (a) Move our full VACE branch onto Scope's supported 4-step LongLive causal pipeline. It already does VACE hint injection with a KV cache; published at 17 fps, 640x368, RTX 5090, but 12-frame chunks.
   - (b) Then onto **Causal Forcing++ frame-wise 2-step** (`causal-forcing++/framewise-2step.pt`): one latent (4 frames) per chunk, 2 steps.
   - Fold our LoRA into the VACE weights in fp32; check every key and shape, and match residuals at a fixed timestep before judging video.
   - Effort: about 1–4 engineering days, 2–8 A6000 GPU-hours.
3. **Only if the transfer loses the look or the geometry: distil our model.**
   - Method: Causal Forcing++ conditional self-rollout DMD.
   - Teacher: our bidirectional VACE + checkpoint-03000. Generator: initialized from CF++ 2-step plus the transferred VACE branch.
   - Data: the cached real-photo targets and moving-object weights, with controls re-packed causally.
   - Fallback: the full CF++ order (AR diffusion → causal consistency → DMD).
   - Pilot: 8–24 A6000 GPU-hours, priced from measured update time.
4. **Close the latency gap (in parallel with step 1).** Splat predictor:
   - fixed shapes, cached calibration, mixed precision, camera batching;
   - compute coverage once, not twice;
   - keep tensors on the GPU.
   - Then the streaming VAE decode cost (maybe a learned fast decoder, as in FastFrames).

## Causality rules (the important design choice)
- Each 4-frame forecast may use only controls available at its FIRST output timestamp. Hold the latest control across the forecast and train with the same convention. That gives 10 distinct frames/s, but new geometry only 2.5x/s. A fresh response on every 100 ms tick is a separate, harder target.
- **Known leak:** diffusers' VACE `prepare_masks` resizes 17 → 5 mask slots using frames 1, 5, 8, 11, 15, so even the first slot sees a future frame. Rebuild the student's control packing from raw RGB/alpha with the deployment cutoff.
- Keep separate streaming encoder caches (keep stream, edit stream) and a separate decoder cache. Reset everything at drive boundaries. The sprite stays a per-frame composite.

## Pass / fail tests
- **Look:** side by side with the 24-step teacher at fixed noise. Also run with a wrong drive's control: reject a student that ignores lanes, cars or turns.
- **Strict causality:** identical inputs up to tick t, then swap in another drive. All outputs up to t must match, for every phase of the 4-frame cycle and at startup.
- **Drift:** one continuous rollout over the longest dev drive; compare early, middle and late frames, including across cache eviction.
- **Live:**
  - replay cameras at 10 Hz;
  - report unique output fps, control updates per second, p50/p95 camera-to-display latency, peak VRAM;
  - queue growth must stay bounded.

## Licences
- CausVid: CC BY-NC(-SA).
- LongLive/Scope: CC BY-NC-SA.
- Self Forcing, Causal Forcing(++), Causal-rCM: Apache 2.0.
- Wan VACE: Apache 2.0.

All fine for research. The Apache routes (CF++, Self Forcing) are preferred for anything we publish.

## Open questions for Neon
1. Is step 1's arm (c), CausVid bidirectional + our VACE branch, the right fastest first probe? Or is Self Forcing / CF++ directly better?
2. Scope's LongLive route vs going straight to the CF++ frame-wise 2-step: which is faster for us?
3. Is control at 2.5 updates/s (hold the control across a 4-frame chunk) acceptable for a driving view? Or should we design for per-tick control from the start?
4. Anything that makes 10 fps impossible that we have missed?

## Neon review (3 Dec) — accepted changes
- **Skip Step 2(a), Scope/LongLive.** Go straight to Causal Forcing++ `framewise-2step.pt`, extending our own `mrv/wan_causal.py` (and `mrv/wan_dmd.py` if distilling) to the VACE transformer. Borrow LongLive's 1-frame attention sink plus sliding window for drives longer than 81 frames.
- **Add Step 2.5:** freeze the CF++ backbone and fine-tune only our VACE LoRA on the 951 real-photo clips, with causally rebuilt mask packing. This comes before any full DMD.
- **Step 1 additions:**
  - test text = zeros AND a cached umT5 embedding (the fast models are CFG-distilled on real text);
  - sweep `vace_context_scale` over {0.7, 1.0, 1.3};
  - use a second noise seed;
  - check base-block parity between T2V-1.3B and VACE-1.3B;
  - time 1-latent vs 5-latent forwards;
  - profile the splat predictor's stages.
- **Control timing:** make the packer take 4 frames per chunk. One flag switches between:
  - held control (repeat frame 0; the fastest 1-GPU demo);
  - buffered 10 Hz control (4 real ticks; ~250 ms average lag; the preferred final mode).
- **Blocker:** DrivingForward is pinned to PyTorch 1.12 / CUDA 11.3 and won't run on an H200 (sm_90). Port its rasterizer (or use gsplat), or run it on a second GPU.
- **Free speed:**
  - the VACE edit stream is all zeros for keep conditioning, so precompute it;
  - ffgs_chase.py: drop the double coverage render, drop the GPU syncs, batch the cameras, fp16/compile, keep tensors on the GPU;
  - a fast decoder: LightTAE/LightVAE (Apache) or FastFrames (research).
- **Neon's estimate:** ~12–17 fps on one A6000 and ~25–45 fps on an H200, once those are in.
- **Pivot rule after Step 1:** if CausVid-bidirectional + our VACE keeps look and layout, go to CF++ causal. If it breaks at every text/scale setting, skip training-free transfer and distil our own model.
