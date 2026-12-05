# Mini Reality View

**Follow it live: https://taruntomar122.github.io/mini-reality-view/**

A home-made, open version of Tesla's FSD "Reality View". Six ordinary car cameras go in, sampled 10 times a second.
A smooth chase view comes out, showing our car and its surroundings from a camera floating behind and above it.
It is **100% camera-only**: no LiDAR, no HD map, no CAN bus, and no ground-truth position of our own car.

## Now: the real-look chase view (locked in, 2 Dec)

The owner's pick is the **real-look** chase view: the real street seen from a camera floating behind our car, not a
game rendering. This is the main line of work from 2 Dec on.

```
6 real cameras ─► DrivingForward (feed-forward Gaussian splatting, one pass, ~0.24 s/frame)
                     └─► cleaned render from the virtual chase camera (7.5 m behind, 2.4 m up) + hole mask
                           └─► Wan 2.1 VACE 1.3B + LoRA trained on real photos: repairs smears, fills holes (~1 s/frame)
                                 └─► our car pasted on as a clean 3D model with a soft shadow
```

### What we are working on now (3 Dec)

| Focus | Why | Status |
|---|---|---|
| **1. Steady video** | Frames jumped at clip switches. | Fixed: clips rendered jointly (no 8-frame jumps) in the CausVid renderer ([video](docs/videos/live3_more_0396.mp4)). |
| **2. Sharper frames** | Cars were smudged at 512 and the base model copied them. | **Best: CausVid backbone + our trained part, 3 steps, 832x480, our car placed in the input** — photographic cars, no invented cars, checked on 4 drives. A car-lesson fine-tune on the original model did not fix car colours, so it is not used. Next: train on the new 8,800-clip set (parked + moving cars, lidar-trusted pixels). |
| **3. Live (10 fps)** | Needs the 3D-picture step and the video model both fast, without future frames. | 3D-picture step 552 -> 90 ms ([write-up](council/fast-frontend.md)). Frame-by-frame model built and provably causal, but untrained it drifts and runs 3 fps at 832; training it now (Step 2.5). 10 fps likely needs 512 for the live view. |

![Seams fixed: separate clips vs joined](docs/figs/realook_blend_stills.png)

*Left: separate 17-frame clips (jumps every 0.8 s). Right: clips rendered together; no seams, but softer in places
(being fixed). [Video, brick street](docs/videos/realook_blend_0396.mp4).*

### Results so far

![1 Dec vs tonight, Boston junction scene-0234](docs/figs/realook_morning_0234.png)

![1 Dec vs tonight, Singapore scene-0043](docs/figs/realook_morning_0043.png)

*Left: 1 Dec, the first real-camera run. Right: 3 Dec. Cleaned splat input, the video model trained on real photos
(3,000 steps, rendered on an RTX A6000), and our car pasted on as a 3D model. All five drives:
[overview](docs/figs/realook_morning_all.jpg). Side-by-side videos:
[0234](docs/videos/realook_morning_0234.mp4) · [0043](docs/videos/realook_morning_0043.mp4) ·
[0396](docs/videos/realook_morning_0396.mp4) · [0285](docs/videos/realook_morning_0285.mp4) ·
[0468 rain](docs/videos/realook_morning_0468.mp4)*

![Before and after cleaning the splat input, five real drives](docs/figs/realook_step0_compare.jpg)

*Left: 1 Dec, the first real-camera run. Middle: the same model fed the cleaned splat render. The cleanup:
- black background, so no white lace around trees;
- edge "flying" pixels removed, so fewer streaks;
- the car right behind us removed, so no rain glacier.

Right: a stricter keep rule, which was rejected. Videos: [rain, scene-0468](docs/videos/realook_step0_0468.mp4) ·
[brick street, scene-0396](docs/videos/realook_step0_0396.mp4), before | after.*

**The plan**, reviewed by Neon (plan) and Astra (code):
1. **Done: clean the splat input** (`scripts/ffgs_chase.py --clean`).
2. **Done: teach the video model on real photos.**
   - No real camera ever sat behind the car. But the car's front camera sat a few metres back a moment ago, looking
     forward: almost exactly the chase view.
   - So we rebuild the 3D scene now and render it from where the front camera was. The answer is the real photo that
     camera took.
   - Moving cars are left out of the loss.
   - Code: `scripts/realook_pairs.py`, `scripts/realook_encode.py`, `scripts/train_vace_sim.py --photo-cache`, `slurm/realook.sh`.
3. **Done: paste our car back** as a clean 3D cut-out with a soft contact shadow (`scripts/realook_composite.py`).
4. **Found and fixed: the render look depended on the GPU.** Each GPU type turns the same seed into a different
   starting noise, and that noise sets how sharp the result looks. Every render now loads one saved noise
   (`--noise-file`), so all GPUs give the same look.
5. **Now:** steady video, sharper frames, and live speed (see the table above).

The honest limit: there is no real chase-view answer key, so quality is judged by eye. We also use a stand-in check
on real photos: render a view a real camera actually took, and compare.

Earlier work (V1 and V2, game-style output scored against a driving-game replay) is below.

## Earlier: game-style output

The big change since the early versions: we no longer ask a diffusion model to imagine the cars. We find and track
every car in 3D from the cameras alone, draw clean 3D models in those spots, and lay them over a separately drawn road.

![Rainy unseen drive scene-0905 from the sealed final exam: real cameras, the game answer key, Model A and our camera-only V1 chase view](docs/figs/virgin5_0905.jpg)

*Final exam, rainy drive scene-0905, a drive no model had ever seen. Car placement score 0.598 for V1 against 0.189
for our old best model, Model A. [Full MP4: rainy unseen drive scene-0905](docs/videos/virgin5_0905.mp4)*

![Boston dev-val drive scene-0098 rendered by V1 with the smoothed tracker](docs/figs/path3_empty_s2_smooth_0098.png)

*V1 with the smoothed tracker on development drive scene-0098. [Full MP4: Boston dev-val scene-0098](docs/videos/path3_empty_s2_smooth_0098.mp4)*

## Where we are

| | Stage | Status |
|---|---|---|
| 1–3 | Build answer keys (LiDAR, then 3D reconstructions, then a driving-game replay); start from Stable Diffusion; practise in a simulator | done |
| 4 | **Model A**: real photos in, game-style chase view out, one frame at a time (Stable Diffusion 1.5 + camera adapter) | done; our best model until 2 Dec |
| 5–6 | Add memory or time layers onto Model A for smooth video | closed: smoother, but drift and car mistakes grew |
| 7 | Pretrained video models: Wan 2.1 (1.3B), then Wan 2.1 VACE fed by feed-forward Gaussian splat (FF-GS) renders | closed: never beat Model A on car placement (best FF-GS → VACE 0.236 vs A 0.442) |
| 8 | **V1: camera-only 3D meshes + empty-road VACE 4k + causal tracker** | **done: certified win.** About +22 car-F1 points over Model A on both dev-val and the sealed final exam, winning on 5 of 5 final-exam drives |
| 9 | **V2: true 3D road from MapTRv2, cast shadows, aligned barriers, camera-only odometry and a detector with memory** | paused (truck-mask bug found and fixed in a test, 2 Dec) |
| 10 | **Real-look chase view: cleaned DrivingForward splats → VACE trained on real photos → our car pasted on** | **main line: overnight result done (3 Dec); now steady video, sharpness and live speed** |

**Now (2 Dec):** V1 passed its sealed final exam. V2 replaces the video model's painted road with a real 3D
MetaDrive road (asphalt, lane markings, zebra crossings) built from a camera-only map model, adds directional shadows
and walking pedestrians, and gives the 3D detector a memory of earlier frames. The goal is a crisp result with no
diffusion in the loop.

## Verified results

Every number comes from the same signed scorer (`764dd3ec95db`, seed 0, top 32 rows cropped), comparing each output
with a game replay of the same real drive. **Car F1** measures car placement. **Edge recall** counts cars found near
the frame edges. **Road IoU** is road overlap. **Ghosts** are made-up cars per frame. **Flips** measure car flicker
between frames. Lower is better for ghosts and flips.

### Sealed Virgin-5 final exam

Five untouched official nuScenes `val` drives from our reserved final set: `0558, 0633, 0905 [rain], 0911 [rain], 0923`.
The drives were chosen by a fixed rule before anything ran, and the systems were frozen with no retraining or tweaks.
934 accepted frames, 200 placement ticks, independent audit PASS.

| System | Car F1 ↑ | Edge recall ↑ | Road IoU ↑ | Ghosts ↓ | Flips ↓ | Drive wins vs A |
|---|---:|---:|---:|---:|---:|---:|
| Model A (old best) | 0.305 | 0.360 | **0.879** | 1.99 | 0.236 | — |
| Smoothed 2× raw mesh (strictly causal) | 0.498 | 0.557 | 0.859 | **0.97** | **0.161** | 5 / 5 |
| **Smoothed empty-road VACE 4k** (unanchored crossfade) | **0.523** | **0.580** | 0.866 | 1.10 | 0.181 | 5 / 5 |

The biggest gap is on rainy `scene-0905`: **0.598 vs 0.189**.

The tracker also steadies the traffic over these five drives:

| Tracker stability | Before | After |
|---|---:|---:|
| Mid-drive car-model swaps | 46 | 3 |
| One-frame 180° heading flips | 24 | 0 |
| Position jitter | 0.601 m | 0.411 m |
| Heading jitter | 4.59° | 1.90° |

### Five-drive dev-val

Drives `0560, 0098, 0274, 0925, 0346` (official val, never trained on), 199 placement ticks.

| System | Car F1 ↑ | Edge recall ↑ | Road IoU ↑ | Ghosts ↓ | Flips ↓ |
|---|---:|---:|---:|---:|---:|
| Model A | 0.460 | 0.389 | 0.794 | 1.294 | 0.211 |
| **Smoothed VACE 4k** | **0.678** | **0.543** | **0.800** | **0.531** | **0.062** |

V1 beats Model A on all five metrics. Car-model swaps fall from 52 to 3, and one-frame heading flips from 16 to 0.

## How it works

The problem: car cameras sit low and look outwards, and nobody films the car from behind and above, so there is no
"correct" chase picture to learn from. We replay each real drive in a driving game (MetaDrive) and film it from a
chase camera to make the answer key. The inputs are always the real camera photos.

**V1 (certified):**

```
6 real cameras (latest exposure at or before each tick, fixed rig calibration)
   │
   ├─► BEVFormer 3D boxes ─► causal tracker (locks each car's model, smooths position and heading)
   │                            └─► 2× sharp 3D game meshes (Panda3D), grounded on the road ─┐
   │                                                                                         │
   └─► SegFormer road paint ─► empty-road VACE 4k (Wan 2.1 VACE 1.3B + LoRA)                │
                                17-frame windows, unanchored crossfade ─► road background ──┴─► composite meshes on top ─► chase view
```

The video model only draws the empty road. Cars, trucks and barriers are pasted on top as clean 3D meshes, exactly
where the camera-only tracker puts them.

**V2 (building now):**

- **Phase 1, done:** barriers aligned and scaled to their detected footprint, directional `2048²` cast shadows,
  and pedestrians who walk at their detected speed. On dev-val, flicker fell
  (flips 0.062 → 0.047) but car F1 dipped from 0.678 to 0.665, just missing its 0.678 gate.
- **Phase 2, building:** MapTRv2 reads road edges, lane dividers and crossings from the six cameras alone (about
  92 ms a frame on an RTX A6000), and MetaDrive draws them as a real 3D road. No diffusion.
- **Phase 3, building:** camera-only visual odometry, plus a BEVFormer that remembers earlier frames, for steadier
  detections.

## What we learned

- **Geometry alignment matters more than model size.** Two fixes gave a large jump in zero-shot car F1, from 0.503 to
  0.679: putting the chase camera and ego car on the same level chassis at +0.537 m, and using MetaDrive's unscaled
  vehicle length classes instead of stretching each mesh to the raw detector box.
- **Paste the cars, don't let diffusion draw them.** Crisp 3D meshes over the background beat every diffusion model we
  tried at placing cars.
- **Empty-road VACE removes duplicates.** If the video model sees cars, it paints extra bumpers next to the meshes.
  Giving it an empty road fixes that.
- **Crossfade, don't chain.** Feeding each 17-frame clip from the previous one made colours drift into neon by the end
  of a drive. Overlapping clips that fade into each other keep the sky clean.
- **The answer key is everything.** Every flaw in it shows up in the output; clean game keys fixed the smears of the
  early reconstruction keys.
- **Memory can buy smoothness by holding on to the past.** Smoother video models often kept old cars too long, so we
  count ghosts and drift as well as flicker.
- **A driving game gives a head start, not a better model.**

Details, numbers and pictures for all of this: [the full write-up](docs/results.md) and [lab notes](PROGRESS.md).

## What did not work

- Training on rough 3D-reconstruction answer keys (blur scored well, looked worse).
- A one-frame memory or small time layers on Model A (smoother, but drift and car mistakes grew).
- Wan 2.1 asked to draw the whole chase view from camera tokens (best teacher check still well below Model A).
- Feed-forward Gaussian splats (FF-GS) → VACE: the first version copied the real pixels through, and the mixed
  real + sim fit peaked at car F1 0.236.
- Simple box-shaped "Minecraft cuboid" cars as the video model's guide, asking it to draw the cars (car F1 0.186 at
  2k updates, 0.272 at 4k, against A's 0.460).
- Post-hoc cleanup: restoring camera road around the meshes and clearing an 8-pixel ring dropped car F1 to 0.471 and
  left visible seams.

## Honest limits

- **Lookahead:** the raw-mesh system is strictly causal, but VACE works in overlapping 17-frame windows, so inside a
  window it sees up to 1.7 s ahead. It is not yet a live, frame-by-frame system.
- **One skipped frame:** on `scene-0558`, tick 0 was skipped for all three systems alike because not all six cameras
  had fired yet. Model A scores 0.343 with that frame and 0.344 without it.
- **Road overlap:** on Virgin-5, V1's road IoU (0.866) still trails Model A (0.879). V2's MapTRv2 3D road is aimed
  squarely at this.
- **Speed later:** we are fixing V2's picture quality first; speed and frame rate come after.
- **Game answer key:** scores measure agreement with a MetaDrive replay of the real drive, not with the real world.
- **2 Hz labels:** nuScenes hand labels come only twice a second, so positions between labels in the 10 Hz answer key
  are filled in and can be slightly off.

## Follow along

- **[Live page](https://taruntomar122.github.io/mini-reality-view/):** status, latest checks and videos.
- **[docs/results.md](docs/results.md):** the full write-up, section by section.
- **[PROGRESS.md](PROGRESS.md):** lab notes with every run, number and decision.
- **[council/](council/):** the research plans and independent reviews behind each experiment.
- **[docs/explainer.html](docs/explainer.html):** what goes in and comes out at each stage (open in a browser).

## Code

`mrv/` models and geometry · `scripts/` data, training, rendering, judging, simulator (`sim_render.py`), site
(`build_site.py`) · `slurm/` cluster jobs · `scripts/try_my_photos.py` six photos in, one Model A picture out.

nuScenes is free for non-commercial use; this is a non-commercial learning project.
