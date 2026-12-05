"""Live track, ego-in-control test: does putting OUR car into the control stop CausVid inventing a car in the ego slot?

Background (PROGRESS 03 Dec 18:22): CausVid 3-step (zero text, VACE scale 1.3) with our VACE branch + LoRA draws a sedan
facing us, low and centre in our lane, for some starting noises. That spot is the splat HOLE directly ahead of the chase
camera where our own car sits (the tail-corridor cull and the ego cull leave it empty; we paste our red car there only
afterwards), so the model fills the empty slot with a car.

Arms (all CausVid bidirectional checkpoint 2 swapped in for every non-VACE parameter, OUR VACE branch + LoRA
runs/realook/fit-warm3e5/checkpoint-03000.pt, CausVid's 3-step sampler [1000, 757, 522], zero text, VACE scale 1.3;
exactly live_step1.causvid_latent), rendered at CausVid's native 832x480 from the native 832 camera-only controls
runs/realook/native832/ffgs-832x480 (drives scene-0234 and scene-0043), with JOINED windows (below):
  c_cv3_zeros_s13            control as before (the ego slot is a hole)                noise 0
  c_cv3_zeros_s13_n1                                                                    noise 1
  c_cv3_zeros_s13_egoctl     our ego sprite (runs/realook/native832/sprite_832x480.npz, noise 0
                             verified by sprite_check.json) composited into the control RGB exactly as
                             realook_composite.paste does (alpha + contact shadow), and its pixels with
                             alpha >= 0.5 marked KEEP (covered) in the VACE mask
  c_cv3_zeros_s13_egoctl_n1                                                             noise 1
Noise 0 = runs/realook/noise_seed0_832x480.pt (checked equal to vace_aligned.fixed_noise(832x480, 0)); noise 1 =
fixed_noise(832x480, 1) (CPU generator).

Joined windows (owner: no frame jumps; the idea of train_vace_sim.sample_rgb_windows / --blend-windows): 17-frame windows
start every 8 frames (the drive padded with its last frame), and latent slots 3:5 of window k are the same frames as slots
1:3 of window k+1. Window 0 starts from the arm's noise, window k from torch CPU seed noise_id * 100003 + k (the
sample_rgb_windows rule) with its slots 1:3 copied from window k-1's slots 3:5. At every CausVid step each window's x0
prediction is made (x0 = x_t - sigma v, upstream precision), the shared slots' x0 are averaged, and the re-noise draw is
shared too (window 0: live_step1's seed 1000 n + 1 + step; window k: that seed * 100003 + k, slots 1:3 copied from window
k-1's draw), so shared slots stay identical through every step. The final x0 latents are stitched into one latent per
drive and decoded once. A one-window drive gives exactly live_step1.causvid_latent.
Seam check (report): mean |frame t+1 - frame t| at the old independent-window switch points (vace_aligned
window_assignment) vs everywhere else, and the max/median over the 8 phases of the 8-frame cycle (03 Dec 06:19 check).

Invented-vehicle count (report): a COCO detector (torchvision Faster R-CNN ResNet-50 FPN v2, COCO_V1 weights; car, bus,
truck, score >= 0.5, box at least 40x30 px) on every accepted tick of every arm. A detection counts when its box centre
is in the bottom-centre ego region EGO_REGION and at least SLOT_FRACTION of its box lies in
  outside_sprite: the hole of the ORIGINAL (no-ego) control minus our sprite's KEEP pixels (a car the model drew into
                  the empty slot that would stay visible next to our pasted car)
  fed_hole:       the hole of the control the arm was fed (for the no-ego arms this includes the sprite's footprint)
Real traffic that the splats cover is not in a hole, and our own kept car fills most of its box, so neither counts.
This is a heuristic: the report also writes flagged stills with the boxes drawn, for a visual check.

Licence: CausVid code and weights are CC BY-NC-SA 4.0: research only, non-commercial.

More drives / checkpoints (04 Dec plan): --scenes picks the drives (any drive with a native 832 control), --arms the
arms; every arm names its LoRA checkpoint (CHECKPOINTS), and one render call loads exactly one checkpoint. The carft832
arms use runs/realook/fit-carft832/checkpoint-00500.pt (an 832x480 fit warm-started from fit-warm3e5 03000; loaded
through live_step1's explicit 832 checkpoint case) with everything else identical to the 03000 ego arms (controls,
ticks, noises, sampler). The track-level report for these runs is scripts/live_tracks.py.

  python scripts/live_egoctl.py render|report|self-test [--root ROOT] [--scenes a,b] [--arms x,y]
(slurm/realook_live3.sh chains them; outputs: ROOT/arms/<arm>/<scene>.pt, ROOT/compare/)
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
for entry in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

import live_step1 as L  # noqa: E402  (the same code dir: scripts_live3/live_step1.py)

SCENES = ("scene-0234", "scene-0043")
WH = (832, 480)
RUN = Path("runs/realook")
DEFAULT_ROOT = RUN / "live_step1_egoctl"
CONTROL = RUN / "native832/ffgs-832x480"
SPRITE = RUN / "native832/sprite_832x480.npz"
SPRITE_STAMP = RUN / "native832/sprite_check.json"
NOISE0 = RUN / "noise_seed0_832x480.pt"
BASE_REF = RUN / "native832/eval-native832-{scene}/rgb/{scene}_s0.pt"  # 24-step UniPC base model, blended windows
SPRITE_KEEP = 0.5   # sprite alpha at or above this is KEEP in the VACE mask
SCALE = 1.3
TEXT = "zeros"
RENDER_VERSION = 2   # 2: joined windows
FRAMES = 17
STRIDE = 8
WINDOW_SEED = 100003  # train_vace_sim.sample_rgb_windows: window k's fresh noise = seed * 100003 + k
# Detector rule (see the module docstring); region as fractions of (W, H): x0, y0, x1, y1.
EGO_REGION = (0.25, 0.42, 0.75, 1.0)
VEHICLES = ("car", "bus", "truck")
MIN_SCORE, MIN_BOX_WH, SLOT_FRACTION = 0.5, (40, 30), 0.4
DETECTOR = "torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1"

CHECKPOINTS = {  # name: LoRA checkpoint, its training size (live_step1.CHECKPOINT_CASES) and the step it must hold
    "warm3e5-03000": dict(path=RUN / "fit-warm3e5/checkpoint-03000.pt", size=(512, 288), step=None),
    "carft832-00500": dict(path=RUN / "fit-carft832/checkpoint-00500.pt", size=(832, 480), step=500),
}
ARMS = {
    "c_cv3_zeros_s13": dict(ego=False, noise=0, label="no ego in control, noise 0"),
    "c_cv3_zeros_s13_n1": dict(ego=False, noise=1, label="no ego in control, noise 1"),
    "c_cv3_zeros_s13_egoctl": dict(ego=True, noise=0, label="OUR CAR in control (keep), noise 0"),
    "c_cv3_zeros_s13_egoctl_n1": dict(ego=True, noise=1, label="OUR CAR in control (keep), noise 1"),
    "carft500_egoctl": dict(ego=True, noise=0, checkpoint="carft832-00500",
                            label="carft832 step 500, OUR CAR in control (keep), noise 0"),
    "carft500_egoctl_n1": dict(ego=True, noise=1, checkpoint="carft832-00500",
                               label="carft832 step 500, OUR CAR in control (keep), noise 1"),
}
DEFAULT_ARMS = tuple(name for name in ARMS if "checkpoint" not in ARMS[name])  # the 03 Dec test


def arm_checkpoint(name):
    return ARMS[name].get("checkpoint", "warm3e5-03000")
COMMON = dict(backbone="causvid_bidir2", sampler="causvid", steps=3, text=TEXT, scale=SCALE,
              timesteps=list(L.CAUSVID_TIMESTEPS), shift=L.CAUSVID_SHIFT, render_wh=list(WH),
              windows="joined: stride 8, shared slots 3:5 <-> 1:3, averaged x0, shared re-noise, stitched decode")


# ------------------------------------------------------------------------------------------------------------ inputs
def load_sprite(path=None):
    sprite = {k: np.asarray(v, np.float32) for k, v in np.load(path or SPRITE).items()}
    if set(sprite) != {"rgb", "alpha", "shadow"} or sprite["alpha"].shape != (WH[1], WH[0]):
        raise ValueError(f"{path or SPRITE}: expected an {WH[0]}x{WH[1]} sprite (rgb, alpha, shadow)")
    return sprite


def sprite_keep(sprite):
    return sprite["alpha"] >= SPRITE_KEEP


def ego_control(rgb, coverage, sprite):
    """Control frames [N, H, W, 3] uint8 + coverage [N, H, W] -> with our car pasted (realook_composite.paste: shadow,
    then alpha) and its KEEP pixels covered."""
    from realook_composite import paste

    out = np.empty_like(rgb)
    for i in range(len(rgb)):
        out[i] = paste(rgb[i], sprite)
    return out, coverage | sprite_keep(sprite)[None]


def load_noises():
    from vace_aligned import check_noise, fixed_noise

    payload = NOISE0.read_bytes()
    zero = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True).float()
    check_noise(zero, WH, str(NOISE0))
    if not torch.equal(zero, fixed_noise(WH, 0)):
        raise ValueError(f"{NOISE0} is not fixed_noise({WH}, 0)")
    one = fixed_noise(WH, 1)
    check_noise(one, WH, "fixed_noise seed 1")
    return {0: zero, 1: one}, {0: hashlib.sha256(payload).hexdigest(),
                               1: f"fixed_noise({WH[0]}x{WH[1]}, seed 1): "
                                  + hashlib.sha256(one.numpy().tobytes()).hexdigest()}


def drive_inputs(scene, sprite):
    from vace_aligned import real_inputs

    raw, rgb, coverage, _, source = real_inputs(CONTROL, scene, WH, "native", camera_only=True)
    if rgb.shape[1:3] != (WH[1], WH[0]):
        raise ValueError(f"{scene}: control is {rgb.shape[2]}x{rgb.shape[1]}, not {WH[0]}x{WH[1]}")
    selected = (raw["ok"] & ~raw["hard"]).numpy()
    ego_rgb, ego_cov = ego_control(rgb, coverage, sprite)
    return dict(raw=raw, selected=selected, source=source,
                variants={False: (rgb, coverage), True: (ego_rgb, ego_cov)})


def code_hashes():
    import realook_composite
    import train_vace_sim
    import vace_aligned

    modules = {"live_egoctl.py": sys.modules[__name__], "live_step1.py": L, "train_vace_sim.py": train_vace_sim,
               "vace_aligned.py": vace_aligned, "realook_composite.py": realook_composite}
    return {name: L.sha256_file(Path(module.__file__)) for name, module in modules.items()}


def arm_identity(name, shared, control):
    spec = {k: v for k, v in ARMS[name].items() if k != "label"}  # a carft arm's spec names its checkpoint
    identity = {"render_version": RENDER_VERSION, "arm": name, "spec": spec | COMMON, "control": control,
                "noise_sha256": shared["noise_sha256"][spec["noise"]], "checkpoint_sha256": shared["checkpoint_sha256"],
                "revision": L.REV, "causvid_sha256": L.CAUSVID_SHA256, "dtype": shared["dtype"],
                "keep_rule": shared["keep_rule"], "code": shared["code"]}
    if spec["ego"]:
        identity["sprite"] = shared["sprite"]
    return identity


# ------------------------------------------------------------------------------------------------------------ joined
def joined_windows(n):
    """-> (window count, frames of padding) for an n-frame drive: windows every 8 frames, the last one padded."""
    count = 1 if n <= FRAMES else -(-(n - FRAMES) // STRIDE) + 1
    return count, STRIDE * (count - 1) + FRAMES - n


def joined_inputs(rgb, coverage):
    """Window k's 17 control frames, k = 0..count-1 (the drive padded with its last frame, as vace_aligned.render_real)."""
    count, pad = joined_windows(len(rgb))
    if pad > 0:
        rgb = np.concatenate([rgb, np.repeat(rgb[-1:], pad, 0)])
        coverage = np.concatenate([coverage, np.repeat(coverage[-1:], pad, 0)])
    return [(rgb[STRIDE * k:STRIDE * k + FRAMES], coverage[STRIDE * k:STRIDE * k + FRAMES]) for k in range(count)]


def renoise_seed(noise_id, step, k):
    base = L.renoise_seed(noise_id, step)
    return base if k == 0 else base * WINDOW_SEED + k


@torch.no_grad()
def causvid_joined(model, contexts, text, noise, scale, noise_id, timesteps=L.CAUSVID_TIMESTEPS):
    """live_step1.causvid_latent over overlapping windows denoised together (module docstring) -> one stitched latent
    [1, 16, 5 + 2 (count - 1), h, w], or None if stopped."""
    device, dtype = contexts[0].device, contexts[0].dtype
    scales = torch.full((len(model.config.vace_layers),), float(scale), dtype=dtype, device=device)
    shape = tuple(noise.shape)
    xs = []
    for k in range(len(contexts)):
        z = noise if k == 0 else torch.randn(shape, generator=torch.Generator().manual_seed(noise_id * WINDOW_SEED + k))
        z = z.to(device, dtype).clone()
        if k:
            z[:, :, 1:3] = xs[k - 1][:, :, 3:5]
        xs.append(z)
    x0s = None
    for step, t in enumerate(timesteps):
        if L.STOP:
            return None
        sigma = L.causvid_sigma(t)
        tt = torch.tensor([int(t)], dtype=torch.long, device=device)
        x0s = []
        for x, c in zip(xs, contexts):
            v = model(hidden_states=x, timestep=tt, encoder_hidden_states=text, control_hidden_states=c,
                      control_hidden_states_scale=scales, return_dict=False)[0]
            x0s.append((x.double() - sigma * v.double()).to(v.dtype))
        for k in range(1, len(x0s)):
            shared = ((x0s[k - 1][:, :, 3:5].float() + x0s[k][:, :, 1:3].float()) / 2).to(x0s[k].dtype)
            x0s[k - 1][:, :, 3:5] = shared
            x0s[k][:, :, 1:3] = shared
        if step + 1 < len(timesteps):
            nxt = L.causvid_sigma(timesteps[step + 1])
            xs, previous = [], None
            for k, x0 in enumerate(x0s):
                eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(renoise_seed(noise_id, step, k)))
                eps = eps.to(device, x0.dtype)
                if k:
                    eps[:, :, 1:3] = previous[:, :, 3:5]
                previous = eps
                xs.append(((1 - nxt) * x0.float() + nxt * eps.float()).to(eps.dtype))
    for k in range(1, len(x0s)):
        if not torch.equal(x0s[k - 1][:, :, 3:5], x0s[k][:, :, 1:3]):
            raise RuntimeError(f"shared slots of windows {k - 1} and {k} differ")
    return torch.cat([x0s[0]] + [x[:, :, 3:5] for x in x0s[1:]], dim=2)


def seam_check(frames, selected):
    """Frame change at the independent-window switch points vs elsewhere (consecutive accepted ticks only)."""
    from vace_aligned import window_assignment

    owner = np.zeros(len(selected), int)
    for start, assigned in window_assignment(len(selected)).items():
        owner[assigned] = start
    change, seam, phase = [], [], []
    for i in range(len(selected) - 1):
        if selected[i] and selected[i + 1]:
            change.append(float(np.abs(frames[i + 1].astype(np.float32) - frames[i]).mean()))
            seam.append(owner[i] != owner[i + 1])
            phase.append(i % STRIDE)
    change, seam, phase = np.array(change), np.array(seam, bool), np.array(phase)
    if not len(change) or not seam.any() or seam.all():
        return {"transitions": int(len(change))}
    by_phase = [float(change[phase == p].mean()) for p in range(STRIDE) if (phase == p).any()]
    return {"transitions": int(len(change)), "seam_change_mean": float(change[seam].mean()),
            "other_change_mean": float(change[~seam].mean()),
            "seam_over_other": float(change[seam].mean() / max(change[~seam].mean(), 1e-9)),
            "phase_max_over_median": float(max(by_phase) / max(np.median(by_phase), 1e-9)),
            "change_by_phase": by_phase}


# ------------------------------------------------------------------------------------------------------------ render
@torch.no_grad()
def render(a):
    import train_vace_sim
    from realook_composite import verify_stamp
    from vace_aligned import coverage_settings, encode_context

    L.check_env()
    device = torch.device(L.DEVICE)
    if L.on_gpu():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    else:
        dtype = torch.float32
    root = a.root
    started = perf_counter()
    verify_stamp(SPRITE_STAMP)
    sprite = load_sprite()
    noises, noise_sha = load_noises()
    threshold, erode = coverage_settings()
    shared = {"noise_sha256": noise_sha, "dtype": str(dtype), "code": code_hashes(),
              "keep_rule": {"alpha_threshold": threshold, "cover_erode": erode, "repaint": False,
                            "sprite_keep_alpha": SPRITE_KEEP},
              "sprite": {"file": str(SPRITE), "sha256": L.sha256_file(SPRITE)}}

    arms, scenes = list(a.arms), list(a.scenes)
    checkpoints = {arm_checkpoint(name) for name in arms}
    if len(checkpoints) != 1:
        raise SystemExit(f"one render call loads one checkpoint; these arms need {sorted(checkpoints)}")
    ck = CHECKPOINTS[checkpoints.pop()]
    print(f"LOADING VAE + VACE + LoRA {ck['path']} (trained at {ck['size'][0]}x{ck['size'][1]})", flush=True)
    vae = train_vace_sim.load_codec(device, dtype, disable_mmap=True)
    model, shared["checkpoint_sha256"] = L.load_vace_with_lora(device, dtype, path=ck["path"], size=ck["size"],
                                                               step=ck["step"])
    text = torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device)
    print(f"MODELS_LOADED {perf_counter() - started:.1f}s", flush=True)

    drives, todo = {}, {}
    for scene in scenes:
        drives[scene] = drive_inputs(scene, sprite)
        for name in arms:
            identity = arm_identity(name, shared, drives[scene]["source"])
            if not L.reusable(root / "arms" / name / f"{scene}.pt", identity):
                todo.setdefault(scene, []).append((name, identity))
    if not todo:
        print("REUSED every arm", flush=True)
        return

    print("LOADING CausVid bidirectional checkpoint 2", flush=True)
    state, _ = L.load_causvid(L.causvid_path(), root)
    converted = L.convert_wan_state(state)
    base = L.base_parameters(model)
    L.check_swap_names(base, converted)
    before = L.vace_fingerprint(model)
    L.swap_backbone(model, converted)
    del state, converted, base
    if L.vace_fingerprint(model) != before:
        raise RuntimeError("the backbone swap changed the VACE branch")
    print("SWAPPED backbone -> causvid_bidir2", flush=True)

    timing_path = root / "render_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    gpu = L.gpu_label(device)
    timing.update(gpu=gpu, torch=torch.__version__, dtype=str(dtype), render_wh=list(WH))
    timing.setdefault("arms", {})
    print(f"GPU {gpu}", flush=True)
    for scene, jobs in todo.items():
        drive = drives[scene]
        n = len(drive["selected"])
        ticks = drive["raw"]["ticks"].tolist()
        if ticks != list(range(ticks[0], ticks[0] + n)):
            raise ValueError(f"{scene}: joined windows need a contiguous timeline")
        contexts, encode = {}, {}
        for ego in sorted({ARMS[name]["ego"] for name, _ in jobs}):
            L.sync()
            t0 = perf_counter()
            contexts[ego] = [encode_context(vae, *clip) for clip in joined_inputs(*drive["variants"][ego])]
            L.sync()
            encode[ego] = perf_counter() - t0
        count, pad = joined_windows(n)
        print(f"CONTEXTS {scene} ticks={n} accepted={int(drive['selected'].sum())} joined windows={count} "
              f"(padded {pad})", flush=True)
        for name, identity in jobs:
            spec = ARMS[name]
            L.sync()
            t0 = perf_counter()
            latent = causvid_joined(model, contexts[spec["ego"]], text, noises[spec["noise"]], SCALE, spec["noise"])
            L.sync()
            t1 = perf_counter()
            if latent is None:
                break
            frames = L.decode_rgb(vae, latent)
            L.sync()
            decoded = perf_counter() - t1
            if len(frames) != STRIDE * (count - 1) + FRAMES:
                raise ValueError(f"stitched decode gave {len(frames)} frames for {count} windows")
            output = frames[:n].copy()
            rendered = drive["selected"].copy()
            output[~rendered] = 0  # the zero-fill convention for rejected ticks
            L.atomic_torch_save(drive["raw"] | {
                "rgb": torch.from_numpy(output).permute(0, 3, 1, 2).contiguous(), "rendered": torch.from_numpy(rendered),
                "crop_top": 0, "render_wh": list(WH), "identity": identity, "label": spec["label"],
                "method": f"live-egoctl-{name}"}, root / "arms" / name / f"{scene}.pt")
            timing["arms"].setdefault(name, {})[scene] = {
                "gpu": gpu, "joined_windows": count, "accepted": int(rendered.sum()), "encode_s_drive": encode[spec["ego"]],
                "denoise_s_drive": t1 - t0, "decode_s_drive": decoded, "forwards": 3 * count,
                "s_per_accepted_frame": (encode[spec["ego"]] + t1 - t0 + decoded) / max(int(rendered.sum()), 1)}
            L.atomic_json(timing, timing_path)
            print(f"ARM {name} {scene} denoise {t1 - t0:.1f}s decode {decoded:.1f}s ({count} joined windows)",
                  flush=True)
        if L.STOP:
            break
        del contexts
    timing["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30 if L.on_gpu() else None
    timing["job_seconds"] = perf_counter() - started
    L.atomic_json(timing, timing_path)
    if L.STOP:
        raise SystemExit("STOPPED before finishing: rerun to resume (finished arms are reused)")
    print("RENDER_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ counting
def region_mask(h, w):
    x0, y0, x1, y1 = EGO_REGION
    mask = np.zeros((h, w), bool)
    mask[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)] = True
    return mask


def counted(detections, slot, region):
    """detections: [(x0, y0, x1, y1, label, score)] in pixels; slot: [H, W] bool. -> the boxes that count."""
    h, w = slot.shape
    out = []
    for x0, y0, x1, y1, label, score in detections:
        if label not in VEHICLES or score < MIN_SCORE or x1 - x0 < MIN_BOX_WH[0] or y1 - y0 < MIN_BOX_WH[1]:
            continue
        cx, cy = int(min(max((x0 + x1) / 2, 0), w - 1)), int(min(max((y0 + y1) / 2, 0), h - 1))
        if not region[cy, cx]:
            continue
        a, b, c, d = int(max(x0, 0)), int(max(y0, 0)), int(min(np.ceil(x1), w)), int(min(np.ceil(y1), h))
        if (d - b) * (c - a) > 0 and slot[b:d, a:c].mean() >= SLOT_FRACTION:
            out.append((x0, y0, x1, y1, label, score))
    return out


def load_detector(device):
    """-> (callable frames [n, H, W, 3] uint8 -> [[(x0, y0, x1, y1, label, score)]], name) or (None, why)."""
    try:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.3).to(device).eval()
        names = weights.meta["categories"]
    except Exception as error:  # noqa: BLE001 - no weights cached: visual check only
        return None, f"unavailable: {type(error).__name__}: {error}"

    @torch.no_grad()
    def detect(frames):
        out = []
        for start in range(0, len(frames), 8):
            batch = [torch.from_numpy(f).to(device).permute(2, 0, 1).float().div(255) for f in frames[start:start + 8]]
            for result in model(batch):
                out.append([(*map(float, box.tolist()), names[int(label)], float(score)) for box, label, score in
                            zip(result["boxes"].cpu(), result["labels"].cpu(), result["scores"].cpu())])
        return out

    return detect, DETECTOR


def count_arm(detect, frames, ticks, selected, fed_hole, slot_outside, region):
    """Per accepted tick: counted boxes under both rules. frames [N, H, W, 3] uint8."""
    idx = np.flatnonzero(selected)
    found = detect(frames[idx])
    rows = {"outside_sprite": {}, "fed_hole": {}}
    for i, dets in zip(idx, found):
        for rule, slot in (("outside_sprite", slot_outside[i]), ("fed_hole", fed_hole[i])):
            boxes = counted(dets, slot & region, region)
            if boxes:
                rows[rule][int(ticks[i])] = [[round(v, 1) if isinstance(v, float) else v for v in box] for box in boxes]
    return {"frames_scored": int(len(idx)),
            **{f"frames_flagged_{rule}": len(v) for rule, v in rows.items()},
            "flagged": rows}


# ------------------------------------------------------------------------------------------------------------ report
def seam_cells(seam):
    if "seam_over_other" not in seam:
        return "- | -"
    return (f"{seam['seam_change_mean']:.1f}/{seam['other_change_mean']:.1f} = {seam['seam_over_other']:.2f} | "
            f"{seam['phase_max_over_median']:.2f}")


def draw_boxes(frame, boxes, color=(255, 40, 40)):
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = EGO_REGION
    w, h = image.size
    draw.rectangle((x0 * w, y0 * h, x1 * w - 1, y1 * h - 1), outline=(80, 200, 255), width=1)
    for box in boxes:
        draw.rectangle(box[:4], outline=color, width=3)
        draw.text((box[0] + 3, box[1] + 2), f"{box[4]} {box[5]:.2f}", fill=color)
    return np.asarray(image)


def report(a):
    from realook_composite import paste

    L.check_env()
    root, compare = a.root, a.root / "compare"
    compare.mkdir(parents=True, exist_ok=True)
    sprite = load_sprite()
    keep = sprite_keep(sprite)
    region = region_mask(WH[1], WH[0])
    device = torch.device(L.DEVICE)
    detect, detector = load_detector(device) if a.detector is None else a.detector
    print(f"DETECTOR {detector}", flush=True)
    summary = {"detector": detector, "rule": {
        "vehicles": VEHICLES, "min_score": MIN_SCORE, "min_box_wh_px": MIN_BOX_WH, "slot_fraction": SLOT_FRACTION,
        "ego_region_xyxy_fraction": EGO_REGION,
        "outside_sprite": "box centre in the ego region and >= slot_fraction of the box in (hole of the ORIGINAL "
                          "no-ego control) minus (our sprite's keep pixels)",
        "fed_hole": "box centre in the ego region and >= slot_fraction of the box in the hole of the control this "
                    "arm was fed"}, "arms": {}, "base_ref": {}, "notes": [
        "heuristic count; flagged stills (*_flagged.jpg) show every counted box for a visual check",
        "ego_keep_mae: |output - control with our car| on the sprite's keep pixels (0-255); small = our car kept",
        "mae_vs_control_on_covered: on pixels the ORIGINAL splats cover (outside our sprite)",
        "seam: mean |frame t+1 - t| (0-255) at the old independent-window switch points vs elsewhere; joined windows "
        "should give seam_over_other ~ 1 (03 Dec independent 24-step renders: ~1.9)",
        f"CausVid licence: {L.CAUSVID_LICENSE}"]}
    scenes = list(a.scenes)
    names = [n for n in a.arms if all((root / "arms" / n / f"{s}.pt").exists() for s in scenes)]
    if len(names) < len(a.arms):
        print(f"REPORT_INCOMPLETE have {names}", flush=True)
    for scene in scenes:
        drive = drive_inputs(scene, sprite)
        raw, selected, ticks = drive["raw"], drive["selected"], drive["raw"]["ticks"].numpy()
        (rgb, coverage), (ego_rgb, ego_cov) = drive["variants"][False], drive["variants"][True]
        hole = ~coverage
        outside = hole & ~keep[None]
        outputs = {}
        for name in names:
            saved = torch.load(root / "arms" / name / f"{scene}.pt", map_location="cpu", weights_only=True)
            if not torch.equal(saved["ticks"], raw["ticks"]):
                raise ValueError(f"{name} {scene}: tick timeline differs from the control")
            outputs[name] = saved["rgb"].permute(0, 2, 3, 1).numpy()
        base = None
        ref = Path(str(BASE_REF).format(scene=scene))
        if ref.exists():
            saved = torch.load(ref, map_location="cpu", weights_only=True)
            if tuple(saved["rgb"].shape[1:]) == (3, WH[1], WH[0]) and torch.equal(saved["ticks"], raw["ticks"]):
                base = saved["rgb"].permute(0, 2, 3, 1).numpy()
        for name in names:
            frames, ego = outputs[name], ARMS[name]["ego"]
            tensor = torch.from_numpy(frames).permute(0, 3, 1, 2)
            covered = torch.from_numpy(coverage & ~keep[None])
            metrics = L.frame_metrics(tensor, None, selected, torch.from_numpy(rgb).permute(0, 3, 1, 2), covered)
            idx = np.flatnonzero(selected)
            core = keep[None, ..., None].repeat(3, -1)
            metrics["ego_keep_mae"] = float(np.abs(frames[idx].astype(np.float32) - ego_rgb[idx])[
                np.broadcast_to(core, (len(idx),) + core.shape[1:])].mean())
            metrics["seam"] = seam_check(frames, selected)
            if detect is not None:
                metrics |= count_arm(detect, frames, ticks, selected, ~(ego_cov if ego else coverage), outside, region)
            row = summary["arms"].setdefault(name, {"label": ARMS[name]["label"], "drives": {}})
            row["drives"][scene] = metrics
            print(f"ARM {name} {scene} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                   for k, v in metrics.items() if k != "flagged"), flush=True)
        summary.setdefault("control_seam", {})[scene] = seam_check(np.where(coverage[..., None], rgb, 0), selected)
        if base is not None:
            summary["base_ref"][scene] = {"file": str(ref), "seam": seam_check(base, selected)}
            if detect is not None:
                summary["base_ref"][scene] |= count_arm(detect, base, ticks, selected, hole, outside, region)
        # side-by-side: row 1 = fed without our car, row 2 = fed with it; base 24-step as a 4th column if present
        shown_control = np.where(coverage[..., None], rgb, 0)
        shown_ego = np.where(ego_cov[..., None], ego_rgb, 0)
        top = [("control as fed: NO ego (holes black)", shown_control)]
        bottom = [("control as fed: OUR CAR pasted + KEEP (holes black)", shown_ego)]
        for name in names:
            (bottom if ARMS[name]["ego"] else top).append((f"CausVid 3-step x1.3 | {ARMS[name]['label']}",
                                                           outputs[name]))
        if base is not None:
            pasted = np.stack([paste(f, sprite) for f in base])
            top.append(("base VACE 24-step UniPC (reference, blended)", base))
            bottom.append(("base 24-step + our car pasted after (today)", pasted))
        columns = max(len(top), len(bottom))
        panels = top + [("", None)] * (columns - len(top)) + bottom + [("", None)] * (columns - len(bottom))

        def sheet(i, j, boxes=None):
            tiles = []
            for label, frames in panels:
                frame = np.zeros((WH[1], WH[0], 3), np.uint8) if frames is None else frames[j]
                if boxes is not None and label in boxes:
                    frame = draw_boxes(frame, boxes[label])
                tiles.append(L.tile(frame, label))
            return L.grid(tiles, columns, f"{scene} t{int(ticks[i]):04d} | ego-in-control test, CausVid 3-step zero "
                                          f"text VACE x1.3, native 832x480")

        L.write_mp4((sheet(i, j) for i, j in L.held_indices(selected)), compare / f"{scene}_side_by_side.mp4")
        accepted = np.flatnonzero(selected)
        mid = int(accepted[len(accepted) // 2])
        sheet(mid, mid).convert("RGB").save(compare / f"{scene}_mid_t{int(ticks[mid]):04d}.jpg", quality=92)
        crop = sheet(mid, mid)  # the ego region of every tile, full resolution
        x0, y0, x1, y1 = EGO_REGION
        tw, th = WH[0], WH[1] + 22
        from PIL import Image

        crops = [crop.crop((c * tw + round(x0 * WH[0]), 26 + r * th + 22 + round(y0 * WH[1]),
                            c * tw + round(x1 * WH[0]), 26 + r * th + 22 + round(y1 * WH[1])))
                 for r in range(2) for c in range(columns)]
        cw, ch = crops[0].size
        board = Image.new("RGB", (cw * columns, ch * 2))
        for k, image in enumerate(crops):
            board.paste(image, ((k % columns) * cw, (k // columns) * ch))
        board.save(compare / f"{scene}_mid_ego_region.jpg", quality=92)
        if detect is not None:  # per arm: the flagged tick with the most boxes (or none), boxes drawn
            for name in names:
                flags = summary["arms"][name]["drives"][scene]["flagged"]["outside_sprite"]
                tick = max(flags, key=lambda t: len(flags[t])) if flags else None
                if tick is None:
                    continue
                i = int(np.flatnonzero(ticks == tick)[0])
                label = f"CausVid 3-step x1.3 | {ARMS[name]['label']}"
                sheet(i, i, {label: flags[tick]}).convert("RGB").save(
                    compare / f"{scene}_flagged_{name}_t{tick:04d}.jpg", quality=90)
    for name, row in summary["arms"].items():
        row["total"] = {k: int(sum(d.get(k, 0) for d in row["drives"].values()))
                        for k in ("frames_scored", "frames_flagged_outside_sprite", "frames_flagged_fed_hole")}
    L.atomic_json(summary, compare / "summary.json")
    lines = [f"# Ego-in-control test (CausVid 3-step, zero text, VACE x{SCALE}, {WH[0]}x{WH[1]})", "",
             f"Detector: {detector}", "",
             "| arm | drive | frames | invented car outside our sprite | in fed hole | ego keep MAE | covered MAE "
             "| seam/other change | phase max/median |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, row in summary["arms"].items():
        for scene, d in row["drives"].items():
            lines.append(f"| {name} | {scene} | {d.get('frames_scored', '-')} | "
                         f"{d.get('frames_flagged_outside_sprite', '-')} | {d.get('frames_flagged_fed_hole', '-')} | "
                         f"{d['ego_keep_mae']:.1f} | {d['mae_vs_control_on_covered']:.1f} | {seam_cells(d['seam'])} |")
    for scene, d in summary["base_ref"].items():
        lines.append(f"| base 24-step ref (blended) | {scene} | {d.get('frames_scored', '-')} | "
                     f"{d.get('frames_flagged_outside_sprite', '-')} | {d.get('frames_flagged_fed_hole', '-')} | - | - | "
                     f"{seam_cells(d['seam'])} |")
    for scene, d in summary["control_seam"].items():
        lines.append(f"| splat control (input) | {scene} | - | - | - | - | - | {seam_cells(d)} |")
    (compare / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("REPORT_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ self-test
def self_test():
    """CPU, tiny models, two synthetic 64x64 drives: ego compositing, render, full reuse, report, the counting rule."""
    global WH, SPRITE, SPRITE_STAMP, NOISE0, CONTROL, BASE_REF, MIN_BOX_WH
    from diffusers import AutoencoderKLWan
    from peft import LoraConfig
    import realook_composite
    import train_vace_sim
    from train_vace_sim import TARGET_MODULES
    import vace_aligned

    torch.set_num_threads(2)
    # 1. counting rule
    slot = np.zeros((100, 200), bool)
    slot[50:, 60:140] = True
    reg = np.zeros((100, 200), bool)
    reg[40:, 50:150] = True
    dets = [(70, 60, 130, 95, "car", 0.9),     # in the slot: counts
            (70, 60, 130, 95, "person", 0.9),  # not a vehicle
            (70, 60, 130, 95, "car", 0.3),     # low score
            (70, 60, 90, 70, "car", 0.9),      # too small
            (0, 0, 60, 40, "truck", 0.9),      # centre outside the region
            (150, 50, 199, 99, "car", 0.9)]    # centre outside the region (x = 174.5)
    assert counted(dets, slot, reg) == [dets[0]]
    half = slot.copy()
    half[50:, 60:110] = False  # box 70..130: 20 of 60 columns left in the slot = 0.33 < 0.4
    assert counted(dets[:1], half, reg) == []
    print("SELFTEST counting rule", flush=True)

    # 2. joined sampler: one window == live_step1.causvid_latent; an oracle recovers one consistent latent; shared slots
    # identical; padding / window counts; seam check
    assert joined_windows(17) == (1, 0) and joined_windows(9) == (1, 8) and joined_windows(20) == (2, 5)
    assert joined_windows(185) == (22, 0) and joined_windows(186) == (23, 7)
    clips = joined_inputs(np.arange(20)[:, None, None, None].repeat(3, 3).astype(np.uint8), np.ones((20, 1, 1), bool))
    assert len(clips) == 2 and clips[1][0][:, 0, 0, 0].tolist() == list(range(8, 20)) + [19] * 5

    class Tiny(torch.nn.Module):
        config = argparse.Namespace(vace_layers=[0, 1])

        def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                    control_hidden_states_scale, return_dict):
            return (hidden_states * 0.3 + control_hidden_states[:, :16] * 0.1 - 0.05,)

    g = torch.Generator().manual_seed(4)
    ctx = torch.randn(1, 96, 5, 4, 4, generator=g)
    noise = torch.randn(1, 16, 5, 4, 4, generator=g)
    text = torch.zeros(1, 1, 4096)
    assert torch.equal(causvid_joined(Tiny(), [ctx], text, noise, 1.3, 1), L.causvid_latent(Tiny(), ctx, text, noise, 1.3, 1))
    truth = torch.randn(1, 16, 9, 4, 4, generator=g)  # 3 windows: slots 0:5, 2:7, 4:9

    class Oracle(Tiny):
        def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                    control_hidden_states_scale, return_dict):
            k = int(control_hidden_states[0, 0, 0, 0, 0])
            s = L.causvid_sigma(int(timestep))
            return ((hidden_states.float() - truth[:, :, 2 * k:2 * k + 5]) / s,)

    marked = [torch.full((1, 96, 5, 4, 4), float(k)) for k in range(3)]
    out = causvid_joined(Oracle(), marked, text, noise, 1.0, 0)
    assert out.shape == truth.shape and torch.allclose(out, truth, atol=1e-5), (out - truth).abs().max()
    torch.manual_seed(0)
    windows = [torch.randn(1, 96, 5, 4, 4) for _ in range(3)]
    joined = causvid_joined(Tiny(), windows, text, noise, 1.0, 0)  # raises if shared slots ever differ
    assert joined.shape == (1, 16, 9, 4, 4)
    solo = L.causvid_latent(Tiny(), windows[0], text, noise, 1.0, 0)
    assert not torch.equal(joined[:, :, :5], solo)  # window 0's shared slots are averaged with window 1
    f = np.zeros((49, 2, 2, 3), np.uint8)  # windows 0, 8, ..., 32: switch points after frames 12, 20, 28, 36
    for i in range(1, 49):
        f[i] = f[i - 1] + (9 if i - 1 in (12, 20, 28, 36) else 3)  # a jump at each old switch point
    seam = seam_check(f, np.ones(49, bool))
    # phase 4 holds the 4 switch transitions (9) and transitions 4 and 44 (3): mean 7, median of phases 3
    assert abs(seam["seam_over_other"] - 3) < 1e-6 and abs(seam["phase_max_over_median"] - 7 / 3) < 1e-6, seam
    smooth = seam_check(np.cumsum(np.full((49, 2, 2, 3), 3, np.uint8), 0, dtype=np.uint8), np.ones(49, bool))
    assert abs(smooth["seam_over_other"] - 1) < 1e-6
    print("SELFTEST joined CausVid sampler (1 window == live_step1; oracle stitched == truth) and seam check", flush=True)

    # 3. fake drives + sprite + tiny models, end to end
    saved = dict(WH=WH, SPRITE=SPRITE, SPRITE_STAMP=SPRITE_STAMP, NOISE0=NOISE0, CONTROL=CONTROL, BASE_REF=BASE_REF)
    saved_l = {k: getattr(L, k) for k in ("DEVICE", "load_vace_with_lora", "load_causvid", "causvid_path")}
    saved_m = (train_vace_sim.load_codec, vace_aligned.real_inputs, vace_aligned.fixed_noise,
               realook_composite.verify_stamp)

    def fake_inputs(directory, scene, render_wh=None, control_mode=None, camera_only=False):
        assert tuple(render_wh) == WH and control_mode == "native" and camera_only
        n = 20 if scene == SCENES[0] else 9
        g = np.random.default_rng(n)
        ok = torch.ones(n, dtype=torch.bool)
        ok[5] = False
        raw = {"ticks": torch.arange(100, 100 + n), "ok": ok, "hard": torch.zeros(n, dtype=torch.bool)}
        coverage = g.random((n, 64, 64)) > 0.3
        coverage[:, 30:, 16:48] = False  # the ego slot is a hole
        rgb = g.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8)
        return raw, rgb, coverage, None, {"control_sha256": f"fake-{scene}", "geometry_mode": "fixed_rig_camera_only"}

    def fake_model(device, dtype, path=None, size=(512, 288), step=None):
        assert Path(path) == CHECKPOINTS["warm3e5-03000"]["path"] and tuple(size) == (512, 288) and step is None
        model = L.tiny_vace()
        model.requires_grad_(False)
        model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
        return model.eval(), "fake-checkpoint"

    vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True]).eval()
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        WH = (64, 64)
        alpha = np.zeros((64, 64), np.float32)
        alpha[40:56, 24:40] = 1.0
        alpha[39, 24:40] = 0.3  # soft edge: pasted but not KEEP
        sprite_rgb = np.zeros((64, 64, 3), np.float32)
        sprite_rgb[..., 0] = 0.8
        np.savez_compressed(tmp / "sprite.npz", rgb=sprite_rgb, alpha=alpha, shadow=np.zeros((64, 64), np.float32))
        torch.save(torch.randn(1, 16, 5, 8, 8, generator=torch.Generator().manual_seed(0)), tmp / "noise0.pt")
        SPRITE, SPRITE_STAMP, NOISE0, CONTROL = tmp / "sprite.npz", tmp / "stamp.json", tmp / "noise0.pt", tmp
        BASE_REF = tmp / "base-{scene}.pt"
        (tmp / "causvid").write_bytes(b"x")
        L.DEVICE = "cpu"
        L.load_vace_with_lora = fake_model
        L.causvid_path = lambda: tmp / "causvid"
        L.load_causvid = lambda path, root: (L.tiny_original_state(), ["generator"])
        train_vace_sim.load_codec = lambda *args, **kwargs: vae
        vace_aligned.real_inputs = fake_inputs
        vace_aligned.fixed_noise = lambda render_wh, seed: torch.randn(
            1, 16, 5, 8, 8, generator=torch.Generator().manual_seed(seed))
        realook_composite.verify_stamp = lambda path: print(f"(fake stamp {path})")
        try:
            sprite = load_sprite()
            raw, rgb, cov, _, _ = fake_inputs(None, SCENES[0], WH, "native", True)
            ego_rgb, ego_cov = ego_control(rgb, cov, sprite)
            assert ego_cov[:, 40:56, 24:40].all() and not ego_cov[:, 39, 24:40].any()
            assert (ego_cov == (cov | (alpha >= 0.5))).all()
            assert (ego_rgb[:, 45, 30] == (204, 0, 0)).all() and np.array_equal(ego_rgb[:, :30], rgb[:, :30])
            print("SELFTEST ego compositing: paste + KEEP mask (alpha >= 0.5 only)", flush=True)
            # noise 0 must be fixed_noise(WH, 0)
            torch.save(torch.zeros(1, 16, 5, 8, 8), tmp / "bad.pt")
            NOISE0 = tmp / "bad.pt"
            try:
                load_noises()
                raise AssertionError("a noise that is not fixed_noise(WH, 0) must be refused")
            except ValueError:
                pass
            NOISE0 = tmp / "noise0.pt"
            a = argparse.Namespace(root=tmp / "live", detector=None, scenes=SCENES, arms=DEFAULT_ARMS)
            try:
                render(argparse.Namespace(root=tmp / "mixed", detector=None, scenes=SCENES,
                                          arms=("c_cv3_zeros_s13_egoctl", "carft500_egoctl")))
                raise AssertionError("arms of two checkpoints in one render call must be refused")
            except SystemExit as error:
                assert "one checkpoint" in str(error)
            render(a)
            paths = {(n, s): tmp / "live" / "arms" / n / f"{s}.pt" for n in DEFAULT_ARMS for s in SCENES}
            assert not (tmp / "live" / "arms" / "carft500_egoctl").exists()
            assert all(p.exists() for p in paths.values())
            out = {k: torch.load(p, weights_only=True) for k, p in paths.items()}
            first = out["c_cv3_zeros_s13_egoctl", SCENES[0]]
            assert first["rgb"].shape == (20, 3, 64, 64) and first["identity"]["spec"]["ego"]
            assert first["identity"]["spec"]["scale"] == 1.3 and "sprite" in first["identity"]
            assert "sprite" not in out["c_cv3_zeros_s13", SCENES[0]]["identity"]
            assert not first["rgb"][5].any() and first["rgb"][4].any()
            s = SCENES[0]
            assert not torch.equal(out["c_cv3_zeros_s13", s]["rgb"], out["c_cv3_zeros_s13_egoctl", s]["rgb"])
            assert not torch.equal(out["c_cv3_zeros_s13", s]["rgb"], out["c_cv3_zeros_s13_n1", s]["rgb"])
            assert out["c_cv3_zeros_s13_n1", s]["identity"]["noise_sha256"].startswith("fixed_noise(64x64, seed 1)")
            stamps = {k: p.stat().st_mtime_ns for k, p in paths.items()}
            render(a)  # all reused
            assert stamps == {k: p.stat().st_mtime_ns for k, p in paths.items()}
            # a fake detector: a car in the slot for no-ego arms (outside the sprite), our car for ego arms
            torch.save(out["c_cv3_zeros_s13", SCENES[0]], tmp / f"base-{SCENES[0]}.pt")  # a stand-in 24-step ref

            def fake_detect(frames):  # a car over the slot in every frame: 65% of its box is outside the sprite
                return [[(18, 34, 46, 60, "car", 0.9)] for _ in frames]

            def fake_detect_ego(frames):  # only our car's own box (sprite box): never counted outside the sprite
                return [[(24, 40, 40, 56, "car", 0.95)] for _ in frames]

            saved_min, MIN_BOX_WH = MIN_BOX_WH, (8, 8)
            try:
                a.detector = (fake_detect, "fake detector")
                report(a)
                summary = json.loads((tmp / "live" / "compare" / "summary.json").read_text())
                row = summary["arms"]["c_cv3_zeros_s13"]["drives"][SCENES[0]]
                assert row["frames_scored"] == 19 and row["frames_flagged_outside_sprite"] == 19
                assert summary["arms"]["c_cv3_zeros_s13"]["total"]["frames_scored"] == 19 + 8
                assert summary["base_ref"][SCENES[0]]["frames_flagged_outside_sprite"] == 19
                assert "seam_over_other" in row["seam"] and SCENES[1] in summary["control_seam"]
                timing = json.loads((tmp / "live" / "render_timing.json").read_text())
                assert timing["arms"]["c_cv3_zeros_s13"][SCENES[0]]["joined_windows"] == 2
                compare = tmp / "live" / "compare"
                for scene in SCENES:
                    assert (compare / f"{scene}_side_by_side.mp4").stat().st_size > 0
                    assert list(compare.glob(f"{scene}_mid_t*.jpg")) and (compare / f"{scene}_mid_ego_region.jpg").exists()
                assert list(compare.glob(f"{SCENES[0]}_flagged_c_cv3_zeros_s13_t*.jpg"))
                assert (compare / "summary.md").read_text().count("| c_cv3") == 8
                a.detector = (fake_detect_ego, "fake detector (our car only)")
                report(a)
                summary = json.loads((tmp / "live" / "compare" / "summary.json").read_text())
                for name in DEFAULT_ARMS:
                    d = summary["arms"][name]["drives"][SCENES[0]]
                    assert d["frames_flagged_outside_sprite"] == 0, name
                    # in the fed hole: our car's box is a hole for the no-ego arms only
                    assert (d["frames_flagged_fed_hole"] > 0) == (not ARMS[name]["ego"]), name
                a.detector = (None, "unavailable: test")
                report(a)  # no detector: still MP4s, stills and metrics
            finally:
                MIN_BOX_WH = saved_min
            # an output made from other inputs is refused, never silently reused
            payload = torch.load(paths["c_cv3_zeros_s13_egoctl", SCENES[1]], weights_only=True)
            payload["identity"]["sprite"] = {"file": "x", "sha256": "other"}
            torch.save(payload, paths["c_cv3_zeros_s13_egoctl", SCENES[1]])
            try:
                render(argparse.Namespace(root=tmp / "live", detector=None, scenes=SCENES, arms=DEFAULT_ARMS))
                raise AssertionError("a changed identity must be refused")
            except ValueError as error:
                assert "sprite" in str(error)
        finally:
            WH, SPRITE, SPRITE_STAMP, NOISE0, CONTROL, BASE_REF = (saved[k] for k in saved)
            for k, v in saved_l.items():
                setattr(L, k, v)
            (train_vace_sim.load_codec, vace_aligned.real_inputs, vace_aligned.fixed_noise,
             realook_composite.verify_stamp) = saved_m
    print("SELFTEST fake end-to-end: 4 arms x 2 drives rendered, reused, reported (MP4s, stills, counts), "
          "identity change refused", flush=True)
    checkpoint_cases_test()
    print("SELFTEST_OK", flush=True)


def checkpoint_cases_test():
    """live_step1.load_vace_with_lora on tiny models: the 512 and 832 cases load; identity, step, key and shape
    mismatches are refused."""
    from peft import LoraConfig
    import train_vace_sim
    from train_vace_sim import BASE_REVISION, TARGET_MODULES
    from vace_aligned import FORMAT

    saved = train_vace_sim.load_transformer
    train_vace_sim.load_transformer = lambda *args, **kwargs: L.tiny_vace()
    try:
        reference = L.tiny_vace()
        reference.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=TARGET_MODULES))
        lora = {n: torch.randn(p.shape, generator=torch.Generator().manual_seed(i))
                for i, (n, p) in enumerate(reference.named_parameters()) if p.requires_grad}
        base = {"revision": L.REV, "base": BASE_REVISION, "frames": L.FRAMES, "conditioning": FORMAT}
        with TemporaryDirectory() as temporary:
            tmp = Path(temporary)

            def save(name, identity, step=500, weights=None):
                torch.save({"step": step, "identity": identity, "lora": weights or lora}, tmp / name)
                return tmp / name

            ok512 = save("512.pt", base | {"size": (512, 288)}, step=3000)
            ok832 = save("832.pt", base | {"size": (832, 480), "init_size": (512, 288), "init_sha256": "x"})
            model, sha = L.load_vace_with_lora("cpu", torch.float32, path=ok512)
            name = next(iter(lora))
            assert torch.equal(dict(model.named_parameters())[name].detach(), lora[name])
            assert sha == L.sha256_file(ok512)
            model, _ = L.load_vace_with_lora("cpu", torch.float32, path=ok832, size=(832, 480), step=500)
            assert torch.equal(dict(model.named_parameters())[name].detach(), lora[name])
            wrong = {
                "832 file as 512": (ok832, (512, 288), None),
                "512 file as 832": (ok512, (832, 480), None),
                "832 at the wrong step": (ok832, (832, 480), 250),
                "832 without init_size": (save("a.pt", base | {"size": (832, 480)}), (832, 480), None),
                "832 from a 640 init": (save("b.pt", base | {"size": (832, 480), "init_size": (640, 352)}),
                                        (832, 480), None),
                "other revision": (save("c.pt", base | {"size": (832, 480), "init_size": (512, 288), "revision": "r"}),
                                   (832, 480), None),
                "other conditioning": (save("d.pt", base | {"size": (512, 288), "conditioning": "sixview"}),
                                       (512, 288), None),
                "missing key": (save("e.pt", base | {"size": (512, 288)},
                                     weights={k: v for k, v in lora.items() if k != name}), (512, 288), None),
                "wrong shape": (save("f.pt", base | {"size": (512, 288)},
                                     weights=lora | {name: torch.zeros(1, *lora[name].shape)}), (512, 288), None),
                "unknown size": (ok512, (640, 352), None),
            }
            for label, (path, size, step) in wrong.items():
                try:
                    L.load_vace_with_lora("cpu", torch.float32, path=path, size=size, step=step)
                except ValueError:
                    continue
                raise AssertionError(f"{label}: must be refused")
    finally:
        train_vace_sim.load_transformer = saved
    print("SELFTEST checkpoint cases: 512 and 832 load; identity / step / key / shape mismatches refused", flush=True)


def scene_list(text):
    scenes = tuple(s for s in text.split(",") if s)
    if not scenes or any(not s.startswith("scene-") for s in scenes):
        raise argparse.ArgumentTypeError(f"expected scene-XXXX[,scene-YYYY...], got {text!r}")
    return scenes


def arm_list(text):
    arms = tuple(s for s in text.split(",") if s)
    unknown = [s for s in arms if s not in ARMS]
    if not arms or unknown:
        raise argparse.ArgumentTypeError(f"unknown arms {unknown}; known: {list(ARMS)}")
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("render", "report", "self-test"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scenes", type=scene_list, default=SCENES, help="comma-separated drives")
    parser.add_argument("--arms", type=arm_list, default=DEFAULT_ARMS, help="comma-separated arms")
    a = parser.parse_args()
    a.detector = None
    signal.signal(signal.SIGUSR1, L.request_stop)
    signal.signal(signal.SIGTERM, L.request_stop)
    if a.stage == "self-test":
        self_test()
    elif a.stage == "render":
        render(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
