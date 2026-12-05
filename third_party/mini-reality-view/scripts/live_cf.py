"""Live track: CAUSAL frame-wise generation with OUR VACE branch (council/PLAN-realook-live.md, Step 2(b) + Neon review).

Backbone: Causal Forcing++ frame-wise 2-step (zhuhz22/Causal-Forcing causal-forcing++/framewise-2step.pt, Apache-2.0,
pinned revision CF_REV, EMA generator as upstream `--use_ema`). Its 30 base blocks replace every NON-VACE parameter of
Wan2.1-VACE-1.3B (snapshot ec4d2cb) after the same base-block parity check as live_step1 (names, shapes, relative
weight distance T2V vs VACE base vs CF++); OUR VACE branch + r16 LoRA (runs/realook/fit-warm3e5/checkpoint-03000.pt)
are kept bit for bit (fingerprint checked). Zero text, VACE scale 1.3, 832x480 (CF++'s native size, 60 x 104 latents),
our ego sprite composited into the control and marked KEEP exactly as scripts/live_egoctl.py.

Generation (mrv/wan_causal_vace.py): one latent plane per chunk = frame 0, then 4 frames per chunk.
  - sampler: CF++ upstream (pipeline/causal_inference.py, configs/causal_forcing_dmd_framewise_2step.yaml): warped
    timesteps of FlowMatchScheduler(shift 5, sigma_min 0, extra_one_step).set_timesteps(1000); chunk 0 uses the
    first-chunk list [1000, 750, 500, 250] -> [1000, 937.5, 833.3, 625.0], every later chunk [1000, 500] ->
    [1000, 833.3]; x0 = x_t - sigma v (float64), re-noise x0 to the next timestep; output = last x0. After the chunk is
    decoded, its x0 is run once more at t = 0 (context_noise 0) and that forward's K/V are committed to the cache.
  - K/V cache over every self-attention (30 base + 15 VACE blocks): 1-plane attention sink + sliding window of the
    latest WINDOW planes, rotary positions within the cache (see mrv/wan_causal_vace.py).
  - noise: chunk k's starting noise and re-noise draws come from CPU generators seeded by (noise id, k, step), so a
    chunk's draws never depend on the drive length or on later chunks.
Control (one flag, --control):
  held      chunk k may use only the control of its FIRST tick (4k-3; tick 0 for chunk 0), repeated over its 4 frames.
            Emitted at that tick: display lag = compute time; geometry refreshes 2.5x/s.
  buffered  chunk k uses its 4 real ticks 4k-3 .. 4k; emitted once tick 4k has arrived (+300 ms lag, 10 Hz control).
VACE context per chunk (rebuilt causally; diffusers' prepare_masks resamples 17 -> 5 mask slots with nearest-exact and so
reads a FUTURE frame for every slot): keep stream = the chunk's frames (holes zeroed) through the Wan VAE encoder with
its own streaming causal cache; edit stream = the all-zero video of keep conditioning, precomputed (its streaming
latents reach a fixed point after a few chunks; checked bit for bit, else it is encoded per chunk); mask = the 8x8-folded
hole mask of the chunk's LATEST usable frame. Decoding uses a third streaming cache (the Wan VAE decoder is causal).
The streamed keep latents and decoded frames equal the full-clip encode / decode (self-test).

Stages (slurm/realook_cf.sh):
  verify       login node: sha256 of the downloaded checkpoint vs the HF LFS oid -> runs/realook/live_cf/cf_verified.json
  run          GPU job: load + parity + swap, then --stages (default causality,timing,render,report)
  report       rebuild compare/ from saved arms
  self-test    CPU, tiny models and synthetic drives
Outputs (--root): parity.json, causality.json, timing.json, arms/<arm>/<scene>.pt, compare/ (side-by-side MP4s, stills,
summary.json / summary.md).
"""
import argparse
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

import live_egoctl as E  # noqa: E402  (same code dir on mlp: scripts_cf/)
import live_step1 as L  # noqa: E402
try:  # the deploy copy in scripts_cf/ first (mlp), else the package module
    import wan_causal_vace as CV  # noqa: E402
except ImportError:
    from mrv import wan_causal_vace as CV  # noqa: E402
CausalVACE = CV.CausalVACE

RUN = Path("runs/realook")
DEFAULT_ROOT = RUN / "live_cf"
CF_RECORD = RUN / "live_cf/cf_verified.json"
CF_REPO = "zhuhz22/Causal-Forcing"
CF_FILE = "causal-forcing++/framewise-2step.pt"
CF_REV = "2f8eb8bb6eeb1238da9d13e5420d342a74d634a6"
CF_SHA256 = "8f899a016dffb9539788fac82c6200e43ef6e23b6e61ec6b885bb507a760ce42"  # HF LFS oid
CF_KEY = "generator_ema"   # upstream README runs the frame-wise 2-step model with --use_ema
CF_LICENSE = "Apache-2.0 (HF card metadata + thu-ml/Causal-Forcing LICENSE); base Wan2.1-T2V-1.3B Apache-2.0"
CF_SHIFT = 5.0
FIRST_STEPS = (1000, 750, 500, 250)
STEPS = (1000, 500)
SINK, WINDOW, ROPE = 1, 8, "cache"
SCALE = E.SCALE            # 1.3, as the bidirectional ego-control renderer
WH = E.WH                  # 832 x 480: CF++ native (60 x 104 latents)
SCENES = E.SCENES          # scene-0234, scene-0043
BIDIR = RUN / "live_step1_egoctl/arms"
BIDIR_ARMS = {0: "c_cv3_zeros_s13_egoctl", 1: "c_cv3_zeros_s13_egoctl_n1"}
RENDER_VERSION = 1
ARMS = {
    "cf2_buffered_n0": dict(control="buffered", noise=0, label="CF++ causal 2-step, BUFFERED control, noise 0"),
    "cf2_buffered_n1": dict(control="buffered", noise=1, label="CF++ causal 2-step, BUFFERED control, noise 1"),
    "cf2_held_n0": dict(control="held", noise=0, label="CF++ causal 2-step, HELD control, noise 0"),
}
PALINDROME = "cf2_buffered_n0_palindrome"
CAUSALITY_TICKS = 25                     # chunks 0..6
CAUSALITY_CUTS = (1, 13, 14, 15, 16)     # startup + every phase of the 4-frame cycle (chunk 4 = ticks 13..16)
STAGES = ("causality", "timing", "render", "report")
ZERO_TABLE = 64   # edit-stream latents precomputed at startup (a drive here is <= 50 chunks; extended on demand)


# --------------------------------------------------------------------------------------------------------- schedule
def cf_table():
    """CF++ FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True).set_timesteps(1000, training=True)"""
    sigmas = torch.linspace(1.0, 0.0, 1000 + 1)[:-1]
    sigmas = CF_SHIFT * sigmas / (1 + (CF_SHIFT - 1) * sigmas)
    return sigmas, sigmas * 1000


def warp(steps):
    """upstream warp_denoising_step: timesteps (+ a final 0)[1000 - t]"""
    _, timesteps = cf_table()
    table = torch.cat((timesteps, torch.zeros(1)))
    return [float(table[1000 - int(t)]) for t in steps]


def sigma_of(t):
    sigmas, timesteps = cf_table()
    return float(sigmas[torch.argmin((timesteps - float(t)).abs())])


def chunk_ticks(k):
    return [0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))


def n_chunks(n_ticks):
    return 1 + -(-(n_ticks - 1) // 4)


def cutoff_tick(k, control):
    """the latest tick chunk k may read = its emission time"""
    ticks = chunk_ticks(k)
    return ticks[0] if control == "held" else ticks[-1]


def noise_seed(noise_id, k):
    return noise_id * 1_000_003 + k


def renoise_seed(noise_id, k, step):
    return 2**31 + 8 * noise_seed(noise_id, k) + 1 + step


# --------------------------------------------------------------------------------------------------------- VAE
class StreamVAE:
    """Wan VAE encoder / decoder with persistent causal caches (diffusers AutoencoderKLWan._encode / _decode, split per
    chunk): frame 0 first, then 4 frames per encoder call; one latent per decoder call."""

    def __init__(s, vae, device):
        if getattr(vae.config, "patch_size", None) is not None or getattr(vae, "use_tiling", False):
            raise ValueError("StreamVAE needs the plain Wan2.1 VAE (no patchify, no tiling)")
        from mrv.wan_cond import vae_stats

        s.vae, s.device = vae, device
        s.dtype = vae.post_quant_conv.weight.dtype
        s.mean, s.std = vae_stats(vae, device)
        s.inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        s.reset()

    def reset(s):
        s.enc = {}   # stream -> (encoder cache, chunks encoded)
        s.dec, s.dec_n = [None] * s.vae._cached_conv_counts["decoder"], 0

    @torch.no_grad()
    def encode(s, stream, x, caches=None):
        """x [1, 3, F, H, W] in [-1, 1] (vae dtype): F = 1 on a stream's first call, 4 after -> normalised latent
        [1, 16, 1, h, w] exactly as WanVACEPipeline.prepare_video_latents (posterior mode, (z - mean) * 1/std).
        caches: a dict holding the stream's cache instead of this object's (survives reset())."""
        caches = s.enc if caches is None else caches
        cache, n = caches.get(stream, ([None] * s.vae._cached_conv_counts["encoder"], 0))
        if x.shape[2] != (1 if n == 0 else 4):
            raise ValueError(f"stream {stream}: chunk {n} needs {1 if n == 0 else 4} frames, got {x.shape[2]}")
        out = s.vae.encoder(x.to(s.dtype), feat_cache=cache, feat_idx=[0])
        caches[stream] = (cache, n + 1)
        mu = s.vae.quant_conv(out)[:, :16]
        return ((mu.float() - s.mean) * s.inv_std).to(s.dtype)

    @torch.no_grad()
    def decode(s, z):
        """normalised latent [1, 16, 1, h, w] -> RGB [1, 3, F, H, W] in [-1, 1] (F = 1 first, then 4)"""
        x = s.vae.post_quant_conv((z.float() * s.std + s.mean).to(s.dtype))
        out = s.vae.decoder(x, feat_cache=s.dec, feat_idx=[0], first_chunk=s.dec_n == 0)
        s.dec_n += 1
        return out.clamp(-1, 1).float()


def to_uint8(rgb):
    """[1, 3, F, H, W] in [-1, 1] -> [F, H, W, 3] uint8 (live_step1.decode_rgb's rounding)"""
    return rgb[0].permute(1, 2, 3, 0).add(1).mul(127.5).round().byte().cpu().numpy()


def fold_mask(hole):
    """[H, W] float (1 = hole / edit) -> [64, 1, H/8, W/8], diffusers prepare_masks' 8x8 fold for one frame"""
    h, w = hole.shape[0] // 8, hole.shape[1] // 8
    return hole.view(h, 8, w, 8).permute(1, 3, 0, 2).reshape(64, 1, h, w)


class ControlPacker:
    """per-chunk VACE context [1, 96, 1, h, w]: keep stream (streaming encoder), edit stream (the all-zero video of keep
    conditioning: its streaming latents depend only on the chunk index, so they are a table built once and extended on
    demand, never encoded inside a chunk), mask of the chunk's latest usable frame"""

    def __init__(s, vs, wh):
        s.vs, s.wh = vs, wh
        s.zero, s.zero_caches, s.zero_fixed_point = [], {}, None

    @torch.no_grad()
    def zero_latent(s, k):
        w, h = s.wh
        while len(s.zero) <= k and s.zero_fixed_point is None:
            frames = 1 if not s.zero else 4
            s.zero.append(s.vs.encode("zero", torch.zeros((1, 3, frames, h, w), device=s.vs.device, dtype=s.vs.dtype),
                                      s.zero_caches))
            if len(s.zero) >= 3 and torch.equal(s.zero[-1], s.zero[-2]):
                s.zero_fixed_point = len(s.zero) - 2
        return s.zero[min(k, len(s.zero) - 1)]

    def precompute_zero(s, chunks):
        s.zero_latent(chunks - 1)
        return {"chunks": len(s.zero), "fixed_point": s.zero_fixed_point}

    @torch.no_grad()
    def pack(s, k, rgb, coverage):
        """rgb [F, H, W, 3] uint8, coverage [F, H, W] bool (True = splat seen = KEEP); F = 1 for chunk 0, else 4"""
        device = s.vs.device
        video = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(3, 0, 1, 2)[None].float()
        video = video.div_(127.5).sub_(1)
        hole = torch.from_numpy(np.ascontiguousarray(~coverage)).to(device)[None, None]
        video.masked_fill_(hole, 0)
        m = hole.to(s.vs.dtype)
        keep = s.vs.encode("keep", video.to(s.vs.dtype) * (1 - m))
        edit = s.zero_latent(k)
        mask = fold_mask(hole[0, 0, -1].float()).to(keep)[None]
        return torch.cat((keep, edit, mask), dim=1)


# --------------------------------------------------------------------------------------------------------- generator
class LiveCF:
    """frame-wise causal renderer: run(feed) emits each chunk's frames as soon as its control cutoff tick is known"""

    def __init__(s, model, vae, text, device, scale=SCALE, sink=SINK, window=WINDOW, rope=ROPE, wh=WH,
                 first_steps=FIRST_STEPS, steps=STEPS):
        s.model, s.device, s.text, s.wh = model, device, text, wh
        s.dtype = model.patch_embedding.weight.dtype   # NOT next(parameters()): some are kept in fp32
        s.cv = CausalVACE(model, sink, window, rope)
        s.vs = StreamVAE(vae, device)
        s.packer = ControlPacker(s.vs, wh)
        s.scales = torch.full((len(model.config.vace_layers),), float(scale), dtype=s.dtype, device=device)
        s.first, s.later = warp(first_steps), warp(steps)
        s.config = dict(sink=sink, window=window, rope=rope, scale=scale, first_steps=list(first_steps),
                        steps=list(steps), first_timesteps=s.first, timesteps=s.later, shift=CF_SHIFT,
                        context_noise=0)

    def reset(s):
        s.cv.reset()
        s.vs.reset()

    def forward_kwargs(s, x, t, ctx):
        return dict(hidden_states=x, timestep=torch.tensor([float(t)], dtype=torch.float32, device=s.device),
                    encoder_hidden_states=s.text, control_hidden_states=ctx, control_hidden_states_scale=s.scales)

    def _forward(s, x, t, ctx, commit=False):
        kwargs = s.forward_kwargs(x, t, ctx)
        return s.cv.commit(**kwargs) if commit else s.cv.step(**kwargs)

    @torch.no_grad()
    def run(s, rgb, coverage, n_ticks, control, noise_id, *, timer=None, on_chunk=None, leak=False):
        """rgb [>= n_ticks, H, W, 3], coverage [>= n_ticks, H, W]. Chunk k reads ticks <= cutoff_tick(k) only (padded
        past the drive's end with its last tick). leak=True (self-test only) reads the NEXT chunk's ticks instead.
        -> frames [n_ticks, H, W, 3] uint8, latents [n_chunks] (CPU), per-chunk timing rows"""
        if control not in ("held", "buffered"):
            raise ValueError(control)
        s.reset()
        h, w = s.wh[1] // 8, s.wh[0] // 8
        frames = np.zeros((n_ticks, s.wh[1], s.wh[0], 3), np.uint8)
        latents, rows = [], []
        for k in range(n_chunks(n_ticks)):
            if L.STOP:
                return None
            ticks = chunk_ticks(k)
            src = chunk_ticks(k + 1) if leak and k else ticks
            src = [min(t, n_ticks - 1) for t in src]
            if control == "held":
                src = [src[0]] * len(src)
            mark = timer() if timer else None
            ctx = s.packer.pack(k, rgb[src], coverage[src])
            t_ctrl = timer() if timer else None
            x = torch.randn((1, 16, 1, h, w), generator=torch.Generator().manual_seed(noise_seed(noise_id, k)))
            x = x.to(s.device, s.dtype)
            schedule = s.first if k == 0 else s.later
            x0 = None
            for i, t in enumerate(schedule):
                v = s._forward(x, t, ctx)
                x0 = (x.double() - sigma_of(t) * v.double()).to(v.dtype)
                if i + 1 < len(schedule):
                    nxt = sigma_of(schedule[i + 1])
                    eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(renoise_seed(noise_id, k, i)))
                    eps = eps.to(s.device, x0.dtype)
                    x = ((1 - nxt) * x0.float() + nxt * eps.float()).to(eps.dtype)
            t_denoise = timer() if timer else None
            out = to_uint8(s.vs.decode(x0))
            t_decode = timer() if timer else None
            s._forward(x0, 0.0, ctx, commit=True)
            t_commit = timer() if timer else None
            keep = [i for i, t in enumerate(ticks) if t < n_ticks]
            frames[[ticks[i] for i in keep]] = out[keep]
            latents.append(x0.float().cpu())
            if timer:
                rows.append(dict(chunk=k, frames=len(ticks), steps=len(schedule), cached_planes_after=len(
                    s.cv.cached_positions()), control_ms=1e3 * (t_ctrl - mark), denoise_ms=1e3 * (t_denoise - t_ctrl),
                    decode_ms=1e3 * (t_decode - t_denoise), commit_ms=1e3 * (t_commit - t_decode)))
            if on_chunk:
                on_chunk(k, ctx)
        return frames, latents, rows


def gpu_timer():
    def mark():
        L.sync()
        return perf_counter()
    return mark


# --------------------------------------------------------------------------------------------------------- causality
def causality_test(live, rgb, cov, other_rgb, other_cov, n_ticks, cuts=CAUSALITY_CUTS, modes=("held", "buffered"),
                   noise_id=0, leak=False):
    """Fixed noise; the control RGB AND masks of every tick >= T are replaced by another drive's. Every chunk whose
    cutoff tick is < T (= emitted before T) must give bit-identical contexts, latents and frames."""
    rgb, cov, other_rgb, other_cov = rgb[:n_ticks], cov[:n_ticks], other_rgb[:n_ticks], other_cov[:n_ticks]
    if len(rgb) < n_ticks or len(other_rgb) < n_ticks or not all(0 < c < n_ticks for c in cuts):
        raise ValueError(f"causality test: cuts {cuts} must fall inside both {n_ticks}-tick drives")
    result = {"n_ticks": n_ticks, "cuts": list(cuts), "modes": {}, "noise_id": noise_id}
    passed = True
    for mode in modes:
        ctx_base = {}
        base_frames, base_lat, _ = live.run(rgb, cov, n_ticks, mode, noise_id, leak=leak,
                                            on_chunk=lambda k, c: ctx_base.__setitem__(k, c.float().cpu()))
        rows = []
        for cut in cuts:
            prgb, pcov = rgb.copy(), cov.copy()
            prgb[cut:], pcov[cut:] = other_rgb[cut:], other_cov[cut:]
            ctx = {}
            frames, lat, _ = live.run(prgb, pcov, n_ticks, mode, noise_id, leak=leak,
                                      on_chunk=lambda k, c: ctx.__setitem__(k, c.float().cpu()))
            before = [k for k in range(len(lat)) if cutoff_tick(k, mode) < cut]
            after = [k for k in range(len(lat)) if k not in before]
            pre_ticks = [t for k in before for t in chunk_ticks(k) if t < n_ticks]
            same = all(torch.equal(ctx[k], ctx_base[k]) and torch.equal(lat[k], base_lat[k]) for k in before) and \
                np.array_equal(frames[pre_ticks], base_frames[pre_ticks])
            earlier = np.array_equal(frames[:cut], base_frames[:cut])
            changed = [k for k in after if not torch.equal(lat[k], base_lat[k])]
            first_changed = min(changed) if changed else None
            row = {"cut_tick": cut, "phase_in_chunk": (cut - 1) % 4 if cut else None,
                   "chunks_emitted_before_cut": before, "pre_cut_bit_identical": bool(same),
                   "frames_with_tick_before_cut_identical": bool(earlier),
                   "first_changed_chunk": first_changed,
                   "perturbation_had_effect": bool(changed),
                   "mask_pixels_changed_after_cut": float((pcov[cut:] != cov[cut:]).mean()),
                   "max_abs_frame_diff_after": int(np.abs(frames.astype(np.int16) - base_frames).max())}
            ok = same and bool(changed) and (first_changed is None or first_changed == (after[0] if after else None))
            row["pass"] = bool(ok)
            passed &= ok
            rows.append(row)
            print(f"CAUSALITY {mode} cut t{cut}: pre-cut identical {same}, ticks<cut identical {earlier}, first changed "
                  f"chunk {first_changed}, PASS {ok}", flush=True)
        result["modes"][mode] = rows
    result["pass"] = bool(passed)
    return result


# --------------------------------------------------------------------------------------------------------- checkpoint
def cf_path():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(CF_REPO, CF_FILE, revision=CF_REV, local_files_only=True))


def verify_cf(path=None):
    path = Path(path or cf_path())
    digest = L.sha256_file(path)
    if digest != CF_SHA256:
        raise SystemExit(f"{path}: sha256 {digest} != {CF_SHA256}")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    keys = sorted(payload)
    state = payload[CF_KEY]
    record = {"repo": CF_REPO, "file": CF_FILE, "revision": CF_REV, "sha256": digest, "licence": CF_LICENSE,
              "payload_keys": keys, "generator_key": CF_KEY, "tensors": len(state),
              "dtypes": sorted({str(t.dtype) for t in state.values()}), "sample_keys": sorted(state)[:4],
              **L.file_stamp(path)}
    L.atomic_json(record, CF_RECORD)
    print(f"CF_VERIFIED {json.dumps(record)}", flush=True)


def _check_record(path):
    record = json.loads(CF_RECORD.read_text()) if CF_RECORD.exists() else None
    if not record or record.get("sha256") != CF_SHA256 or \
            {k: record.get(k) for k in ("realpath", "size", "mtime_ns")} != L.file_stamp(path):
        raise ValueError(f"{path} not verified (or changed): run `bash slurm/realook_cf.sh verify` on the login node")


def load_cf(path):
    _check_record(path)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or CF_KEY not in payload:
        raise ValueError(f"{path}: no {CF_KEY} in {list(payload)[:5]}")
    return payload[CF_KEY], sorted(payload)


def swap_to_cf(model, device, root, path_fn=None, loader=None):
    """base-block parity (T2V vs VACE base vs CF++) then the swap; the VACE branch + LoRA must not change"""
    base = L.base_parameters(model)
    vace_base = {k: p.detach().to("cpu", copy=True) for k, p in base.items()}
    t0 = perf_counter()
    state, payload_keys = (loader or load_cf)((path_fn or cf_path)())
    converted = L.convert_wan_state(state)
    L.check_swap_names(base, converted)
    parity = L.parity_report(model, vace_base, converted, device)
    parity = {k.replace("causvid", "cf"): v for k, v in parity.items()}
    before = L.vace_fingerprint(model)
    L.swap_backbone(model, converted)
    if L.vace_fingerprint(model) != before:
        raise RuntimeError("the backbone swap changed the VACE branch")
    swapped = all(torch.equal(p.detach().cpu(), converted[n].to(p.dtype)) for n, p in L.base_parameters(model).items())
    parity.update(cf_payload_keys=payload_keys, cf_generator_key=CF_KEY, cf_load_seconds=perf_counter() - t0,
                  cf_generator_dtypes=sorted({str(t.dtype) for t in converted.values()}), base_swapped_exactly=swapped,
                  vace_branch_unchanged=True, cf_licence=CF_LICENSE,
                  cf={"repo": CF_REPO, "file": CF_FILE, "revision": CF_REV, "sha256": CF_SHA256})
    L.atomic_json(parity, root / "parity.json")
    print(f"SWAPPED backbone -> CF++ framewise-2step ({CF_KEY}); exact {swapped}", flush=True)
    return parity


# --------------------------------------------------------------------------------------------------------- stages
def code_hashes():
    import mrv.wan_causal

    out = E.code_hashes()
    out |= {"live_cf.py": L.sha256_file(Path(__file__)),
            "wan_causal_vace.py": L.sha256_file(Path(CV.__file__)),
            "wan_causal.py": L.sha256_file(Path(mrv.wan_causal.__file__))}
    return out


def arm_identity(name, shared, control):
    spec = {k: v for k, v in ARMS[name].items() if k != "label"}
    return {"render_version": RENDER_VERSION, "arm": name, "spec": spec, "live": shared["live"], "control": control,
            "checkpoint_sha256": shared["checkpoint_sha256"], "cf_sha256": CF_SHA256, "cf_key": CF_KEY,
            "revision": L.REV, "dtype": shared["dtype"], "sprite": shared["sprite"], "code": shared["code"],
            "keep_rule": shared["keep_rule"], "text": "zeros", "render_wh": list(WH)}


def stage_causality(live, drives, root):
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    a, b = drives[SCENES[0]], drives[SCENES[1]]
    rgb, cov = a["variants"][True]
    orgb, ocov = b["variants"][True]
    n = min(CAUSALITY_TICKS, len(rgb), len(orgb))
    t0 = perf_counter()
    result = causality_test(live, rgb, cov, orgb, ocov, n, cuts=CAUSALITY_CUTS)
    result.update(drive=SCENES[0], perturbation=f"ticks >= cut replaced by {SCENES[1]} (control RGB and masks, ego KEEP)",
                  gpu=L.gpu_label(live.device), seconds=perf_counter() - t0, live=live.config)
    L.atomic_json(result, root / "causality.json")
    torch.backends.cudnn.deterministic = False
    print(f"CAUSALITY_{'PASS' if result['pass'] else 'FAIL'}", flush=True)
    return result


def latency_summary(rows, sink, window):
    """per-chunk stage times -> the live numbers (ms); steady = chunks after the cache is full"""
    later = [r for r in rows if r["chunk"] >= 1]
    steady = [r for r in later if r["chunk"] > sink + window] or later
    out = {}
    for name, sel in (("all_after_first", later), ("steady_window_full", steady)):
        compute = [r["control_ms"] + r["denoise_ms"] + r["decode_ms"] for r in sel]
        total = [c + r["commit_ms"] for c, r in zip(compute, sel)]
        out[name] = {k: L.summarize([r[k] for r in sel]) for k in ("control_ms", "denoise_ms", "decode_ms", "commit_ms")}
        out[name]["chunk_to_display_ms"] = L.summarize(compute)
        out[name]["chunk_total_ms"] = L.summarize(total)
        out[name]["per_fresh_frame_ms"] = L.summarize([t / 4 for t in total])
        out[name]["denoise_forward_ms"] = L.summarize([r["denoise_ms"] / r["steps"] for r in sel])
        med = float(np.median(total))
        p95 = float(np.percentile(total, 95))
        out[name]["fresh_fps_sustained_median"] = 4000.0 / med
        out[name]["fresh_fps_sustained_p95"] = 4000.0 / p95
        c50, c95 = float(np.median(compute)), float(np.percentile(compute, 95))
        out[name]["control_to_display_ms"] = {
            "held": {"display_lag_p50": c50, "display_lag_p95": c95,
                     "newest_control_age_at_display_max_p50": c50 + 300.0},
            "buffered": {"display_lag_p50": c50 + 300.0, "display_lag_p95": c95 + 300.0}}
        out[name]["ten_fps_reachable"] = bool(p95 <= 400.0)
    return out


def stage_timing(live, drives, root, cold_first=None):
    torch.backends.cudnn.benchmark = False
    rgb, cov = drives[SCENES[0]]["variants"][True]
    timer = gpu_timer()
    print("TIMING warmup", flush=True)
    live.run(rgb, cov, min(49, len(rgb)), "buffered", 0)
    result = {"gpu": L.gpu_label(live.device), "torch": torch.__version__, "dtype": str(live.dtype),
              "render_wh": list(WH), "latent_hw": [WH[1] // 8, WH[0] // 8], "tokens_per_plane": WH[1] * WH[0] // 256,
              "live": live.config, "scope": "VACE control encode + causal denoise (KV cache) + streaming decode; the splat "
              "front end is excluded", "drive": SCENES[0], "modes": {}, "cold_first_chunk": cold_first}
    if L.on_gpu():
        torch.cuda.reset_peak_memory_stats(live.device)
    for mode in ("buffered", "held"):
        _, _, rows = live.run(rgb, cov, len(rgb), mode, 0, timer=timer)
        first = rows[0]
        result["modes"][mode] = {
            "chunks": len(rows),
            "first_frame_latency_ms_warm": first["control_ms"] + first["denoise_ms"] + first["decode_ms"],
            "first_chunk": first,
            "summary": latency_summary(rows, live.cv.state.sink, live.cv.state.window),
            "rows": rows}
        s = result["modes"][mode]["summary"]["steady_window_full"]
        print(f"TIMING {mode}: chunk total median {s['chunk_total_ms']['median']:.0f} ms (p95 "
              f"{s['chunk_total_ms']['p95']:.0f}) -> {s['fresh_fps_sustained_median']:.1f} fresh fps; control "
              f"{s['control_ms']['median']:.0f}, denoise {s['denoise_ms']['median']:.0f}, decode "
              f"{s['decode_ms']['median']:.0f}, commit {s['commit_ms']['median']:.0f} ms", flush=True)
    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated(live.device) / 2**30 if L.on_gpu() else None
    result["peak_reserved_gib"] = torch.cuda.max_memory_reserved(live.device) / 2**30 if L.on_gpu() else None
    L.atomic_json(result, root / "timing.json")
    return result


def stage_render(live, drives, root, shared):
    timing = {}
    for scene, drive in drives.items():
        rgb, cov = drive["variants"][True]
        for name, spec in ARMS.items():
            path = root / "arms" / name / f"{scene}.pt"
            identity = arm_identity(name, shared, drive["source"])
            if L.reusable(path, identity):
                continue
            t0 = perf_counter()
            out = live.run(rgb, cov, len(rgb), spec["control"], spec["noise"])
            if out is None:
                raise SystemExit("STOPPED before finishing: rerun to resume (finished arms are reused)")
            frames, _, _ = out
            seconds = perf_counter() - t0
            rendered = drive["selected"].copy()
            frames[~rendered] = 0
            L.atomic_torch_save(drive["raw"] | {
                "rgb": torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous(), "rendered": torch.from_numpy(rendered),
                "crop_top": 0, "render_wh": list(WH), "identity": identity, "label": spec["label"],
                "method": f"live-cf-{name}"}, path)
            timing.setdefault(name, {})[scene] = {"seconds": seconds, "ticks": len(rgb),
                                                  "ms_per_frame": 1e3 * seconds / len(rgb)}
            print(f"ARM {name} {scene}: {len(rgb)} frames in {seconds:.1f}s", flush=True)
    # drift: one continuous rollout over the first drive forward then backward (a palindrome): output i and output
    # 2n-1-i have the SAME control, separated by 2n-1-2i ticks of generation and cache eviction
    scene = SCENES[0]
    drive = drives[scene]
    rgb, cov = drive["variants"][True]
    path = root / "arms" / PALINDROME / f"{scene}.pt"
    identity = arm_identity("cf2_buffered_n0", shared, drive["source"]) | {"arm": PALINDROME, "palindrome": True}
    if not L.reusable(path, identity):
        t0 = perf_counter()
        out = live.run(np.concatenate([rgb, rgb[::-1]]), np.concatenate([cov, cov[::-1]]), 2 * len(rgb), "buffered", 0)
        if out is None:
            raise SystemExit("STOPPED before finishing: rerun to resume (finished arms are reused)")
        rendered = np.concatenate([drive["selected"], drive["selected"][::-1]])
        frames = out[0]
        frames[~rendered] = 0
        L.atomic_torch_save({"ticks": torch.cat([drive["raw"]["ticks"], drive["raw"]["ticks"].flip(0)]),
                             "rgb": torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous(),
                             "rendered": torch.from_numpy(rendered), "render_wh": list(WH), "identity": identity,
                             "label": "CF++ causal 2-step, buffered, noise 0: drive forward then backward",
                             "method": f"live-cf-{PALINDROME}"}, path)
        timing.setdefault(PALINDROME, {})[scene] = {"seconds": perf_counter() - t0, "ticks": 2 * len(rgb)}
        print(f"ARM {PALINDROME} {scene}: {2 * len(rgb)} frames in {perf_counter() - t0:.1f}s", flush=True)
    if timing:
        L.atomic_json(timing, root / "render_timing.json")


# --------------------------------------------------------------------------------------------------------- report
def thirds(selected):
    idx = np.flatnonzero(selected)
    return {name: part for name, part in zip(("early", "middle", "late"), np.array_split(idx, 3))}


def drift_metrics(frames, selected, control, covered):
    """per third of the drive: covered-pixel MAE vs the control (adherence), frame-to-frame change (flicker), mean
    brightness and saturation (drift shows as colour/brightness creep)"""
    out = {}
    for name, idx in thirds(selected).items():
        f = frames[idx].astype(np.float32)
        m = covered[idx]
        mae = float(np.abs(f - control[idx])[m].mean()) if m.any() else None
        pairs = [i for i in idx if i + 1 < len(selected) and selected[i + 1]]
        change = float(np.mean([np.abs(frames[i + 1].astype(np.float32) - frames[i]).mean() for i in pairs])) \
            if pairs else None
        mx, mn = f.max(-1), f.min(-1)
        out[name] = {"covered_mae": mae, "frame_change": change, "brightness": float(f.mean()),
                     "saturation": float(((mx - mn) / np.maximum(mx, 1)).mean())}
    return out


def stage_report(root, detect=None, detector_name=None):
    from PIL import Image

    compare = root / "compare"
    compare.mkdir(parents=True, exist_ok=True)
    sprite = E.load_sprite()
    keep = E.sprite_keep(sprite)
    region = E.region_mask(WH[1], WH[0])
    if detect is None and detector_name is None:
        detect, detector_name = E.load_detector(torch.device(L.DEVICE))
    summary = {"detector": detector_name, "arms": {}, "notes": [
        "invented_cars: COCO car/bus/truck boxes (score >= 0.5) centred in the ego region with >= 40% of the box in the "
        "splat hole outside our sprite (live_egoctl rule 'outside_sprite'); heuristic, check the flagged stills",
        "covered_mae: |output - control| on pixels the splats cover (outside our sprite), 0-255: control adherence",
        "frame_change: mean |frame t+1 - t| (0-255): flicker; brightness / saturation per third: drift",
        f"CF++ licence: {CF_LICENSE}; the bidirectional reference (CausVid) is CC BY-NC-SA 4.0"]}
    for p in ("causality.json", "timing.json", "parity.json"):
        if (root / p).exists():
            summary[p.split(".")[0]] = json.loads((root / p).read_text())
    if "timing" in summary:
        for mode in summary["timing"]["modes"].values():
            mode.pop("rows", None)
    for scene in SCENES:
        drive = E.drive_inputs(scene, sprite)
        raw, selected, ticks = drive["raw"], drive["selected"], drive["raw"]["ticks"].numpy()
        rgb, coverage = drive["variants"][False]
        ego_rgb, ego_cov = drive["variants"][True]
        outside = ~coverage & ~keep[None]
        covered = coverage & ~keep[None]
        outputs = {}
        for name, spec in ARMS.items():
            path = root / "arms" / name / f"{scene}.pt"
            if path.exists():
                outputs[name] = (spec["label"], path)
        for noise, name in BIDIR_ARMS.items():
            path = BIDIR / name / f"{scene}.pt"
            if path.exists():
                outputs[f"bidir_{name}"] = (f"BIDIRECTIONAL CausVid 3-step (17-frame lookahead), noise {noise}", path)
        frames = {}
        for key, (label, path) in outputs.items():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if not torch.equal(saved["ticks"], raw["ticks"]):
                raise ValueError(f"{path}: tick timeline differs from the control")
            frames[key] = saved["rgb"].permute(0, 2, 3, 1).numpy()
            m = L.frame_metrics(saved["rgb"], None, selected, torch.from_numpy(rgb).permute(0, 3, 1, 2),
                                torch.from_numpy(covered))
            m["thirds"] = drift_metrics(frames[key], selected, rgb, covered)
            if detect is not None:
                m |= E.count_arm(detect, frames[key], ticks, selected, ~ego_cov, outside, region)
            row = summary["arms"].setdefault(key, {"label": label, "drives": {}})
            row["drives"][scene] = m
            print(f"ARM {key} {scene} " + " ".join(f"{k}={v:.2f}" for k, v in m.items() if isinstance(v, float)),
                  flush=True)
        # side by side: row 1 control | bidir n0 | causal buffered n0 ; row 2 causal held n0 | bidir n1 | causal buf n1
        shown = np.where(ego_cov[..., None], ego_rgb, 0)
        layout = [("control as fed: splats + OUR CAR (keep), holes black", shown),
                  ("BIDIRECTIONAL CausVid 3-step, noise 0 (offline, 17-frame windows)",
                   frames.get(f"bidir_{BIDIR_ARMS[0]}")),
                  ("CAUSAL CF++ 2-step, buffered control, noise 0", frames.get("cf2_buffered_n0")),
                  ("CAUSAL CF++ 2-step, HELD control, noise 0", frames.get("cf2_held_n0")),
                  ("BIDIRECTIONAL CausVid 3-step, noise 1", frames.get(f"bidir_{BIDIR_ARMS[1]}")),
                  ("CAUSAL CF++ 2-step, buffered control, noise 1", frames.get("cf2_buffered_n1"))]

        def sheet(i, j, boxes=None):
            tiles = []
            for label, f in layout:
                frame = np.zeros((WH[1], WH[0], 3), np.uint8) if f is None else f[j]
                if boxes is not None and label in boxes:
                    frame = E.draw_boxes(frame, boxes[label])
                tiles.append(L.tile(frame, label))
            return L.grid(tiles, 3, f"{scene} t{int(ticks[i]):04d} | causal frame-wise CF++ 2-step + our VACE "
                                    f"(sink {SINK}, window {WINDOW}) vs bidirectional CausVid | zero text, VACE x{SCALE}, "
                                    f"{WH[0]}x{WH[1]}, our car KEEP")

        L.write_mp4((sheet(i, j) for i, j in L.held_indices(selected)), compare / f"{scene}_side_by_side.mp4")
        for part, idx in thirds(selected).items():
            i = int(idx[len(idx) // 2])
            sheet(i, i).convert("RGB").save(compare / f"{scene}_{part}_t{int(ticks[i]):04d}.jpg", quality=90)
        # each causal arm alone at full size (the main video to watch)
        if "cf2_buffered_n0" in frames:
            f = frames["cf2_buffered_n0"]
            L.write_mp4((Image.fromarray(f[j]) for _, j in L.held_indices(selected)),
                        compare / f"{scene}_cf2_buffered_n0.mp4")
        if detect is not None:
            for key in frames:
                flags = summary["arms"][key]["drives"][scene]["flagged"]["outside_sprite"]
                if flags and key in ("cf2_buffered_n0", "cf2_buffered_n1", "cf2_held_n0"):
                    tick = max(flags, key=lambda t: len(flags[t]))
                    i = int(np.flatnonzero(ticks == tick)[0])
                    sheet(i, i, {ARMS[key]["label"].replace("CF++ causal 2-step, ", "CAUSAL CF++ 2-step, ")
                                 .replace("BUFFERED", "buffered"): flags[tick]}).convert("RGB").save(
                        compare / f"{scene}_flagged_{key}_t{tick:04d}.jpg", quality=88)
    summary["palindrome"] = palindrome_report(root, compare, summary)
    L.atomic_json(summary, compare / "summary.json")
    lines = [f"# Causal CF++ 2-step + our VACE vs bidirectional CausVid ({WH[0]}x{WH[1]}, ego KEEP)", "",
             f"Detector: {detector_name}", "",
             "| arm | drive | frames | invented cars (frames) | covered MAE | frame change | early/mid/late covered MAE "
             "| early/mid/late change | early/mid/late saturation |", "|---|---|---|---|---|---|---|---|---|"]

    def fmt(values):
        return " / ".join("-" if v is None else f"{v:.1f}" if v >= 1 else f"{v:.3f}" for v in values)

    for key, row in summary["arms"].items():
        for scene, d in row["drives"].items():
            th = d["thirds"]
            lines.append(f"| {key} | {scene} | {d.get('frames_scored', '-')} | "
                         f"{d.get('frames_flagged_outside_sprite', '-')} | {d['mae_vs_control_on_covered']:.1f} | "
                         f"{d.get('frame_change_mean', float('nan')):.1f} | "
                         f"{fmt([th[p]['covered_mae'] for p in th])} | {fmt([th[p]['frame_change'] for p in th])} | "
                         f"{fmt([th[p]['saturation'] for p in th])} |")
    pal = summary.get("palindrome")
    if pal:
        lines += ["", f"Drift ({PALINDROME}, {SCENES[0]} forward then backward, {pal['frames']} frames): MAE between the "
                  "two outputs made from the SAME control tick, by generation-time separation; reference = MAE between "
                  "noise 0 and noise 1 renders of the same tick (the seed-to-seed spread).", "",
                  "| separation (ticks) | pairs | same-control MAE | saturation first / second visit |", "|---|---|---|---|"]
        for r in pal["by_separation"]:
            lines.append(f"| {r['separation']} | {r['pairs']} | {r['mae']:.1f} | {r['saturation_first']:.3f} / "
                         f"{r['saturation_second']:.3f} |")
        lines.append(f"| seed spread (n0 vs n1, same tick) | - | {pal.get('seed_spread_mae', float('nan')):.1f} | - |")
    (compare / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("REPORT_DONE", flush=True)


def palindrome_report(root, compare, summary):
    """same-control MAE between the forward and backward visit of each tick vs their separation; stills + MP4"""
    from PIL import Image

    path = root / "arms" / PALINDROME / f"{SCENES[0]}.pt"
    if not path.exists():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    frames, rendered = saved["rgb"].permute(0, 2, 3, 1).numpy(), saved["rendered"].numpy()
    n2 = len(frames)
    n = n2 // 2
    pairs = [(i, n2 - 1 - i) for i in range(n) if rendered[i]]
    rows = []
    for part in np.array_split(np.array(pairs), 6):
        if not len(part):
            continue
        a, b = frames[part[:, 0]].astype(np.float32), frames[part[:, 1]].astype(np.float32)

        def sat(x):
            return float(((x.max(-1) - x.min(-1)) / np.maximum(x.max(-1), 1)).mean())

        rows.append({"separation": f"{int(part[:, 1].min() - part[:, 0].max())}-{int(part[:, 1].max() - part[:, 0].min())}",
                     "pairs": int(len(part)), "mae": float(np.abs(a - b).mean()), "saturation_first": sat(a),
                     "saturation_second": sat(b)})
    out = {"frames": int(n2), "by_separation": rows}
    seed = summary["arms"].get("cf2_buffered_n1", {}).get("drives", {}).get(SCENES[0])
    first = root / "arms" / "cf2_buffered_n0" / f"{SCENES[0]}.pt"
    second = root / "arms" / "cf2_buffered_n1" / f"{SCENES[0]}.pt"
    if seed and first.exists() and second.exists():
        x = torch.load(first, map_location="cpu", weights_only=True)
        y = torch.load(second, map_location="cpu", weights_only=True)
        idx = np.flatnonzero(x["rendered"].numpy())
        out["seed_spread_mae"] = float((x["rgb"][idx].float() - y["rgb"][idx].float()).abs().mean())
    picks = [p for p in (pairs[0], pairs[len(pairs) // 2], pairs[-1])]
    tiles = []
    for i, j in picks:
        tiles.append(L.tile(frames[i], f"tick {i}: first visit (gen. step {i})"))
        tiles.append(L.tile(frames[j], f"tick {i}: second visit (gen. step {j}, {j - i} ticks later)"))
    L.grid(tiles, 2, f"drift check {SCENES[0]}: same control, first vs second visit (forward then backward drive)"
           ).convert("RGB").save(compare / f"{SCENES[0]}_palindrome_drift.jpg", quality=88)
    L.write_mp4((Image.fromarray(frames[j]) for _, j in L.held_indices(rendered)),
                compare / f"{SCENES[0]}_palindrome.mp4")
    print(f"PALINDROME {json.dumps(out)}", flush=True)
    return out


# --------------------------------------------------------------------------------------------------------- diag
DIAG_TICKS = 81   # 21 planes: the window-19 variant never evicts
DIAG_TIMING_CHUNKS = 24
DIAG_VARIANTS = {
    "causal_default": dict(),
    "causal_w19_absolute": dict(window=19, rope="absolute"),
    "causal_scale20": dict(scale=2.0),
}


@torch.no_grad()
def run_variant(live, rgb, cov, n, control="buffered", noise_id=0, window=None, rope=None, scale=None, **run_kw):
    """live.run with temporarily changed cache window / rope rule / VACE scale (the same installed processors)"""
    st = live.cv.state
    saved = (st.window, st.rope, live.scales)
    try:
        st.window = st.window if window is None else int(window)
        st.rope = st.rope if rope is None else rope
        if scale is not None:
            live.scales = torch.full_like(live.scales, float(scale))
        return live.run(rgb, cov, n, control, noise_id, **run_kw)
    finally:
        st.window, st.rope, live.scales = saved
        live.reset()


@torch.no_grad()
def bidirectional_cf(live, rgb, cov, n, seed=7000):
    """CF++ weights WITHOUT causality: stock full attention over 17-frame windows (starts 0, 16, 32, ...), CF++'s
    4-step warped schedule on all 5 latents jointly, the stock VACE packer (vace_aligned.encode_context)"""
    from vace_aligned import encode_context

    frames = np.zeros((n, WH[1], WH[0], 3), np.uint8)
    vae = live.vs.vae
    for w, start in enumerate(range(0, max(n - 1, 1), 16)):
        clip = np.arange(start, start + 17).clip(max=len(rgb) - 1)
        ctx = encode_context(vae, rgb[clip], cov[clip]).to(live.dtype)
        x = torch.randn((1, 16, 5, WH[1] // 8, WH[0] // 8), generator=torch.Generator().manual_seed(seed + w))
        x = x.to(live.device, live.dtype)
        steps = live.first
        with live.cv.bidirectional() as model:
            for i, t in enumerate(steps):
                v = model(hidden_states=x, timestep=torch.tensor([float(t)], device=live.device),
                          encoder_hidden_states=live.text, control_hidden_states=ctx,
                          control_hidden_states_scale=live.scales, return_dict=False)[0]
                x0 = (x.double() - sigma_of(t) * v.double()).to(v.dtype)
                if i + 1 < len(steps):
                    nxt = sigma_of(steps[i + 1])
                    eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(seed + 100 * w + i + 1))
                    x = ((1 - nxt) * x0.float() + nxt * eps.to(live.device).float()).to(x0.dtype)
        out = L.decode_rgb(vae, x0)
        keep = [t for t in range(start, start + 17) if t < n]
        frames[keep] = out[:len(keep)]
    return frames


def lora_layers(model):
    from peft.tuners.tuners_utils import BaseTunerLayer

    return [m for m in model.modules() if isinstance(m, BaseTunerLayer)]


def resize_control(rgb, cov, wh):
    import torch.nn.functional as F

    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(wh[1], wh[0]), mode="bilinear", antialias=True, align_corners=False)
    c = F.interpolate(torch.from_numpy(cov)[:, None].float(), size=(wh[1], wh[0]), mode="nearest")[:, 0] > 0.5
    return x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy(), c.numpy()


def timing_variants(live, rgb, cov, chunks=None):
    """steady-state chunk timing for cheap speed levers: LoRA merged into the weights; 512x288 instead of 832x480"""
    timer = gpu_timer()
    chunks = chunks or DIAG_TIMING_CHUNKS
    n = min(1 + 4 * chunks, len(rgb))
    out = {"gpu": L.gpu_label(live.device), "chunks": chunks, "variants": {}}
    small_rgb, small_cov = resize_control(rgb[:n], cov[:n], (512, 288))
    layers = lora_layers(live.model)
    big = (live.wh, live.packer)
    small_packer = ControlPacker(live.vs, (512, 288))
    small_packer.precompute_zero(chunks + 1)
    for name, merged, small in (("832x480_lora_unmerged", False, False), ("832x480_lora_merged", True, False),
                                ("512x288_lora_unmerged", False, True), ("512x288_lora_merged", True, True)):
        try:
            if merged:
                for m in layers:
                    m.merge()
            if small:
                live.wh, live.packer = (512, 288), small_packer
            args = (small_rgb, small_cov) if small else (rgb[:n], cov[:n])
            live.run(*args, min(1 + 4 * 6, n), "buffered", 0)   # warm-up
            _, _, rows = live.run(*args, n, "buffered", 0, timer=timer)
        finally:
            live.wh, live.packer = big
            if merged:
                for m in layers:
                    m.unmerge()
        s = latency_summary(rows, live.cv.state.sink, live.cv.state.window)["steady_window_full"]
        out["variants"][name] = {k: s[k] for k in ("control_ms", "denoise_ms", "decode_ms", "commit_ms", "chunk_total_ms",
                                                    "denoise_forward_ms", "fresh_fps_sustained_median",
                                                    "ten_fps_reachable")}
        print(f"TIMING_VARIANT {name}: chunk total {s['chunk_total_ms']['median']:.0f} ms -> "
              f"{s['fresh_fps_sustained_median']:.1f} fresh fps (forward {s['denoise_forward_ms']['median']:.0f}, "
              f"control {s['control_ms']['median']:.0f}, decode {s['decode_ms']['median']:.0f}, commit "
              f"{s['commit_ms']['median']:.0f} ms)", flush=True)
    return out


def stage_diag(live, drives, root):
    """is the look loss a transfer gap or the causal path? CF++ bidirectional vs causal variants on the first 81 ticks"""
    out_dir = root / "diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = SCENES[0]
    drive = drives[scene]
    rgb, cov = drive["variants"][True]
    plain_rgb, plain_cov = drive["variants"][False]
    sprite = E.load_sprite()
    covered = plain_cov & ~E.sprite_keep(sprite)[None]
    n = min(DIAG_TICKS, len(rgb))
    selected = drive["selected"][:n]
    frames = {}
    t0 = perf_counter()
    frames["cf_bidirectional_4step"] = bidirectional_cf(live, rgb, cov, n)
    print(f"DIAG cf_bidirectional_4step {perf_counter() - t0:.1f}s", flush=True)
    for name, kw in DIAG_VARIANTS.items():
        t0 = perf_counter()
        frames[name] = run_variant(live, rgb, cov, n, **kw)[0]
        print(f"DIAG {name} {perf_counter() - t0:.1f}s", flush=True)
    ref = BIDIR / BIDIR_ARMS[0] / f"{scene}.pt"
    if ref.exists():
        frames["bidir_causvid"] = torch.load(ref, map_location="cpu", weights_only=True)["rgb"][:n].permute(0, 2, 3, 1).numpy()
    summary = {"ticks": n, "drive": scene, "arms": {}}
    for name, f in frames.items():
        m = L.frame_metrics(torch.from_numpy(f).permute(0, 3, 1, 2), None, selected,
                            torch.from_numpy(plain_rgb[:n]).permute(0, 3, 1, 2), torch.from_numpy(covered[:n]))
        m["thirds"] = drift_metrics(f, selected, plain_rgb[:n], covered[:n])
        summary["arms"][name] = m
        print(f"DIAG_METRIC {name} covered MAE {m['mae_vs_control_on_covered']:.1f} change {m['frame_change_mean']:.1f} "
              f"late sat {m['thirds']['late']['saturation']:.3f}", flush=True)
    shown = np.where(cov[..., None], rgb, 0)
    layout = [("control as fed (splats + our car, holes black)", shown[:n]),
              ("BIDIRECTIONAL CausVid 3-step (reference)", frames.get("bidir_causvid")),
              ("CF++ weights, BIDIRECTIONAL 4-step (no causality)", frames["cf_bidirectional_4step"]),
              ("CF++ CAUSAL 2-step: sink 1 + window 8, cache rope (default)", frames["causal_default"]),
              ("CF++ CAUSAL: window 19 (no eviction), absolute rope", frames["causal_w19_absolute"]),
              ("CF++ CAUSAL: default cache, VACE scale 2.0", frames["causal_scale20"])]

    def sheet(i):
        tiles = [L.tile(np.zeros((WH[1], WH[0], 3), np.uint8) if f is None else f[i], label) for label, f in layout]
        return L.grid(tiles, 3, f"{scene} t{i:04d} | diagnostic: transfer gap vs causal path | zero text, 832x480")

    for i in sorted({min(8, n - 1), min(40, n - 1), max(n - 4, 0)}):
        sheet(i).convert("RGB").save(out_dir / f"diag_{scene}_t{i:04d}.jpg", quality=88)
    L.write_mp4((sheet(j) for _, j in L.held_indices(selected)), out_dir / f"diag_{scene}.mp4")
    summary["timing_variants"] = timing_variants(live, rgb, cov)
    L.atomic_json(summary, out_dir / "summary.json")
    print("DIAG_DONE", flush=True)


# --------------------------------------------------------------------------------------------------------- run
def build(device, dtype, root, loaders=None):
    """VAE + VACE/LoRA + CF++ swap -> (live, shared)"""
    import train_vace_sim
    from vace_aligned import coverage_settings

    loaders = loaders or {}
    started = perf_counter()
    print("LOADING VAE + VACE + LoRA", flush=True)
    vae = train_vace_sim.load_codec(device, dtype, disable_mmap=True)
    model, checkpoint_sha = L.load_vace_with_lora(device, dtype)
    print(f"MODELS_LOADED {perf_counter() - started:.1f}s", flush=True)
    swap_to_cf(model, device, root, loaders.get("path"), loaders.get("load"))
    text = torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device)
    live = LiveCF(model, vae, text, device, wh=WH)
    t0 = perf_counter()
    fixed = live.packer.precompute_zero(ZERO_TABLE)
    fixed["seconds"] = perf_counter() - t0
    print(f"EDIT_STREAM zero-video table {fixed}", flush=True)
    threshold, erode = coverage_settings()
    shared = {"checkpoint_sha256": checkpoint_sha, "dtype": str(dtype), "code": code_hashes(),
              "live": live.config | {"zero_edit_table": {k: v for k, v in fixed.items() if k != "seconds"}},
              "keep_rule": {"alpha_threshold": threshold, "cover_erode": erode, "repaint": False,
                            "sprite_keep_alpha": E.SPRITE_KEEP, "mask_slot": "latest usable frame of the chunk"},
              "sprite": {"file": str(E.SPRITE), "sha256": L.sha256_file(E.SPRITE)}}
    return live, shared


def run(a):
    from realook_composite import verify_stamp

    L.check_env()
    device = torch.device(L.DEVICE)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) \
        if L.on_gpu() else torch.float32
    root = a.root
    root.mkdir(parents=True, exist_ok=True)
    verify_stamp(E.SPRITE_STAMP)
    live, shared = build(device, dtype, root, getattr(a, "loaders", None))
    sprite = E.load_sprite()
    drives = {scene: E.drive_inputs(scene, sprite) for scene in SCENES}
    for scene, d in drives.items():
        t = d["raw"]["ticks"].tolist()
        if t != list(range(t[0], t[0] + len(t))):
            raise ValueError(f"{scene}: the causal renderer needs a contiguous timeline")
        print(f"DRIVE {scene}: {len(t)} ticks, {n_chunks(len(t))} chunks, accepted {int(d['selected'].sum())}",
              flush=True)
    stages = a.stages
    cold = None
    if "causality" in stages:
        rgb, cov = drives[SCENES[0]]["variants"][True]
        timer = gpu_timer()
        _, _, rows = live.run(rgb, cov, 1, "buffered", 0, timer=timer)   # the process's very first chunk: cold
        cold = rows[0]
        stage_causality(live, drives, root)
    if "timing" in stages:
        stage_timing(live, drives, root, cold)
    if "render" in stages:
        stage_render(live, drives, root, shared)
    if "diag" in stages:
        stage_diag(live, drives, root)
    if "report" in stages:
        del live
        if L.on_gpu():
            torch.cuda.empty_cache()
        stage_report(root, *getattr(a, "detector", (None, None)))
    print("RUN_DONE", flush=True)


# --------------------------------------------------------------------------------------------------------- self-test
def self_test():
    """CPU, tiny models: schedule, streaming VAE == full encode/decode, cache == masked reference, oracle sampler,
    causality test PASS (and FAIL on a deliberately leaky feed), fake end-to-end run + report."""
    global WH, SCENES, BIDIR, CF_RECORD
    from diffusers import AutoencoderKLWan
    from peft import LoraConfig
    import realook_composite
    import train_vace_sim
    from train_vace_sim import TARGET_MODULES
    from vace_aligned import encode_context
    from mrv.wan_cond import wan_decode

    torch.set_num_threads(4)
    # 1. schedule (upstream numbers)
    assert np.allclose(warp(FIRST_STEPS), [1000.0, 937.5, 833.333, 625.0], atol=1e-3), warp(FIRST_STEPS)
    assert np.allclose(warp(STEPS), [1000.0, 833.333], atol=1e-3)
    assert abs(sigma_of(warp(STEPS)[1]) - 2.5 / 3) < 1e-6 and sigma_of(1000.0) == 1.0
    assert [chunk_ticks(k) for k in range(3)] == [[0], [1, 2, 3, 4], [5, 6, 7, 8]] and n_chunks(25) == 7
    assert n_chunks(1) == 1 and n_chunks(2) == 2 and n_chunks(5) == 2 and n_chunks(6) == 3
    assert cutoff_tick(2, "held") == 5 and cutoff_tick(2, "buffered") == 8 and cutoff_tick(0, "held") == 0
    print("SELFTEST schedule (CF++ warped timesteps, chunk/tick layout)", flush=True)

    # 2. streaming VAE == full encode (keep stream) / full decode
    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True]).eval()
    g = np.random.default_rng(1)
    clip = g.integers(0, 255, (17, 64, 64, 3), dtype=np.uint8)
    cov = g.random((17, 64, 64)) > 0.4
    full = encode_context(vae, clip, cov)
    vs = StreamVAE(vae, torch.device("cpu"))
    packer = ControlPacker(vs, (64, 64))
    fixed = packer.precompute_zero(3)
    assert len(packer.zero) == 3
    streamed = torch.cat([packer.pack(k, clip[chunk_ticks(k)], cov[chunk_ticks(k)]) for k in range(5)], dim=2)
    assert streamed.shape == full.shape
    d_keep = (streamed[:, :16] - full[:, :16]).abs().max().item()
    d_edit = (streamed[:, 16:32] - full[:, 16:32]).abs().max().item()
    assert d_keep < 1e-5 and d_edit < 1e-5, (d_keep, d_edit)
    for k in range(5):  # mask slot = the chunk's latest frame (the full packer's nearest-exact reads 1, 5, 8, 11, 15)
        last = chunk_ticks(k)[-1]
        assert torch.equal(streamed[0, 32:, k], fold_mask(torch.from_numpy(~cov[last]).float())[:, 0])
    z = torch.randn(1, 16, 5, 8, 8, generator=torch.Generator().manual_seed(3))
    ref = wan_decode(vae, z)
    vs.reset()
    dec = torch.cat([vs.decode(z[:, :, k:k + 1]) for k in range(5)], dim=2)
    assert dec.shape == ref.shape and (dec - ref).abs().max().item() < 1e-5, (dec - ref).abs().max().item()
    print(f"SELFTEST streaming VAE: keep/edit latents == full clip encode (max {max(d_keep, d_edit):.1e}), decode == "
          f"full decode (max {(dec - ref).abs().max().item():.1e}); zero edit table extends on demand {fixed} -> "
          f"{len(packer.zero)}", flush=True)

    # 3. cache == masked reference (base + VACE blocks), sink + eviction, rope rules
    def tiny(seed=0, vace=(0, 1)):
        from diffusers import WanVACETransformer3DModel

        torch.manual_seed(seed)
        m = WanVACETransformer3DModel(num_layers=2, vace_layers=list(vace), num_attention_heads=2, attention_head_dim=32,
                                      text_dim=4096, freq_dim=32, ffn_dim=96, vace_in_channels=96).eval()
        for p in m.parameters():  # tiny random init: make the VACE hints matter
            p.data.add_(torch.randn_like(p) * 0.02)
        return m

    model = tiny()
    gen = torch.Generator().manual_seed(5)
    n = 7
    xs = torch.randn(1, 16, n, 4, 6, generator=gen)
    cs = torch.randn(1, 96, n, 4, 6, generator=gen)
    text = torch.zeros(1, 1, 4096)
    kw = lambda x, c, t: dict(hidden_states=x, timestep=torch.tensor([float(t)]), encoder_hidden_states=text,
                              control_hidden_states=c)
    for sink, window, rope in ((1, 2, "absolute"), (0, 3, "absolute"), (1, 20, "absolute"), (2, 2, "absolute")):
        cv = CausalVACE(model, sink, window, rope)
        with torch.no_grad():
            ref = cv.masked(**kw(xs, cs, 0.0))
            outs = []
            for i in range(n):
                cv.step(**kw(xs[:, :, i:i + 1], cs[:, :, i:i + 1], 700.0))  # a denoise step must not touch the cache
                outs.append(cv.commit(**kw(xs[:, :, i:i + 1], cs[:, :, i:i + 1], 0.0)))
        got = torch.cat(outs, dim=2)
        err = (got - ref).abs().max().item()
        assert err < 1e-4, (sink, window, err)
        assert cv.appends() == [n] * 4, cv.appends()
        expect = [p for p in range(n) if p < sink or p >= n - window]
        assert cv.cached_positions() == expect, (cv.cached_positions(), expect)
        cv.uninstall()
    with torch.no_grad():  # cache rope == absolute rope until the first eviction, then differs (positions <= sink+window)
        res = {}
        for rope in ("cache", "absolute"):
            cv = CausalVACE(model, 1, 3, rope)
            res[rope] = [cv.commit(**kw(xs[:, :, i:i + 1], cs[:, :, i:i + 1], 0.0)) for i in range(n)]
            cv.uninstall()
        assert all(torch.equal(res["cache"][i], res["absolute"][i]) for i in range(5))   # planes 0..4: <= 4 cached
        assert not torch.equal(res["cache"][6], res["absolute"][6])
        # bidirectional() restores the stock processors: full-attention forward == the bare model
        cv = CausalVACE(model, 1, 3)
        with cv.bidirectional() as bare:
            a1 = bare(**kw(xs, cs, 300.0), return_dict=False)[0]
        cv.uninstall()
        a2 = model(**kw(xs, cs, 300.0), return_dict=False)[0]
        assert torch.equal(a1, a2)
    print("SELFTEST cache == masked sink/sliding-window reference over base + VACE blocks (4 configs, max err < 1e-4); "
          "denoise steps leave the cache alone; cache rope == absolute before eviction", flush=True)

    # 4. oracle sampler: a model that knows each chunk's answer is recovered exactly; and the step count per chunk
    truth = torch.randn(1, 16, 3, 8, 8, generator=torch.Generator().manual_seed(8))
    calls = []

    class Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = tiny(1)
            self.config, self.blocks, self.vace_blocks, self.rope = (self.inner.config, self.inner.blocks,
                                                                     self.inner.vace_blocks, self.inner.rope)
            self.patch_embedding = self.inner.patch_embedding
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                    control_hidden_states_scale, return_dict):
            self.inner(hidden_states=hidden_states, timestep=timestep, encoder_hidden_states=encoder_hidden_states,
                       control_hidden_states=control_hidden_states,
                       control_hidden_states_scale=control_hidden_states_scale)  # exercise the cache
            k = int(control_hidden_states[0, 0, 0, 0, 0].round())
            t = float(timestep)
            calls.append((k, t))
            if t == 0:
                return (torch.zeros_like(hidden_states),)
            return ((hidden_states.float() - truth[:, :, k:k + 1]) / sigma_of(t),)

    class MarkPacker:
        def pack(self, k, rgb, coverage):
            return torch.full((1, 96, 1, 8, 8), float(k))

    oracle = Oracle()
    live = LiveCF(oracle, vae, text, torch.device("cpu"), wh=(64, 64))
    live.packer = MarkPacker()
    frames, lat, _ = live.run(np.zeros((9, 64, 64, 3), np.uint8), np.ones((9, 64, 64), bool), 9, "buffered", 0)
    assert all(torch.allclose(lat[k], truth[:, :, k:k + 1], atol=1e-5) for k in range(3))
    steps = [len([c for c in calls if c[0] == k and c[1] > 0]) for k in range(3)]
    commits = [len([c for c in calls if c[0] == k and c[1] == 0]) for k in range(3)]
    assert steps == [4, 2, 2] and commits == [1, 1, 1], (steps, commits)
    print("SELFTEST oracle sampler: x0 recovered per chunk; 4 steps on chunk 0, 2 after, one t=0 commit each", flush=True)

    # 5. causality test on the real wrapper + streaming VAE (tiny model): PASS, and a leaky feed FAILS
    lora_model = tiny(2)
    lora_model.requires_grad_(False)
    lora_model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
    for name, p in lora_model.named_parameters():
        if "lora_B" in name:
            p.data.normal_(0, 0.05)
    live = LiveCF(lora_model, vae, text, torch.device("cpu"), wh=(64, 64), window=3)
    live.packer.precompute_zero(4)
    drive = g.integers(0, 255, (14, 64, 64, 3), dtype=np.uint8)
    dcov = g.random((14, 64, 64)) > 0.3
    other = g.integers(0, 255, (14, 64, 64, 3), dtype=np.uint8)
    ocov = g.random((14, 64, 64)) > 0.5
    res = causality_test(live, drive, dcov, other, ocov, 14, cuts=(1, 5, 6, 7, 8))
    assert res["pass"], json.dumps(res, indent=1)
    held = {r["cut_tick"]: r for r in res["modes"]["held"]}
    buf = {r["cut_tick"]: r for r in res["modes"]["buffered"]}
    assert held[7]["frames_with_tick_before_cut_identical"] and held[7]["chunks_emitted_before_cut"] == [0, 1, 2]
    assert buf[7]["chunks_emitted_before_cut"] == [0, 1] and buf[8]["chunks_emitted_before_cut"] == [0, 1]
    leaky = causality_test(live, drive, dcov, other, ocov, 14, cuts=(5, 7), modes=("buffered",), leak=True)
    assert not leaky["pass"], "the causality test must catch a feed that reads the next chunk's control"
    print("SELFTEST causality: held + buffered PASS at startup and every phase; a leaky feed FAILS", flush=True)

    # 5b. mixed precision as on the GPU (bf16 weights, fp32 keep-modules): one held + one buffered run must go through
    bf_model = tiny(3)
    bf_model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
    bf_model.to(torch.bfloat16)
    for name, module in bf_model.named_modules():  # what diffusers' _keep_in_fp32_modules leaves in fp32
        if name.split(".")[-1] in ("time_embedder", "norm1", "norm2", "norm3") or name == "rope":
            module.float()
    bf_model.scale_shift_table.data = bf_model.scale_shift_table.data.float()
    assert any(p.dtype == torch.float32 for p in bf_model.parameters())
    bf_vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                              temperal_downsample=[False, True, True]).eval().to(torch.bfloat16)
    bf_live = LiveCF(bf_model, bf_vae, text.to(torch.bfloat16), torch.device("cpu"), wh=(64, 64), window=2)
    assert bf_live.dtype == torch.bfloat16 and bf_live.vs.dtype == torch.bfloat16
    bf_live.packer.precompute_zero(3)
    for mode in ("held", "buffered"):
        f, lat, _ = bf_live.run(drive, dcov, 10, mode, 0)
        assert f.shape == (10, 64, 64, 3) and lat[0].dtype == torch.float32 and len(lat) == 4
    print("SELFTEST bf16 model + bf16 VAE with fp32 keep-modules: held + buffered runs go through", flush=True)

    # 6. fake end-to-end run (load, parity + swap, causality, timing, render, reuse) + report
    saved = dict(WH=WH, SCENES=SCENES, BIDIR=BIDIR, CF_RECORD=CF_RECORD)
    saved_e = {k: getattr(E, k) for k in ("WH", "SPRITE", "SPRITE_STAMP", "CONTROL", "drive_inputs")}
    saved_l = {k: getattr(L, k) for k in ("DEVICE", "load_vace_with_lora")}
    saved_m = (train_vace_sim.load_codec, realook_composite.verify_stamp)
    saved_c = (CAUSALITY_TICKS, CAUSALITY_CUTS)

    def fake_drive(scene, sprite):
        n = 14 if scene == "scene-0234" else 10
        r = np.random.default_rng(n)
        ok = torch.ones(n, dtype=torch.bool)
        ok[3] = False
        raw = {"ticks": torch.arange(50, 50 + n), "ok": ok, "hard": torch.zeros(n, dtype=torch.bool)}
        rgb = r.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8)
        cov = r.random((n, 64, 64)) > 0.3
        cov[:, 30:, 16:48] = False
        ego_rgb, ego_cov = E.ego_control(rgb, cov, sprite)
        return dict(raw=raw, selected=(ok & ~raw["hard"]).numpy(), source={"control_sha256": f"fake-{scene}"},
                    variants={False: (rgb, cov), True: (ego_rgb, ego_cov)})

    def fake_model(device, dtype):
        m = L.tiny_vace()
        m.requires_grad_(False)
        m.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
        return m.eval(), "fake-checkpoint"

    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        try:
            WH = (64, 64)
            E.WH = WH
            SCENES = ("scene-0234", "scene-0043")
            alpha = np.zeros((64, 64), np.float32)
            alpha[40:56, 24:40] = 1.0
            srgb = np.zeros((64, 64, 3), np.float32)
            srgb[..., 0] = 0.8
            np.savez_compressed(tmp / "sprite.npz", rgb=srgb, alpha=alpha, shadow=np.zeros((64, 64), np.float32))
            E.SPRITE, E.SPRITE_STAMP = tmp / "sprite.npz", tmp / "stamp.json"
            E.drive_inputs = fake_drive
            L.DEVICE = "cpu"
            L.load_vace_with_lora = fake_model
            train_vace_sim.load_codec = lambda *args, **kwargs: vae
            realook_composite.verify_stamp = lambda path: None
            globals()["CAUSALITY_TICKS"], globals()["CAUSALITY_CUTS"] = 10, (1, 6)
            (tmp / "cf.pt").write_bytes(b"x")
            CF_RECORD = tmp / "cf_verified.json"
            L.atomic_json({"sha256": CF_SHA256, **L.file_stamp(tmp / "cf.pt")}, CF_RECORD)
            state = {f"model._fsdp_wrapped_module.{k[len('model.'):]}": v for k, v in L.tiny_original_state().items()}
            loaders = {"path": lambda: tmp / "cf.pt",
                       "load": lambda path: (_check_record(path), (state, ["generator", CF_KEY]))[1]}
            BIDIR = tmp / "bidir"
            for scene in SCENES:  # stand-in bidirectional renders
                d = fake_drive(scene, E.load_sprite())
                for name in BIDIR_ARMS.values():
                    L.atomic_torch_save(d["raw"] | {"rgb": torch.from_numpy(d["variants"][True][0]).permute(0, 3, 1, 2)
                                                    .contiguous()}, BIDIR / name / f"{scene}.pt")

            def fake_detect(frames):
                return [[(18, 34, 46, 60, "car", 0.9)] for _ in frames]

            a = argparse.Namespace(root=tmp / "live", stages=STAGES, loaders=loaders, detector=(fake_detect, "fake"))
            run(a)
            root = tmp / "live"
            parity = json.loads((root / "parity.json").read_text())
            assert parity["base_swapped_exactly"] and parity["cf_generator_key"] == CF_KEY
            caus = json.loads((root / "causality.json").read_text())
            assert caus["pass"], caus
            timing = json.loads((root / "timing.json").read_text())
            assert set(timing["modes"]) == {"buffered", "held"} and timing["cold_first_chunk"]["steps"] == 4
            summ = timing["modes"]["buffered"]["summary"]["steady_window_full"]
            assert summ["fresh_fps_sustained_median"] > 0 and "control_to_display_ms" in summ
            paths = {(n, s): root / "arms" / n / f"{s}.pt" for n in ARMS for s in SCENES}
            paths[PALINDROME, SCENES[0]] = root / "arms" / PALINDROME / f"{SCENES[0]}.pt"
            assert all(p.exists() for p in paths.values())
            out = torch.load(paths["cf2_buffered_n0", SCENES[0]], weights_only=True)
            assert out["rgb"].shape == (14, 3, 64, 64) and not out["rgb"][3].any() and out["rgb"][4].any()
            assert not torch.equal(out["rgb"], torch.load(paths["cf2_held_n0", SCENES[0]], weights_only=True)["rgb"])
            stamps = {k: p.stat().st_mtime_ns for k, p in paths.items()}
            a.stages = ("render",)
            run(a)   # reused
            assert stamps == {k: p.stat().st_mtime_ns for k, p in paths.items()}
            summary = json.loads((root / "compare" / "summary.json").read_text())
            assert set(summary["arms"]) == set(ARMS) | {f"bidir_{n}" for n in BIDIR_ARMS.values()}
            row = summary["arms"]["cf2_buffered_n0"]["drives"][SCENES[0]]
            assert row["frames_scored"] == 13 and set(row["thirds"]) == {"early", "middle", "late"}
            for scene in SCENES:
                assert (root / "compare" / f"{scene}_side_by_side.mp4").stat().st_size > 0
                assert (root / "compare" / f"{scene}_cf2_buffered_n0.mp4").stat().st_size > 0
                assert len(list((root / "compare").glob(f"{scene}_*_t*.jpg"))) >= 3
            assert (root / "compare" / "summary.md").read_text().count("| cf2_") == 6
            pal = summary["palindrome"]
            assert pal["frames"] == 28 and sum(r["pairs"] for r in pal["by_separation"]) == 13
            assert (root / "compare" / f"{SCENES[0]}_palindrome_drift.jpg").exists()
            assert (root / "arms" / PALINDROME / f"{SCENES[0]}.pt").exists()
            globals()["DIAG_TIMING_CHUNKS"] = 3
            a.stages = ("diag",)
            run(a)
            diag = json.loads((root / "diag" / "summary.json").read_text())
            assert set(diag["arms"]) == {"cf_bidirectional_4step", "bidir_causvid", *DIAG_VARIANTS}
            assert len(diag["timing_variants"]["variants"]) == 4 and list((root / "diag").glob("diag_*.jpg"))
        finally:
            WH, SCENES, BIDIR, CF_RECORD = (saved[k] for k in ("WH", "SCENES", "BIDIR", "CF_RECORD"))
            for k, v in saved_e.items():
                setattr(E, k, v)
            for k, v in saved_l.items():
                setattr(L, k, v)
            train_vace_sim.load_codec, realook_composite.verify_stamp = saved_m
            globals()["CAUSALITY_TICKS"], globals()["CAUSALITY_CUTS"] = saved_c
            globals()["DIAG_TIMING_CHUNKS"] = 24
    print("SELFTEST fake end-to-end: parity + swap, causality PASS, timing, 3 arms x 2 drives rendered + reused, report",
          flush=True)
    print("SELFTEST_OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("verify", "run", "report", "self-test"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stages", default=",".join(STAGES))
    a = parser.parse_args()
    a.stages = tuple(s for s in a.stages.split(",") if s)
    if set(a.stages) - set(STAGES + ("diag",)):
        parser.error(f"unknown stages {set(a.stages) - set(STAGES + ('diag',))}")
    signal.signal(signal.SIGUSR1, L.request_stop)
    signal.signal(signal.SIGTERM, L.request_stop)
    if a.stage == "self-test":
        L.DEVICE = "cpu"
        self_test()
    elif a.stage == "verify":
        verify_cf()
    elif a.stage == "run":
        run(a)
    else:
        L.check_env()
        stage_report(a.root)


if __name__ == "__main__":
    main()
