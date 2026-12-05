"""PLAN-video S2 losses and the shared S2 cycle code (council/PLAN-video.md S2: CausVid / Self-Forcing style causal student,
DMD with a critic at 5 critic updates per generator update, real-score guidance 1.0, 4-step shared exit, block = one latent plane,
4-plane cache). Used by scripts/wan_s2_step_timing.py (billed timing) AND scripts/wan_s2_cpu_cycle.py (the CPU cycle Astra 17:30
asked for), so the timed code is the tested code. NEW file; no frozen file is edited.

Parametrisation = the S1 teacher's (scripts/train_wan_teacher.py, mrv/wan_cond.py): rectified flow
    x_s = (1 - s) x0 + s eps,    v = eps - x0,    model input timestep = 1000 s,    so  x0_hat(x_s) = x_s - s v_hat.
With x_s = a_s x0 + b_s eps (a_s = 1 - s, b_s = s) the score is grad log p_s(x_s) = -(x_s - a_s x0_hat) / b_s^2, hence for two
models at the same (x_s, s):   score_fake - score_real = (a_s / b_s^2) (x0_fake - x0_real).

GENERATOR (DMD, Yin et al. arXiv:2311.18828; DMD2 arXiv:2405.14867; Self-Forcing arXiv:2506.08009 applies it to the student's
own causal rollout). DMD eq. 7:
    grad_theta KL ~= E_{z, s, eps} [ w_s a_s (score_fake(x_s) - score_real(x_s)) dG_theta(z)/dtheta ],   x_s = a_s G_theta(z) + b_s eps
with eq. 8's weight  w_s = (b_s^2 / a_s) * C*S / || x - x0_real(x_s) ||_1   (C*S = number of elements of one sample). Their product
is  a_s (x0_fake - x0_real) / mean_elements | x - x0_real |. The official DMD2 / CausVid / Self-Forcing code (the plan's recipe)
drops the a_s = 1 - s factor and uses
    g = (x0_fake - x0_real) / mean_elements | x - x0_real |                                            (per sample; dmd_direction)
which is what is implemented here (the reference code, not the paper's extra a_s; scripts/wan_tests_r2.py checks g * a_s equals
the paper's eq. 7 x eq. 8 product computed independently from the scores);
and the stop-gradient MSE trick (DMD2 / CausVid / Self-Forcing code) turns g into a loss whose gradient w.r.t. x = G_theta(z) is g / N:
    L_gen = 0.5 * mean( (x - sg(x - g))^2 )                                                            (dmd_loss)
Both scores are evaluated under no_grad on x_s built from the DETACHED rollout; the only graph is x's (the exit substep of every
scored plane, history K/V detached, mrv/wan_causal.py). NaN / inf in g are zeroed (nan_to_num, as in the reference code).
REAL SCORE with guidance w (classifier-free; uncond = both S1 inputs dropped: guide latent + source planes zero, tokens off, the
S1 trainer's "both dropped" branch):  v_real = v_uncond + w (v_cond - v_uncond);  w = 1.0 (the plan) = ONE conditional forward.
x0 is affine in v at fixed (x_s, s), so guiding v or x0 is the same.

CRITIC (fake score; DMD eq. 6 / DMD2: the fake score is trained with the ordinary denoising loss on the generator's current
outputs; Self-Forcing "flow" denoising loss): on a FRESH no-grad rollout x (detached),
    x_s = (1 - s) x + s eps,     L_fake = mean( (v_fake(x_s, s) - (eps - x))^2 )                       (critic_flow_loss)
= exactly the S1 trainer's flow_loss with the student's rollout in place of the key latents (MSE in fp32, one sigma per window).

Timesteps (the plan leaves the range and shift open): one s per window (shared by its planes, as S1 draws one sigma per clip and
Self-Forcing uses a uniform timestep per video), u ~ U[--dmd_tmin, --dmd_tmax], s = shift u / (1 + (shift - 1) u).
Flags --dmd_tmin / --dmd_tmax, defaults 0.02 / 0.98 (the DMD2 / Self-Forcing min / max step 20 / 980 of 1000), and --dmd_shift,
default = the S1 checkpoint's training shift (2.0, cfg["shift"]): the real score is then queried on the sigma distribution it was
trained on. Self-Forcing uses shift 5.0 for 832x480x81 (many more tokens). The SAME distribution serves the generator and the critic.
"""
import math
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # the pure helpers / docstring checks are read without torch by scripts/wan_tests_r2.py
    torch = F = None

DMD_TMIN, DMD_TMAX = 0.02, 0.98


def sigma_shift(u, shift):
    """SD3 / Wan time shift (= mrv.wan_cond.sigma_shift): s = shift u / (1 + (shift - 1) u)"""
    return shift * u / (1 + (shift - 1) * u)


class Spec:
    """everything the cycle needs besides the models and the data (the timing script's flags)"""

    def __init__(s, substeps=(1000, 857, 667, 400), t_commit=0.0, stop_at_exit=True, shared_exit=True, lead_in=0, planes=5,
                 guidance=1.0, real_passes=1, tmin=DMD_TMIN, tmax=DMD_TMAX, shift=2.0, amp=None, autocast_device="cpu"):
        s.substeps = [float(x) for x in substeps]
        s.t_commit, s.stop_at_exit, s.shared_exit = float(t_commit), bool(stop_at_exit), bool(shared_exit)
        s.lead_in, s.planes = int(lead_in), int(planes)
        s.guidance, s.real_passes = float(guidance), int(real_passes)
        if s.real_passes not in (1, 2):
            raise ValueError("real_passes must be 1 or 2")
        if s.real_passes == 1 and s.guidance != 1.0:
            raise ValueError(f"guidance {s.guidance} != 1.0 needs the unconditional forward: real_passes 2")
        if not (0.0 < tmin < tmax < 1.0):
            raise ValueError(f"timestep range ({tmin}, {tmax}) must satisfy 0 < tmin < tmax < 1")
        s.tmin, s.tmax, s.shift = float(tmin), float(tmax), float(shift)
        s.amp = amp                      # None / torch.float32 = no autocast
        s.autocast_device = autocast_device

    def record(s):
        return {"substeps": s.substeps, "t_commit": s.t_commit, "stop_at_exit": s.stop_at_exit, "shared_exit": s.shared_exit,
                "lead_in": s.lead_in, "planes": s.planes, "guidance": s.guidance, "real_passes": s.real_passes,
                "dmd_tmin": s.tmin, "dmd_tmax": s.tmax, "dmd_shift": s.shift,
                "losses": "generator DMD (2311.18828 eq. 7-8, stop-grad MSE); critic flow matching v = eps - x on detached own rollouts"}


def _autocast(spec):
    on = spec.amp is not None and spec.amp != torch.float32
    return torch.autocast(spec.autocast_device, dtype=spec.amp if on else torch.float32, enabled=on)


def _plain(_name, fn):
    return fn()


# ------------------------------------------------------------------------------------------------------------ the maths
def sample_sigma(g, n, spec):
    """one sigma per window, CPU generator g -> [n] float32 in (0, 1)"""
    u = spec.tmin + (spec.tmax - spec.tmin) * torch.rand(n, generator=g)
    return sigma_shift(u, spec.shift)


def add_noise(x0, sigma, eps):
    s5 = sigma.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - s5) * x0 + s5 * eps


def x0_from_v(x_t, v, sigma):
    s5 = sigma.view(-1, *([1] * (x_t.dim() - 1)))
    return x_t - s5 * v


def guided(v_cond, v_uncond, w):
    return v_uncond + w * (v_cond - v_uncond)


def dmd_direction(x, x0_real, x0_fake):
    """g = (x0_fake - x0_real) / mean|x - x0_real| per sample (DMD eq. 7 with eq. 8's weight), NaN / inf -> 0"""
    dims = tuple(range(1, x.dim()))
    p_real, p_fake = x - x0_real, x - x0_fake
    norm = p_real.abs().mean(dim=dims, keepdim=True)
    return torch.nan_to_num((p_real - p_fake) / norm)


def dmd_loss(x, x0_real, x0_fake):
    """L = 0.5 mean((x - sg(x - g))^2): d L / d x = g / N. x carries the student's graph; the targets are detached. fp64 as in the
    reference code (tiny tensors). -> (loss, stats)"""
    with torch.no_grad():
        xd = x.detach().double()
        g = dmd_direction(xd, x0_real.detach().double(), x0_fake.detach().double())
        target = xd - g
    loss = 0.5 * F.mse_loss(x.double(), target, reduction="mean")
    return loss, {"dmd_loss": float(loss.detach()), "dmd_dir_abs_mean": float(g.abs().mean()), "dmd_dir_zero": bool((g == 0).all())}


def critic_flow_loss(v_fake, x_gen, eps):
    """the S1 flow-matching loss on the student's (detached) rollout: mean((v_fake - (eps - x))^2) in fp32"""
    return F.mse_loss(v_fake.float(), (eps - x_gen.detach()).float())


# ------------------------------------------------------------------------------------------------------------ the cycle
def score_v(fn, x, sigma, inp, spec, uncond=False):
    """one bidirectional score forward: fn(x_t, extra, 1000 s, tok, ray, keep) -> v (fp32). uncond = both S1 inputs dropped"""
    extra, tok, ray, keep = inp
    if uncond:
        extra, keep = torch.zeros_like(extra), torch.zeros_like(keep)
    with _autocast(spec):
        return fn(x, extra, sigma.to(x.device) * 1000.0, tok, ray, keep).float()


def real_v(real_fwd, x, sigma, inp, spec):
    v_c = score_v(real_fwd, x, sigma, inp, spec)
    if spec.real_passes == 1:
        return v_c
    return guided(v_c, score_v(real_fwd, x, sigma, inp, spec, uncond=True), spec.guidance)


def scored(inp, lead_in):
    """the scored planes' inputs (lead-in planes only feed the cache)"""
    extra, tok, ray, keep = inp
    return extra[:, :, lead_in:], (tok[:, lead_in:] if tok is not None else None), (ray[:, lead_in:] if ray is not None else None), keep


def rollout(cw, inp, spec, g, rng, grad, dev, exits_log=None):
    """own-history window with the K/V cache (mrv.wan_causal.CausalWan cw): spec.lead_in gradient-free lead-in planes (all substeps,
    committed at t_commit, no output), then spec.planes scored planes. Per scored plane the exit substep e (shared by the window's
    planes if spec.shared_exit; Self-Forcing) is the ONLY one with a graph (if grad); its x0 prediction x_e = z - s_e v is the
    plane's output; stop_at_exit: the plane stops there (its final = x_e, detached for the commit). History K/V are detached by
    the cache. Returns [B, 16, planes, H, W]. exits_log (a list, optional; Fable 22:30 item 1): the exit substep index drawn for
    each scored plane is appended as one list per call, so the timing prices the work actually drawn."""
    extra, tok, ray, keep = inp
    B, _, NP, HH, WW = extra.shape
    SUB = spec.substeps
    if NP != spec.lead_in + spec.planes:
        raise ValueError(f"inputs carry {NP} planes, the spec needs lead_in {spec.lead_in} + planes {spec.planes}")
    cw.reset(); outs = []; drawn = []
    e_win = rng.randrange(len(SUB))
    for pl in range(NP):
        lead = pl < spec.lead_in
        z = torch.randn(B, 16, 1, HH, WW, generator=g).to(dev)
        e = -1 if lead else (e_win if spec.shared_exit else rng.randrange(len(SUB)))
        if not lead:
            drawn.append(e)
        xe = None
        sl = slice(pl, pl + 1)
        a_ = (extra[:, :, sl], tok[:, sl] if tok is not None else None, ray[:, sl] if ray is not None else None, keep)
        for k, tk in enumerate(SUB):
            s_k, s_n = tk / 1000.0, (SUB[k + 1] / 1000.0 if k + 1 < len(SUB) else 0.0)
            with torch.set_grad_enabled(grad and k == e), _autocast(spec):
                v = cw.step(z, a_[0], torch.full((B,), tk, device=dev), *a_[1:]).float()
            if k == e:
                xe = z - s_k * v
                if spec.stop_at_exit:
                    break
            z = (z + (s_n - s_k) * v).detach()
        final = xe.detach() if (spec.stop_at_exit and not lead) else z
        with torch.no_grad(), _autocast(spec):
            cw.commit(final, a_[0], torch.full((B,), spec.t_commit, device=dev), *a_[1:])
        if not lead:
            outs.append(xe if grad else final)
    if exits_log is not None:
        exits_log.append(drawn)
    return torch.cat(outs, 2)


def rollout_nograd_rows(cw, inp, spec, g, rng, dev, group=1, exits_log=None):
    """Fable 22:30 (c)1 (--batch_nograd_rollouts): SEVERAL gradient-free rollouts in ONE batched pass, same samples and same loss as
    calling rollout(..., grad=False) once per group of `group` rows (one micro-batch = one window group): each group draws its OWN
    exit(s) exactly as rollout() does (shared by the group's planes if spec.shared_exit), so exits are never shared across windows
    that would have been separate calls. With stop_at_exit the batched pass runs the substeps up to the LARGEST exit in the batch
    and every row keeps the x0 prediction of its OWN exit (rows past their exit compute and discard: the outputs are those of the
    per-group calls; only the cost differs). History K/V detached by the cache. Returns [rows, 16, planes, H, W] (no graph)."""
    extra, tok, ray, keep = inp
    B, _, NP, HH, WW = extra.shape
    SUB = spec.substeps
    if NP != spec.lead_in + spec.planes:
        raise ValueError(f"inputs carry {NP} planes, the spec needs lead_in {spec.lead_in} + planes {spec.planes}")
    if B % group:
        raise ValueError(f"{B} rows are not whole groups of {group}")
    G = B // group
    win = [rng.randrange(len(SUB)) for _ in range(G)]          # one window exit per group (as rollout's e_win)
    per_plane = [[win[q] if spec.shared_exit else rng.randrange(len(SUB)) for q in range(G)] for _ in range(spec.planes)]
    cw.reset(); outs = []
    with torch.no_grad():
        for pl in range(NP):
            lead = pl < spec.lead_in
            z = torch.randn(B, 16, 1, HH, WW, generator=g).to(dev)
            sl = slice(pl, pl + 1)
            a_ = (extra[:, :, sl], tok[:, sl] if tok is not None else None, ray[:, sl] if ray is not None else None, keep)
            ex = None if lead else torch.tensor(per_plane[pl - spec.lead_in], device=dev).repeat_interleave(group)   # [B] exit per row
            last_k = (len(SUB) - 1) if (lead or not spec.stop_at_exit) else int(ex.max())
            xe = torch.zeros(B, 16, 1, HH, WW, device=dev)
            for k, tk in enumerate(SUB):
                if k > last_k:
                    break
                s_k, s_n = tk / 1000.0, (SUB[k + 1] / 1000.0 if k + 1 < len(SUB) else 0.0)
                with _autocast(spec):
                    v = cw.step(z, a_[0], torch.full((B,), tk, device=dev), *a_[1:]).float()
                if not lead:
                    hit = (ex == k).view(B, 1, 1, 1, 1)
                    xe = torch.where(hit, z - s_k * v, xe)
                z = z + (s_n - s_k) * v
            final = xe if (spec.stop_at_exit and not lead) else z
            with _autocast(spec):
                cw.commit(final, a_[0], torch.full((B,), spec.t_commit, device=dev), *a_[1:])
            if not lead:
                outs.append(final)
    if exits_log is not None:
        for q in range(G):
            exits_log.append([per_plane[i][q] for i in range(spec.planes)])
    return torch.cat(outs, 2)


def generator_loss(x, inp_s, real_fwd, fake_fwd, spec, g, T=_plain):
    """DMD generator loss on the student's own rollout x ([B,16,planes,H,W], with graph). T(name, fn) times the two score parts.
    -> (loss, stats)"""
    B = x.shape[0]
    sigma = sample_sigma(g, B, spec).to(x.device)
    eps = torch.randn(x.shape, generator=g).to(x.device)
    xt = add_noise(x.detach().float(), sigma, eps)
    with torch.no_grad():
        vr = T("real_score_fwd", lambda: real_v(real_fwd, xt, sigma, inp_s, spec))
        vf = T("fake_score_fwd_nograd", lambda: score_v(fake_fwd, xt, sigma, inp_s, spec))
        x0r, x0f = x0_from_v(xt, vr, sigma), x0_from_v(xt, vf, sigma)
    loss, st = dmd_loss(x, x0r, x0f)
    st["sigma"] = [round(float(v), 4) for v in sigma.cpu()]
    return loss, st


def critic_loss(x_gen, inp_s, fake_fwd, spec, g):
    """flow-matching loss of the fake score on a detached rollout -> (loss with the critic's graph, stats)"""
    B = x_gen.shape[0]
    xg = x_gen.detach().float()
    sigma = sample_sigma(g, B, spec).to(xg.device)
    eps = torch.randn(xg.shape, generator=g).to(xg.device)
    v = score_v(fake_fwd, add_noise(xg, sigma, eps), sigma, inp_s, spec)
    loss = critic_flow_loss(v, xg, eps)
    return loss, {"sigma": [round(float(q), 4) for q in sigma.cpu()]}


# ------------------------------------------------------------------------------------------------------------ the roles
def build_roles(student, holder, layout, wk):
    """the three roles, all resident. holder["cw"] is the CausalWan wrapper on the student (replaced for "separate", which copies
    the model with the stock processors). Returns a dict:
      real_fwd / fake_fwd : bidirectional forwards (stock attention), real frozen, fake (critic) trainable
      critic_params       : the critic's trainable tensors;  real_params : every tensor the real score reads
      shared  = ONE frozen trunk; the student's own trainable tensors; a frozen copy of them for the real score and a separate
                trainable copy for the critic (torch.func.functional_call, stock attention via CausalWan.bidirectional());
      separate = full deep copies of the model for the real score and the critic."""
    import copy
    if layout == "shared":
        real_p = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
        fake_p = {n: torch.nn.Parameter(q.detach().clone()) for n, q in student.named_parameters() if q.requires_grad}
        cw0 = holder["cw"]

        def real_fwd(*args):
            with cw0.bidirectional():
                return torch.func.functional_call(student, real_p, args)

        def fake_fwd(*args):
            with cw0.bidirectional():
                return torch.func.functional_call(student, fake_p, args)
        frozen = [q for q in student.parameters() if not q.requires_grad]
        return {"real_fwd": real_fwd, "fake_fwd": fake_fwd, "critic_params": list(fake_p.values()),
                "real_params": list(real_p.values()) + frozen, "real_named": sorted(real_p.items()) + [(f"trunk.{i}", q) for i, q in enumerate(frozen)]}
    if layout != "separate":
        raise ValueError(layout)
    holder["cw"].uninstall()
    real_m = copy.deepcopy(student).requires_grad_(False)
    fake_m = copy.deepcopy(student)
    for (n, q), (_, q0) in zip(fake_m.named_parameters(), student.named_parameters()):
        q.requires_grad_(q0.requires_grad)
    holder["cw"] = wk.CausalWan(student)
    holder["copies"] = (real_m, fake_m)
    return {"real_fwd": real_m, "fake_fwd": fake_m, "critic_params": [q for q in fake_m.parameters() if q.requires_grad],
            "real_params": list(real_m.parameters()), "real_named": list(real_m.named_parameters())}


def tensors_sha(named):
    import hashlib
    h = hashlib.sha256()
    for n, t in named:
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.int16)
        h.update(str(n).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def finite(*vals):
    return all(v is not None and math.isfinite(float(v)) for v in vals)
