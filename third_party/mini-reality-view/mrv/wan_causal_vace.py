"""Live track: frame-wise causal generation with a K/V cache for diffusers' WanVACETransformer3DModel, including OUR VACE
branch (council/PLAN-realook-live.md, Neon review: "extend mrv/wan_causal.py to the VACE transformer; borrow LongLive's
1-frame attention sink plus a sliding window"). A NEW file: mrv/wan_causal.py (the S2 trunk wrapper) is not edited; its
rotary helpers are reused.

Block = ONE latent plane (the Wan VAE's 1 + 4k layout: plane 0 = frame 0, later planes = 4 frames each). Every
self-attention of the model is causal over planes: the 30 base blocks AND the 15 VACE blocks (their attn1 attends over
control tokens; VACE block 0 also adds the noisy-latent tokens, so the branch is cached like the trunk). Cross-attention
(text) and everything else is per token, so only self-attention needs the cache.

History visible to the current plane (per layer, the same for all layers):
  - the first `sink` committed planes of the drive (attention sink; default 1 = the first frame), never evicted;
  - the latest `window` committed planes (sliding window, oldest evicted first);
  - the current plane itself (scratch K/V during its denoising steps; stored once, by commit()).
Rotary time positions:
  - rope="cache" (default, StreamingLLM style): positions WITHIN the cache. The cached planes are 0..m-1 in drive order,
    the current plane is m. Every query-key time distance then stays <= sink + window, inside the 21-latent range the
    model was trained on, however long the drive. Keys are cached un-rotated and rotated per forward (re-rotated only
    when the cache changes).
  - rope="absolute": the plane's index in the drive (CF++ upstream; it keeps counting after an eviction).
  Before the first eviction both rules give the same positions, so they are bit-identical there.

Modes:
  step(...)   one denoising substep of the current plane; nothing stored.
  commit(...) the current plane's FINAL latent (CF++: context_noise 0 = clean, t = 0) is run once more and its K/V are
              appended for every layer; then the plane index advances. Eviction happens here.
  masked(...) one forward over n planes with the equivalent block-causal sink + sliding-window mask, absolute positions
              (reference for the tests: commit outputs == masked outputs of the same planes at the same timestep).
  reset()     drive boundary: cache emptied, plane index 0.
"""
import contextlib

import torch
import torch.nn.functional as F

from mrv.wan_causal import apply_rotary, rotary_for

SINK, WINDOW = 1, 8
MAX_TRAINED_PLANES = 21   # CF++ / Wan 1.3B: 81 frames = 21 latent planes


def visible(n, sink, window):
    """bool [n, n] plane mask: plane i sees plane j iff j <= i and (j < sink or i - j <= window)"""
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    return (j <= i) & ((j < sink) | (i - j <= window))


class StreamState:
    def __init__(s, n_layers, sink=SINK, window=WINDOW, rope="cache"):
        if rope not in ("cache", "absolute"):
            raise ValueError(f"rope must be 'cache' or 'absolute', not {rope!r}")
        if sink < 0 or window < 1:
            raise ValueError("need sink >= 0 and window >= 1")
        s.n_layers, s.sink, s.window, s.rope = n_layers, int(sink), int(window), rope
        s.mode = None
        s.pph = s.ppw = None
        s.append = False
        s.rot_cur = None          # (cos, sin) of the current plane's position
        s.rot_hist = None         # cache rope: (cos, sin) for positions 0..m-1 of the cached planes
        s.masked_planes = None    # masked mode: plane count
        s.reset()

    def reset(s):
        # per layer: ONE concatenated tensor each, [B, m * tokens_per_plane, H, D] (oldest plane first); for cache rope
        # k holds UN-rotated keys and krot the keys rotated at positions 0..m-1 (rebuilt lazily after each commit)
        s.k = [None] * s.n_layers
        s.v = [None] * s.n_layers
        s.krot = [None] * s.n_layers
        s.pos = []                               # absolute plane index of each cached plane (shared by all layers)
        s.appends = [0] * s.n_layers
        s.next_pos = 0

    def planes_cached(s):
        return len(s.pos)

    def store(s, layer, k, v, tpp):
        """append one plane's K/V to a layer, then evict the oldest non-sink plane(s) beyond sink + window"""
        s.k[layer] = k if s.k[layer] is None else torch.cat([s.k[layer], k], dim=1)
        s.v[layer] = v if s.v[layer] is None else torch.cat([s.v[layer], v], dim=1)
        m = s.k[layer].shape[1] // tpp
        if m > s.sink + s.window:
            head, tail = s.sink * tpp, s.window * tpp
            s.k[layer] = torch.cat([s.k[layer][:, :head], s.k[layer][:, -tail:]], dim=1)
            s.v[layer] = torch.cat([s.v[layer][:, :head], s.v[layer][:, -tail:]], dim=1)
        s.krot[layer] = None
        s.appends[layer] += 1


class StreamSelfAttnProcessor:
    """replacement for diffusers' WanAttnProcessor on attn1 (self-attention); same projections / norms / rotary"""

    def __init__(s, state, layer):
        s.state, s.layer = state, layer

    def __call__(s, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None, **kw):
        st = s.state
        if st.mode is None:
            raise RuntimeError("CausalVACE: call through step() / commit() / masked(), not the bare model")
        if getattr(attn, "fused_projections", False):
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q, k = attn.norm_q(q), attn.norm_k(k)
        q, k, v = (t.unflatten(2, (attn.heads, -1)) for t in (q, k, v))      # [B, L, H, D]
        tpp = st.pph * st.ppw
        if st.mode == "masked":
            cos, sin = st.rot_cur
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
            n = st.masked_planes
            plane = torch.arange(n * tpp, device=q.device) // tpp
            mask = visible(n, st.sink, st.window).to(q.device)[plane][:, plane]
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
        else:
            if q.shape[1] != tpp:
                raise RuntimeError("CausalVACE cache mode runs ONE latent plane per forward")
            cos, sin = st.rot_cur
            qr, kr = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
            hist = s._history(tpp)
            if hist is None:
                kk, vv = kr, v
            else:
                kk, vv = torch.cat([hist[0], kr], dim=1), torch.cat([hist[1], v], dim=1)
            o = F.scaled_dot_product_attention(qr.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2))
            if st.append:  # detached; raw keys for cache rope (re-rotated at their new positions), rotated otherwise
                st.store(s.layer, (k if st.rope == "cache" else kr).detach(), v.detach(), tpp)
        o = o.transpose(1, 2).flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](o))

    def _history(s, tpp):
        st = s.state
        if st.k[s.layer] is None:
            return None
        if st.k[s.layer].shape[1] != st.planes_cached() * tpp:
            raise RuntimeError("CausalVACE cache length out of step with the plane list")
        if st.rope == "absolute":
            return st.k[s.layer], st.v[s.layer]
        if st.krot[s.layer] is None:
            st.krot[s.layer] = apply_rotary(st.k[s.layer], *st.rot_hist)
        return st.krot[s.layer], st.v[s.layer]


class CausalVACE:
    """frame-wise causal wrapper of a diffusers WanVACETransformer3DModel (LoRA-wrapped or not). step / commit / masked
    pass their keyword arguments straight to the model (hidden_states, timestep, encoder_hidden_states,
    control_hidden_states, control_hidden_states_scale)."""

    def __init__(s, model, sink=SINK, window=WINDOW, rope="cache"):
        s.model = model
        s.layers = list(model.blocks) + list(getattr(model, "vace_blocks", []))
        s.state = StreamState(len(s.layers), sink, window, rope)
        s._orig = []
        for i, blk in enumerate(s.layers):
            s._orig.append(blk.attn1.processor)
            blk.attn1.processor = StreamSelfAttnProcessor(s.state, i)
        s.patch = tuple(model.config.patch_size)
        if s.patch[0] != 1:
            raise ValueError("one latent plane per block needs a time patch of 1")
        if sink + window + 1 > MAX_TRAINED_PLANES:
            print(f"WARNING: sink {sink} + window {window} + 1 > {MAX_TRAINED_PLANES} trained planes", flush=True)

    def uninstall(s):
        for blk, p in zip(s.layers, s._orig):
            blk.attn1.processor = p

    @contextlib.contextmanager
    def bidirectional(s):
        """the stock processors (full bidirectional attention), e.g. for parity checks; the cache is untouched"""
        mine = [blk.attn1.processor for blk in s.layers]
        s.uninstall()
        try:
            yield s.model
        finally:
            for blk, p in zip(s.layers, mine):
                blk.attn1.processor = p

    def _geom(s, x):
        _, _, n, h, w = x.shape
        s.state.pph, s.state.ppw = h // s.patch[1], w // s.patch[2]
        return n

    def _call(s, kwargs):
        out = s.model(**kwargs, return_dict=False)
        return out[0]

    def step(s, **kwargs):
        return s._run(False, kwargs)

    @contextlib.contextmanager
    def differentiable_step(s, **kwargs):
        """Keep the read-only history and rotary state live through checkpoint recomputation."""
        with s._stream(False, kwargs["hidden_states"]):
            yield s._call(kwargs)

    def commit(s, **kwargs):
        out = s._run(True, kwargs)
        s.state.pos.append(s.state.next_pos)
        while len(s.state.pos) > s.state.sink + s.state.window:
            s.state.pos.pop(s.state.sink)
        s.state.next_pos += 1
        return out

    def current_position(s):
        st = s.state
        return st.planes_cached() if st.rope == "cache" else st.next_pos

    def _run(s, append, kwargs):
        with s._stream(append, kwargs["hidden_states"]):
            return s._call(kwargs)

    @contextlib.contextmanager
    def _stream(s, append, hidden_states):
        st = s.state
        if st.mode is not None:
            raise RuntimeError("CausalVACE stream is already active")
        if s._geom(hidden_states) != 1:
            raise ValueError("step / commit take exactly one latent plane")
        rope = s.model.rope
        m = st.planes_cached()
        st.rot_cur = rotary_for(rope, [s.current_position()], st.pph, st.ppw)
        st.rot_hist = rotary_for(rope, list(range(m)), st.pph, st.ppw) if (st.rope == "cache" and m) else None
        st.mode, st.append = "cache", append
        try:
            yield
        finally:
            st.mode, st.append = None, False

    def masked(s, positions=None, **kwargs):
        """one forward over n planes with the sink + sliding-window block-causal mask (reference path)"""
        st = s.state
        n = s._geom(kwargs["hidden_states"])
        pos = list(range(n)) if positions is None else list(positions)
        if len(pos) != n:
            raise ValueError(f"masked(): {n} planes but {len(pos)} positions")
        st.masked_planes = n
        st.rot_cur = rotary_for(s.model.rope, pos, st.pph, st.ppw)
        st.mode = "masked"
        try:
            return s._call(kwargs)
        finally:
            st.mode = None

    def reset(s):
        s.state.reset()

    def cached_positions(s):
        return list(s.state.pos)

    def appends(s):
        return list(s.state.appends)
