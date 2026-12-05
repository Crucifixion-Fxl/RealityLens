"""Frame-wise KV-cached Causal Forcing++ (CF2) streaming engine (alternative engine for low single-chunk latency)."""
from __future__ import annotations

import contextlib
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import WanVACETransformer3DModel

try:
    from flash_attn import flash_attn_func

    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False

from realitylens.engine.codec import ControlPackerRT
from realitylens.engine.fp8 import ConstCrossAttnProcessor, FP8Linear
from realitylens.engine.weights import chunk_ticks, num_chunks

CF_SHIFT = 5.0
CF_FIRST_STEPS = (1000, 750, 500, 250)
CF_LATER_STEPS = (1000, 500)


def cf_table(shift: float = CF_SHIFT):
    sigmas = torch.linspace(1.0, 0.0, 1001)[:-1]
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    return sigmas, sigmas * 1000.0


def cf_warp(steps, shift: float = CF_SHIFT):
    _, timesteps = cf_table(shift)
    table = torch.cat((timesteps, torch.zeros(1)))
    return [float(table[1000 - int(t)]) for t in steps]


def cf_sigma(t: float, shift: float = CF_SHIFT) -> float:
    sigmas, timesteps = cf_table(shift)
    return float(sigmas[torch.argmin((timesteps - float(t)).abs())])


def rotary_for_035(rope, positions: list[int], pph: int, ppw: int, dtype: torch.dtype = torch.bfloat16):
    d = rope.attention_head_dim
    split_sizes = [d - 2 * (d // 3), d // 3, d // 3]
    pos = torch.as_tensor(positions, dtype=torch.long, device=rope.freqs_cos.device)
    n = pos.numel()
    out = []
    for tab in (rope.freqs_cos, rope.freqs_sin):
        f, h, w = tab.split(split_sizes, dim=1)
        ff = f[pos].view(n, 1, 1, -1).expand(n, pph, ppw, -1)
        hh = h[:pph].view(1, pph, 1, -1).expand(n, pph, ppw, -1)
        ww = w[:ppw].view(1, 1, ppw, -1).expand(n, pph, ppw, -1)
        out.append(torch.cat([ff, hh, ww], dim=-1).reshape(1, n * pph * ppw, 1, -1))
    return out[0][..., 0::2].to(dtype).contiguous(), out[1][..., 1::2].to(dtype).contiguous()


def apply_rotary(x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor) -> torch.Tensor:
    x_pair = x.unflatten(-1, (-1, 2))
    x1, x2 = x_pair[..., 0], x_pair[..., 1]
    c = cos_half.to(x.dtype)
    s = sin_half.to(x.dtype)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class FastStreamState:
    def __init__(self, n_layers: int, sink: int = 1, window: int = 4, rope: str = "cache"):
        self.n_layers = n_layers
        self.sink = int(sink)
        self.window = int(window)
        self.cap = self.sink + self.window
        self.rope = rope
        self.mode = None
        self.pph = self.ppw = None
        self.append = False
        self.rot_cur = None
        self.rot_hist = None
        self._rot_cache = {}
        self.reset()

    def reset(self):
        self.k = [None] * self.n_layers
        self.v = [None] * self.n_layers
        self.krot = [None] * self.n_layers
        self.vwork = [None] * self.n_layers
        self.hist_len = [0] * self.n_layers
        self.krot_dirty = [True] * self.n_layers
        self.pos = []
        self.next_pos = 0

    def planes_cached(self) -> int:
        return len(self.pos)

    def ensure_buffers(self, layer: int, b: int, tpp: int, heads: int, dim: int, device, dtype):
        if self.k[layer] is not None and self.k[layer].shape == (b, self.cap * tpp, heads, dim):
            return
        self.k[layer] = torch.empty((b, self.cap * tpp, heads, dim), device=device, dtype=dtype)
        self.v[layer] = torch.empty((b, self.cap * tpp, heads, dim), device=device, dtype=dtype)
        self.krot[layer] = torch.empty((b, (self.cap + 1) * tpp, heads, dim), device=device, dtype=dtype)
        self.vwork[layer] = torch.empty((b, (self.cap + 1) * tpp, heads, dim), device=device, dtype=dtype)
        self.hist_len[layer] = 0
        self.krot_dirty[layer] = True

    def store(self, layer: int, k: torch.Tensor, v: torch.Tensor, tpp: int):
        m = self.hist_len[layer]
        kb, vb = self.k[layer], self.v[layer]
        if m < self.cap:
            kb[:, m * tpp:(m + 1) * tpp].copy_(k)
            vb[:, m * tpp:(m + 1) * tpp].copy_(v)
            self.hist_len[layer] = m + 1
        else:
            s0 = self.sink * tpp
            tail = (self.window - 1) * tpp
            if tail > 0:
                kb[:, s0:s0 + tail].copy_(kb[:, s0 + tpp:s0 + tpp + tail].clone())
                vb[:, s0:s0 + tail].copy_(vb[:, s0 + tpp:s0 + tpp + tail].clone())
            kb[:, (self.cap - 1) * tpp:self.cap * tpp].copy_(k)
            vb[:, (self.cap - 1) * tpp:self.cap * tpp].copy_(v)
        self.krot_dirty[layer] = True


class FastStreamSelfAttnProcessor:
    """Zero-allocation causal self-attention with static KV-cache and FlashAttention-2."""

    def __init__(self, state: FastStreamState, layer: int):
        self.state = state
        self.layer = layer

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None, **kw):
        st = self.state
        if st.mode is None:
            raise RuntimeError("CausalVACE: call via step() or commit(), not bare model()")
        if getattr(attn, "fused_projections", False):
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q, k = attn.norm_q(q), attn.norm_k(k)
        q, k, v = (u.unflatten(2, (attn.heads, -1)) for u in (q, k, v))
        tpp = st.pph * st.ppw
        if q.shape[1] != tpp:
            raise RuntimeError(f"Expected 1 latent plane ({tpp} tokens), got {q.shape[1]}")

        cos, sin = st.rot_cur
        qr = apply_rotary(q, cos, sin)
        kr = apply_rotary(k, cos, sin)

        m = st.planes_cached()
        b, _, h, d = q.shape
        if st.mode == "grad":
            if m == 0:
                kk, vv = kr, v
            else:
                hk = st.k[self.layer][:, :m * tpp].detach()
                if st.rope == "cache":
                    hk = apply_rotary(hk, *st.rot_hist)
                hv = st.v[self.layer][:, :m * tpp].detach()
                kk = torch.cat([hk, kr], dim=1)
                vv = torch.cat([hv, v], dim=1)
            o = F.scaled_dot_product_attention(qr.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2))
            o = o.transpose(1, 2).flatten(2, 3).type_as(q)
        else:
            st.ensure_buffers(self.layer, b, tpp, h, d, q.device, q.dtype)
            krot_buf, v_buf = st.krot[self.layer], st.vwork[self.layer]
            if m > 0:
                if st.krot_dirty[self.layer]:
                    hk = st.k[self.layer][:, :m * tpp]
                    krot_buf[:, :m * tpp].copy_(apply_rotary(hk, *st.rot_hist) if st.rope == "cache" else hk)
                    v_buf[:, :m * tpp].copy_(st.v[self.layer][:, :m * tpp])
                    st.krot_dirty[self.layer] = False
                krot_buf[:, m * tpp:(m + 1) * tpp].copy_(kr)
                v_buf[:, m * tpp:(m + 1) * tpp].copy_(v)
                kk = krot_buf[:, :(m + 1) * tpp]
                vv = v_buf[:, :(m + 1) * tpp]
            else:
                kk, vv = kr, v
            if st.append:
                st.store(self.layer, (k if st.rope == "cache" else kr).detach(), v.detach(), tpp)
            if HAS_FLASH_ATTN and qr.dtype in (torch.float16, torch.bfloat16):
                o = flash_attn_func(qr, kk, vv).flatten(2, 3)
            else:
                o = F.scaled_dot_product_attention(qr.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2))
                o = o.transpose(1, 2).flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](o))


class CausalVACE:
    def __init__(self, model: WanVACETransformer3DModel, sink: int = 1, window: int = 4, rope: str = "cache",
                 fast_cross_attn: bool = True):
        self.model = model
        self.layers = list(model.blocks) + list(getattr(model, "vace_blocks", []))
        self.state = FastStreamState(len(self.layers), sink=sink, window=window, rope=rope)
        self._orig1, self._orig2 = [], []
        for i, blk in enumerate(self.layers):
            self._orig1.append(blk.attn1.processor)
            blk.attn1.processor = FastStreamSelfAttnProcessor(self.state, i)
            self._orig2.append(blk.attn2.processor)
            if fast_cross_attn:
                blk.attn2.processor = ConstCrossAttnProcessor(blk.attn2.processor)
        self.patch = tuple(model.config.patch_size)
        assert self.patch[0] == 1

    def optimize_inference(self, fp8: bool = False, compile_blocks: bool = False):
        device = next(self.model.parameters()).device
        dtype = self.model.patch_embedding.weight.dtype
        for blk in self.layers:
            a = blk.attn1
            if not getattr(a, "fused_projections", False):
                w = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight], dim=0)
                b = torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias], dim=0) if a.to_q.bias is not None else None
                a.to_qkv = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device=device, dtype=dtype)
                with torch.no_grad():
                    a.to_qkv.weight.copy_(w)
                    if b is not None:
                        a.to_qkv.bias.copy_(b)
                del a.to_q, a.to_k, a.to_v
                a.fused_projections = True
            if fp8:
                blk.ffn.net[0].proj = FP8Linear(blk.ffn.net[0].proj).to(device)
                blk.ffn.net[2] = FP8Linear(blk.ffn.net[2]).to(device)
                a.to_qkv = FP8Linear(a.to_qkv).to(device)
                a.to_out[0] = FP8Linear(a.to_out[0]).to(device)
            if compile_blocks:
                blk.ffn = torch.compile(blk.ffn, mode="default")
                if fp8:
                    a.to_qkv = torch.compile(a.to_qkv, mode="default")
                    a.to_out[0] = torch.compile(a.to_out[0], mode="default")
        torch.cuda.empty_cache()

    def reset(self):
        self.state.reset()

    def _get_rot(self, positions: tuple[int, ...], pph: int, ppw: int):
        key = (positions, pph, ppw)
        val = self.state._rot_cache.get(key)
        if val is None:
            dt = self.model.patch_embedding.weight.dtype
            val = rotary_for_035(self.model.rope, list(positions), pph, ppw, dtype=dt)
            self.state._rot_cache[key] = val
        return val

    @contextlib.contextmanager
    def _stream(self, mode: str, append: bool, hidden_states: torch.Tensor):
        st = self.state
        _, _, n, h, w = hidden_states.shape
        if n != 1:
            raise ValueError(f"CausalVACE requires 1 latent plane, got {n}")
        st.pph, st.ppw = h // self.patch[1], w // self.patch[2]
        m = st.planes_cached()
        cur_pos = m if st.rope == "cache" else st.next_pos
        st.rot_cur = self._get_rot((cur_pos,), st.pph, st.ppw)
        st.rot_hist = self._get_rot(tuple(range(m)), st.pph, st.ppw) if (st.rope == "cache" and m > 0) else None
        st.mode, st.append = mode, append
        try:
            yield
        finally:
            st.mode, st.append = None, False

    def step(self, **kwargs) -> torch.Tensor:
        with self._stream("cache", False, kwargs["hidden_states"]):
            return self.model(**kwargs, return_dict=False)[0]

    @contextlib.contextmanager
    def differentiable_step(self, **kwargs):
        with self._stream("grad", False, kwargs["hidden_states"]):
            yield self.model(**kwargs, return_dict=False)[0]

    def commit(self, **kwargs) -> torch.Tensor:
        with self._stream("cache", True, kwargs["hidden_states"]):
            out = self.model(**kwargs, return_dict=False)[0]
        self.state.pos.append(self.state.next_pos)
        while len(self.state.pos) > self.state.cap:
            self.state.pos.pop(self.state.sink)
        self.state.next_pos += 1
        return out


class RealTimeVACE:
    """KV-cached frame-wise CF++ streaming engine."""

    def __init__(
        self,
        model: WanVACETransformer3DModel,
        stream_vae,
        wh: tuple[int, int] = (640, 368),
        scale: float = 1.15,
        sink: int = 1,
        window: int = 4,
        shift: float = CF_SHIFT,
        first_steps=CF_FIRST_STEPS,
        later_steps=CF_LATER_STEPS,
        fp8: bool = False,
        compile_blocks: bool = False,
        text_embed: torch.Tensor | None = None,
    ):
        self.model = model
        self.vs = stream_vae
        self.device = torch.device("cuda")
        self.dtype = model.patch_embedding.weight.dtype
        self.wh = tuple(wh)
        self.scale = float(scale)
        self.shift = float(shift)
        self.cv = CausalVACE(model, sink=sink, window=window, rope="cache", fast_cross_attn=True)
        self.cv.optimize_inference(fp8=fp8, compile_blocks=compile_blocks)
        self.packer = ControlPackerRT(stream_vae, self.wh)
        self.packer.precompute_zero(64)
        self.scales = torch.full((len(model.config.vace_layers),), self.scale, dtype=self.dtype, device=self.device)
        self.first_t = cf_warp(first_steps, shift)
        self.later_t = cf_warp(later_steps, shift)
        self.first_s = [cf_sigma(t, shift) for t in self.first_t]
        self.later_s = [cf_sigma(t, shift) for t in self.later_t]
        self.text = text_embed.to(device=self.device, dtype=self.dtype) if text_embed is not None else torch.zeros(
            (1, 1, model.config.text_dim), dtype=self.dtype, device=self.device
        )
        self._t_cache = {}
        self._t_zero = torch.zeros((1,), dtype=torch.float32, device=self.device)

    def _tt(self, t: float) -> torch.Tensor:
        if t not in self._t_cache:
            self._t_cache[t] = torch.tensor([float(t)], dtype=torch.float32, device=self.device)
        return self._t_cache[t]

    def reset(self):
        self.cv.reset()
        self.vs.reset()

    @torch.inference_mode()
    def generate_chunk(
        self,
        k: int,
        rgb_u8_gpu: torch.Tensor,
        coverage_gpu: torch.Tensor,
        noise_id: int = 0,
        commit: bool = True,
        timer: bool = False,
    ):
        h, w = self.wh[1] // 8, self.wh[0] // 8
        if timer:
            torch.cuda.synchronize()
            t0 = perf_counter()
        ctx = self.packer.pack_gpu(k, rgb_u8_gpu, coverage_gpu)
        if timer:
            torch.cuda.synchronize()
            t1 = perf_counter()

        seed_k = noise_id * 1_000_003 + k
        g = torch.Generator().manual_seed(seed_k)
        x = torch.randn((1, 16, 1, h, w), generator=g).to(device=self.device, dtype=self.dtype)
        ts = self.first_t if k == 0 else self.later_t
        sigmas = self.first_s if k == 0 else self.later_s

        x0 = None
        for i, (t, s) in enumerate(zip(ts, sigmas)):
            v = self.cv.step(
                hidden_states=x, timestep=self._tt(t), encoder_hidden_states=self.text,
                control_hidden_states=ctx, control_hidden_states_scale=self.scales,
            )
            x0 = (x.float() - s * v.float()).to(v.dtype)
            if i + 1 < len(ts):
                nxt = sigmas[i + 1]
                g_r = torch.Generator().manual_seed(2**31 + 8 * seed_k + 1 + i)
                eps = torch.randn(x0.shape, generator=g_r).to(device=self.device, dtype=x0.dtype)
                x = ((1.0 - nxt) * x0.float() + nxt * eps.float()).to(eps.dtype)

        if timer:
            torch.cuda.synchronize()
            t2 = perf_counter()

        rgb_m11 = self.vs.decode(x0)
        out_u8 = rgb_m11[0].permute(1, 2, 3, 0).add(1.0).mul(127.5).round().byte().cpu().numpy()

        if timer:
            torch.cuda.synchronize()
            t3 = perf_counter()

        if commit:
            self.cv.commit(
                hidden_states=x0, timestep=self._t_zero, encoder_hidden_states=self.text,
                control_hidden_states=ctx, control_hidden_states_scale=self.scales,
            )
        if timer:
            torch.cuda.synchronize()
            t4 = perf_counter()
            row = dict(
                chunk=k, frames=int(len(out_u8)), steps=len(ts),
                enc_ms=round((t1 - t0) * 1e3, 2),
                denoise_ms=round((t2 - t1) * 1e3, 2),
                dec_ms=round((t3 - t2) * 1e3, 2),
                commit_ms=round((t4 - t3) * 1e3, 2),
                total_ms=round((t4 - t0) * 1e3, 2),
            )
        else:
            row = None
        return out_u8, x0, row

    @torch.inference_mode()
    def run_sequence(self, rgb_u8: np.ndarray, coverage: np.ndarray, control: str = "buffered",
                     noise_id: int = 0, timer: bool = True):
        self.reset()
        n = len(rgb_u8)
        n_c = num_chunks(n)
        out_wh = getattr(self.vs, "out_wh", None) or self.wh
        out = np.zeros((n, out_wh[1], out_wh[0], 3), np.uint8)
        rows = []
        for k in range(n_c):
            ticks = chunk_ticks(k)
            src = [min(t, n - 1) for t in ticks]
            if control == "held":
                src = [src[0]] * len(src)
            elif control == "half" and len(src) == 4:
                src = [src[0], src[0], src[2], src[2]]
            rgb_g = torch.from_numpy(np.ascontiguousarray(rgb_u8[src])).to(self.device)
            cov_g = torch.from_numpy(np.ascontiguousarray(coverage[src])).to(self.device)
            frames, _, row = self.generate_chunk(k, rgb_g, cov_g, noise_id=noise_id, commit=(k + 1 < n_c), timer=timer)
            keep = [i for i, t in enumerate(ticks) if t < n]
            out[[ticks[i] for i in keep]] = frames[keep]
            if row is not None:
                rows.append(row)
        return out, rows
