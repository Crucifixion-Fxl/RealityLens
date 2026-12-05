"""Real-time chunked streaming CausVid engine with full-model torch.compile, FP8, RePaint anchoring, and SR-832."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from diffusers import WanVACETransformer3DModel

import live_step1 as L
from realitylens.engine.codec import ControlPackerRT
from realitylens.engine.fp8 import (
    CompiledBidirSelfAttnProcessor,
    ConstCrossAttnProcessor,
    FP8Linear,
    photographic_finish_gpu,
)
from realitylens.engine.weights import chunk_ticks, num_chunks, streaming_window_plan


class _SplitCausVid(nn.Module):
    """Split WanVACETransformer3DModel forward supporting optional VACE-hint reuse."""

    def __init__(self, tf: WanVACETransformer3DModel):
        super().__init__()
        self.tf = tf

    def forward_full(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states, control_scale):
        tf = self.tf
        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = tf.config.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
        rotary_emb = tf.rope(hidden_states)
        hs_in = tf.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        c_hs = tf.vace_patch_embedding(control_hidden_states).flatten(2).transpose(1, 2)
        temb, timestep_proj, enc_hs, _ = tf.condition_embedder(timestep, encoder_hidden_states, None)
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
        scaled_hints = []
        for bi, block in enumerate(tf.vace_blocks):
            hint, c_hs = block(hs_in, enc_hs, c_hs, timestep_proj, rotary_emb)
            scaled_hints.append(hint * control_scale[bi])
        hs = hs_in
        vace_layers = tf.config.vace_layers
        for i, block in enumerate(tf.blocks):
            hs = block(hs, enc_hs, timestep_proj, rotary_emb)
            if i in vace_layers:
                hs = hs + scaled_hints[vace_layers.index(i)]
        shift, scale = (tf.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        hs = (tf.norm_out(hs.float()) * (1 + scale) + shift).type_as(hs)
        hs = tf.proj_out(hs)
        hs = hs.reshape(batch_size, ppf, pph, ppw, p_t, p_h, p_w, -1)
        hs = hs.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return hs, scaled_hints

    def forward_reuse(self, hidden_states, timestep, encoder_hidden_states, scaled_hints):
        tf = self.tf
        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = tf.config.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
        rotary_emb = tf.rope(hidden_states)
        hs = tf.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        temb, timestep_proj, enc_hs, _ = tf.condition_embedder(timestep, encoder_hidden_states, None)
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
        vace_layers = tf.config.vace_layers
        for i, block in enumerate(tf.blocks):
            hs = block(hs, enc_hs, timestep_proj, rotary_emb)
            if i in vace_layers:
                hs = hs + scaled_hints[vace_layers.index(i)]
        shift, scale = (tf.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        hs = (tf.norm_out(hs.float()) * (1 + scale) + shift).type_as(hs)
        hs = tf.proj_out(hs)
        hs = hs.reshape(batch_size, ppf, pph, ppw, p_t, p_h, p_w, -1)
        hs = hs.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return hs


class StreamingCausVidRT:
    """Real-time chunked streaming CausVid engine with full-model torch.compile + FP8 + LightTAE v2 / SR-832."""

    def __init__(
        self,
        model: WanVACETransformer3DModel,
        stream_vae,
        wh: tuple[int, int] = (640, 368),
        scale: float = 1.3,
        timesteps: tuple[int, ...] = (1000, 522),
        win_latents: int = 5,
        overlap_latents: int = 1,
        fp8: bool = True,
        compile_model: bool = True,
        vace_reuse: bool = False,
        tone_finish: bool = True,
        text_embed: torch.Tensor | None = None,
    ):
        self.raw_model = model
        self.vs = stream_vae
        self.device = torch.device("cuda")
        self.dtype = model.patch_embedding.weight.dtype
        self.wh = tuple(wh)
        self.scale = float(scale)
        self.timesteps = tuple(int(t) for t in timesteps)
        self.sigmas = [L.causvid_sigma(t) for t in self.timesteps]
        self.win_latents = int(win_latents)
        self.overlap_latents = int(overlap_latents)
        self.vace_reuse = bool(vace_reuse)
        self.tone_finish = bool(tone_finish)

        layers = list(model.blocks) + list(getattr(model, "vace_blocks", []))
        for blk in layers:
            blk.attn1.processor = CompiledBidirSelfAttnProcessor()
            blk.attn2.processor = ConstCrossAttnProcessor(blk.attn2.processor)
            a = blk.attn1
            if not getattr(a, "fused_projections", False):
                w = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight], dim=0)
                b = torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias], dim=0) if a.to_q.bias is not None else None
                a.to_qkv = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device=self.device, dtype=self.dtype)
                with torch.no_grad():
                    a.to_qkv.weight.copy_(w)
                    if b is not None:
                        a.to_qkv.bias.copy_(b)
                del a.to_q, a.to_k, a.to_v
                a.fused_projections = True
            if fp8:
                blk.ffn.net[0].proj = FP8Linear(blk.ffn.net[0].proj).to(self.device)
                blk.ffn.net[2] = FP8Linear(blk.ffn.net[2]).to(self.device)
                a.to_qkv = FP8Linear(a.to_qkv).to(self.device)
                a.to_out[0] = FP8Linear(a.to_out[0]).to(self.device)
        torch.cuda.empty_cache()

        if compile_model and getattr(stream_vae, "sr_head", None) is not None:
            stream_vae.sr_head = torch.compile(stream_vae.sr_head, mode="default")
        if self.vace_reuse:
            self._split = _SplitCausVid(model)
            self._fn_full = torch.compile(self._split.forward_full, mode="default") if compile_model else self._split.forward_full
            self._fn_reuse = torch.compile(self._split.forward_reuse, mode="default") if compile_model else self._split.forward_reuse
            self.model = None
        else:
            self.model = torch.compile(model, mode="default") if compile_model else model
            self._fn_full = self._fn_reuse = None
        self.packer = ControlPackerRT(stream_vae, self.wh)
        self.packer.precompute_zero(64)
        self.scales = torch.full((len(model.config.vace_layers),), self.scale, dtype=self.dtype, device=self.device)
        if text_embed is not None:
            self.text = text_embed.to(device=self.device, dtype=self.dtype)
        else:
            self.text = torch.zeros((1, 1, model.config.text_dim), dtype=self.dtype, device=self.device)
        self._t_tensors = [torch.tensor([int(t)], dtype=torch.long, device=self.device) for t in self.timesteps]
        self.reset()

    def reset(self):
        self.vs.reset()
        self._ctx_hist: list[torch.Tensor] = []
        self._lat_hist: list[torch.Tensor] = []

    @torch.inference_mode()
    def warmup(self):
        """Compile and warm up Inductor/Triton graphs for the fixed `win_latents` shape."""
        lh, lw = self.wh[1] // 8, self.wh[0] // 8
        x = torch.zeros((1, 16, self.win_latents, lh, lw), device=self.device, dtype=self.dtype)
        ctx = torch.zeros((1, 96, self.win_latents, lh, lw), device=self.device, dtype=self.dtype)
        for _ in range(2):
            if self.vace_reuse:
                _, hints = self._fn_full(x, self._t_tensors[0], self.text, ctx, self.scales)
                _ = self._fn_reuse(x, self._t_tensors[-1], self.text, hints)
            else:
                _ = self.model(
                    hidden_states=x, timestep=self._t_tensors[0], encoder_hidden_states=self.text,
                    control_hidden_states=ctx, control_hidden_states_scale=self.scales, return_dict=False,
                )[0]
        torch.cuda.synchronize()

    @torch.inference_mode()
    def encode_plane(self, k: int, rgb_u8_gpu: torch.Tensor, coverage_gpu: torch.Tensor) -> torch.Tensor:
        ctx = self.packer.pack_gpu(k, rgb_u8_gpu, coverage_gpu)
        self._ctx_hist.append(ctx)
        return ctx

    @torch.inference_mode()
    def denoise_and_decode_window(
        self,
        win_idx: int,
        st: int,
        en: int,
        emit_from: int,
        noise_id: int = 0,
        timer: bool = False,
    ):
        lh, lw = self.wh[1] // 8, self.wh[0] // 8
        if timer:
            torch.cuda.synchronize()
            t0 = perf_counter()

        ctx_win = torch.cat(self._ctx_hist[st:en], dim=2)
        n_pin = emit_from - st
        planes_noise = []
        for p_idx in range(st, en):
            g = torch.Generator().manual_seed(noise_id * 1_000_003 + p_idx)
            planes_noise.append(torch.randn((1, 16, 1, lh, lw), generator=g))
        x = torch.cat(planes_noise, dim=2).to(device=self.device, dtype=self.dtype)

        prev_clean = torch.cat(self._lat_hist[st:emit_from], dim=2) if n_pin > 0 else None

        x0 = None
        cached_hints = None
        for si, (t_t, sig) in enumerate(zip(self._t_tensors, self.sigmas)):
            if n_pin > 0 and si > 0:
                g_p = torch.Generator().manual_seed(noise_id * 10007 + win_idx * 97 + si)
                eps_p = torch.randn(prev_clean.shape, generator=g_p).to(device=self.device, dtype=self.dtype)
                x[:, :, :n_pin] = ((1.0 - sig) * prev_clean.float() + sig * eps_p.float()).to(self.dtype)

            if self.vace_reuse:
                if si == 0:
                    v, cached_hints = self._fn_full(x, t_t, self.text, ctx_win, self.scales)
                else:
                    v = self._fn_reuse(x, t_t, self.text, cached_hints)
            else:
                v = self.model(
                    hidden_states=x, timestep=t_t, encoder_hidden_states=self.text,
                    control_hidden_states=ctx_win, control_hidden_states_scale=self.scales,
                    return_dict=False,
                )[0]
            x0 = (x.float() - sig * v.float()).to(self.dtype)

            if n_pin > 0:
                x0[:, :, :n_pin] = prev_clean

            if si + 1 < len(self.timesteps):
                nxt = self.sigmas[si + 1]
                g_r = torch.Generator().manual_seed(2**31 + noise_id * 1000 + win_idx * 17 + si)
                eps = torch.randn(x0.shape, generator=g_r).to(device=self.device, dtype=self.dtype)
                x = ((1.0 - nxt) * x0.float() + nxt * eps.float()).to(self.dtype)

        if timer:
            torch.cuda.synchronize()
            t1 = perf_counter()

        decoded_chunks = []
        for p_idx in range(emit_from, en):
            lat_p = x0[:, :, (p_idx - st):(p_idx - st + 1)].clone()
            self._lat_hist.append(lat_p)
            rgb_m11 = self.vs.decode(lat_p)
            if self.tone_finish:
                u8 = photographic_finish_gpu(rgb_m11)
            else:
                u8 = rgb_m11[0].permute(1, 2, 3, 0).add(1.0).mul(127.5).round().byte().cpu().numpy()
            decoded_chunks.append(u8)
        out_u8 = np.concatenate(decoded_chunks, axis=0)

        if timer:
            torch.cuda.synchronize()
            t2 = perf_counter()
            row = dict(
                window=win_idx, latents=[st, en], emitted_latents=[emit_from, en],
                frames=int(len(out_u8)), steps=len(self.timesteps),
                denoise_ms=round((t1 - t0) * 1e3, 2),
                dec_ms=round((t2 - t1) * 1e3, 2),
            )
        else:
            row = None
        return out_u8, row

    @torch.inference_mode()
    def run_sequence(self, rgb_u8: np.ndarray, coverage: np.ndarray, control: str = "half",
                     noise_id: int = 0, timer: bool = True):
        self.reset()
        n = len(rgb_u8)
        n_lat = num_chunks(n)
        plan = streaming_window_plan(n_lat, self.win_latents, self.overlap_latents)
        out_wh = getattr(self.vs, "out_wh", None) or self.wh
        out = np.zeros((n, out_wh[1], out_wh[0], 3), np.uint8)
        rows = []
        encoded_upto = 0
        for wi, (st, en, emit_from) in enumerate(plan):
            if timer:
                torch.cuda.synchronize()
                t_e0 = perf_counter()
            while encoded_upto < en:
                ticks = chunk_ticks(encoded_upto)
                src = [min(t, n - 1) for t in ticks]
                if control == "held":
                    src = [src[0]] * len(src)
                elif control == "half" and len(src) == 4:
                    src = [src[0], src[0], src[2], src[2]]
                rgb_g = torch.from_numpy(np.ascontiguousarray(rgb_u8[src])).to(self.device)
                cov_g = torch.from_numpy(np.ascontiguousarray(coverage[src])).to(self.device)
                self.encode_plane(encoded_upto, rgb_g, cov_g)
                encoded_upto += 1
            if timer:
                torch.cuda.synchronize()
                enc_ms = (perf_counter() - t_e0) * 1e3
            frames, row = self.denoise_and_decode_window(wi, st, en, emit_from, noise_id=noise_id, timer=timer)
            emit_ticks = [t for p in range(emit_from, en) for t in chunk_ticks(p)]
            keep = [i for i, t in enumerate(emit_ticks) if t < n]
            out[[emit_ticks[i] for i in keep]] = frames[keep]
            if row is not None:
                row["enc_ms"] = round(enc_ms, 2)
                row["total_ms"] = round(enc_ms + row["denoise_ms"] + row["dec_ms"], 2)
                rows.append(row)
        return out, rows
