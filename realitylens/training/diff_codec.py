"""Differentiable causal LightTAE v2 encode/decode/SR-decode & gradient-checkpointed VACE trajectory forward."""
from __future__ import annotations

import torch
from diffusers import WanVACETransformer3DModel

import live_step1 as L
from realitylens.engine.codec import StreamLightTAE, _MemBlock, _TGrow, _TPool
from realitylens.engine.weights import chunk_ticks


def encode_clip_differentiable(tae: StreamLightTAE, x_m11: torch.Tensor) -> torch.Tensor:
    """Differentiable causal 5-chunk encoding matching `StreamLightTAE.encode` bit-for-bit.

    `x_m11`: `[1, 3, 17, H, W]` in `[-1, 1]` -> `[5, 16, H/8, W/8]` normalized latents (float32).
    """
    x01 = x_m11[0].permute(1, 0, 2, 3).float().add(1.0).mul(0.5).clamp(0.0, 1.0)
    x01 = x01.to(tae.encoder[0].weight.dtype)
    mem = {}
    outs = []
    for k in range(5):
        ticks = chunk_ticks(k)
        work = x01[ticks]
        if k == 0 and work.shape[0] == 1:
            work = work.repeat(4, 1, 1, 1)
        cur_T = work.shape[0]
        for idx, b in enumerate(tae.encoder):
            if isinstance(b, _MemBlock):
                prev = mem.get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    mem[idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    mem[idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TPool):
                work = b(work)
                cur_T //= b.stride
            else:
                work = b(work)
        outs.append(work)
    z = torch.cat(outs, dim=0)
    mean = tae.mean[0, :, 0]
    inv_std = tae.inv_std[0, :, 0]
    return (z.float() - mean) * inv_std


def decode_clip_differentiable(tae: StreamLightTAE, z_norm: torch.Tensor) -> torch.Tensor:
    """Differentiable causal 5-chunk decoding matching `StreamLightTAE.decode` bit-for-bit."""
    mean = tae.mean[0, :, 0]
    std = tae.std[0, :, 0]
    z_raw_all = (z_norm.float() * std + mean).to(tae.decoder[1].weight.dtype)
    mem = {}
    outs = []
    for k in range(5):
        work = z_raw_all[k:k + 1]
        cur_T = 1
        for idx, b in enumerate(tae.decoder):
            if isinstance(b, _MemBlock):
                prev = mem.get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    mem[idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    mem[idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TGrow):
                work = b(work)
                cur_T *= b.stride
            else:
                work = b(work)
        if k == 0:
            work = work[-1:]
        outs.append(work.float())
    return torch.cat(outs, dim=0)


def decode_clip_sr_differentiable(tae: StreamLightTAE, z_norm: torch.Tensor, out_hw=(480, 832)) -> torch.Tensor:
    """Differentiable causal 5-chunk decoding + `ResidualSRHead` matching `StreamLightTAE.decode` bit-for-bit."""
    mean = tae.mean[0, :, 0]
    std = tae.std[0, :, 0]
    z_raw_all = (z_norm.float() * std + mean).to(tae.decoder[1].weight.dtype)
    mem = {}
    outs = []
    last_idx = len(tae.decoder) - 1
    for k in range(5):
        work = z_raw_all[k:k + 1]
        cur_T = 1
        feat_pre = None
        for idx, b in enumerate(tae.decoder):
            if idx == last_idx:
                feat_pre = work
            if isinstance(b, _MemBlock):
                prev = mem.get(idx)
                if cur_T == 1:
                    past = torch.zeros_like(work) if prev is None else prev
                    mem[idx] = work
                else:
                    p0 = torch.zeros_like(work[:1]) if prev is None else prev
                    past = torch.cat([p0, work[:-1]], dim=0)
                    mem[idx] = work[-1:]
                work = b(work, past)
            elif isinstance(b, _TGrow):
                work = b(work)
                cur_T *= b.stride
            else:
                work = b(work)
        if k == 0:
            work = work[-1:]
            feat_pre = feat_pre[-1:]
        if tae.sr_head is not None:
            work = tae.sr_head(feat_pre, work, out_hw)
        outs.append(work.float())
    return torch.cat(outs, dim=0)


def forward_vace_split(
    tf: WanVACETransformer3DModel,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    control_hidden_states: torch.Tensor | None,
    control_scale: torch.Tensor,
    cached_hints: list[torch.Tensor] | None = None,
    use_ckpt: bool = False,
):
    """Gradient-checkpointable VACE + base block forward for 2-step end-to-end distillation."""
    batch_size, _, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = tf.config.patch_size
    ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
    rotary_emb = tf.rope(hidden_states)
    hs_in = tf.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
    temb, timestep_proj, enc_hs, _ = tf.condition_embedder(timestep, encoder_hidden_states, None)
    timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if cached_hints is None:
        c_hs = tf.vace_patch_embedding(control_hidden_states).flatten(2).transpose(1, 2)
        scaled_hints = []
        for bi, block in enumerate(tf.vace_blocks):
            if use_ckpt:
                hint, c_hs = torch.utils.checkpoint.checkpoint(
                    block, hs_in, enc_hs, c_hs, timestep_proj, rotary_emb, use_reentrant=False
                )
            else:
                hint, c_hs = block(hs_in, enc_hs, c_hs, timestep_proj, rotary_emb)
            scaled_hints.append(hint * control_scale[bi])
    else:
        scaled_hints = cached_hints

    hs = hs_in
    vace_layers = tf.config.vace_layers
    for i, block in enumerate(tf.blocks):
        if use_ckpt:
            hs = torch.utils.checkpoint.checkpoint(
                block, hs, enc_hs, timestep_proj, rotary_emb, use_reentrant=False
            )
        else:
            hs = block(hs, enc_hs, timestep_proj, rotary_emb)
        if i in vace_layers:
            hs = hs + scaled_hints[vace_layers.index(i)]

    shift, scale = (tf.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    hs = (tf.norm_out(hs.float()) * (1 + scale) + shift).type_as(hs)
    hs = tf.proj_out(hs)
    hs = hs.reshape(batch_size, ppf, pph, ppw, p_t, p_h, p_w, -1)
    hs = hs.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
    return hs, scaled_hints


def run_2step_student(tf, x_init, eps1, ctx, text, scales, prev_clean=None, use_ckpt=True, dtype=torch.bfloat16) -> torch.Tensor:
    """Exact differentiable 2-step (1000 -> 522) trajectory with optional RePaint prefix anchoring."""
    s0, s1 = L.causvid_sigma(1000), L.causvid_sigma(522)
    t0 = torch.tensor([1000], dtype=torch.long, device=x_init.device)
    t1 = torch.tensor([522], dtype=torch.long, device=x_init.device)
    v0, _ = forward_vace_split(tf, x_init, t0, text, ctx, scales, cached_hints=None, use_ckpt=use_ckpt)
    x0_mid = x_init.float() - s0 * v0.float()
    if prev_clean is not None:
        x0_mid = torch.cat([prev_clean.float(), x0_mid[:, :, 1:]], dim=2)
    x1 = ((1.0 - s1) * x0_mid + s1 * eps1.float()).to(dtype)
    v1, _ = forward_vace_split(tf, x1, t1, text, ctx, scales, cached_hints=None, use_ckpt=use_ckpt)
    return x1.float() - s1 * v1.float()
