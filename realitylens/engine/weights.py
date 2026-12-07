"""Backbone weight loading and LoRA serialization and merging."""
from __future__ import annotations

import gc
from pathlib import Path

import torch
from diffusers import WanVACETransformer3DModel
from peft import LoraConfig

import live_step1 as L

# Preserve the original import paths for downstream users.
from realitylens.temporal import chunk_ticks, cutoff_tick, num_chunks, streaming_window_plan

TARGET_REGEX_45BLK = r".*(blocks|vace_blocks)\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))$"


def load_backbone_weights(model: WanVACETransformer3DModel, backbone_path: Path, prefer_key: str = "generator_ema") -> int:
    payload = torch.load(backbone_path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(payload, dict):
        if prefer_key in payload:
            state = payload[prefer_key]
        elif "generator" in payload:
            state = payload["generator"]
        else:
            state = payload
    else:
        raise ValueError(f"Unexpected payload in {backbone_path}")
    converted = L.convert_wan_state(state)
    base = L.base_parameters(model)
    L.check_swap_names(base, converted)
    L.swap_backbone(model, converted)
    n = len(converted)
    del payload, state, converted, base
    gc.collect()
    return n


def load_vace_lora(model: WanVACETransformer3DModel, checkpoint_path: Path, merge: bool = True, trainable: bool = False):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    lora_sd = ckpt["lora"]
    sample_a = next(v for k, v in lora_sd.items() if ".lora_A." in k)
    rank = int(sample_a.shape[0])
    alpha = int(ckpt.get("lora_alpha", rank))
    import train_vace_sim as ref

    target_modules = ckpt.get("target_modules", ref.TARGET_MODULES)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=target_modules))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(lora_sd) != set(params):
        raise ValueError(
            f"LoRA mismatch: missing={len(set(params) - set(lora_sd))}, extra={len(set(lora_sd) - set(params))}"
        )
    with torch.no_grad():
        for name, p in params.items():
            if trainable:
                p.data = p.data.float()
            p.copy_(lora_sd[name])
    if merge and not trainable:
        if hasattr(model, "fuse_lora"):
            model.fuse_lora()
            model.unload_lora()
        elif hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
        else:
            for m in model.modules():
                if hasattr(m, "merge"):
                    m.merge()
    if not trainable:
        model.requires_grad_(False)
    return model, ckpt


def save_lora(model: WanVACETransformer3DModel, out_path: Path, meta: dict):
    lora_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.named_parameters() if v.requires_grad}
    torch.save(
        dict(lora=lora_sd, lora_alpha=meta["lora_alpha"], target_modules=meta["target_modules"], meta=meta),
        out_path,
    )
