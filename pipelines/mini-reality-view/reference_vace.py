"""Run the native 24-step Wan VACE sampler with AV2 controls and an optional context LoRA."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import torch
from diffusers import WanVACETransformer3DModel

from backend import ROOT, WAN, DTYPE, codec
import live_step1 as sampler
import train_vace_sim as ref
from vace_aligned import fixed_noise


@torch.inference_mode()
def main(checkpoint=None, contexts_path=ROOT / "contexts.pt", out=ROOT / "unipc.npy"):
    scheduler = WAN / "scheduler/scheduler_config.json"
    expected = "070dc020808eec985634b83015c1596425c264d8fa80afe22aa1e02e9e903e6c"
    if hashlib.sha256(scheduler.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected scheduler configuration at {scheduler}")
    ref.VACE = str(WAN)
    if checkpoint:
        # The upstream loader validates revision, training size, conditioning and all adapter tensors.
        model, digest = sampler.load_vace_with_lora("cuda", DTYPE, checkpoint, size=(512, 288))
        print(f"Native Wan VACE LoRA sha256={digest}", flush=True)
    else:
        model = WanVACETransformer3DModel.from_pretrained(WAN, subfolder="transformer", torch_dtype=DTYPE,
                                                          local_files_only=True).cuda().eval()
    vae = codec()
    contexts = torch.load(contexts_path, map_location="cpu", weights_only=True)
    if not contexts or any(c.shape != contexts[0].shape or c.shape[:3] != (1, 96, 5) for c in contexts):
        raise ValueError(f"Expected a sequence of 17-frame VACE context windows in {contexts_path}")
    contexts = [c.cuda() for c in contexts]
    width, height = contexts[0].size(-1) * 8, contexts[0].size(-2) * 8
    text = torch.zeros((1, 1, model.config.text_dim), dtype=DTYPE, device="cuda")
    args = SimpleNamespace(seed=0, noise=fixed_noise((width, height), 0), revision=sampler.REV,
                           sample_steps=24, sixview=False)
    start = perf_counter()
    calls = 0
    total = args.sample_steps * len(contexts)

    def report(module, inputs, result):
        nonlocal calls
        calls += 1
        if calls in (1, total) or calls % 28 == 0:
            print(f"UniPC forward {calls}/{total}", flush=True)

    model.register_forward_hook(report)
    frames = ref.sample_rgb_windows(model, vae, contexts, text, args)
    expected_frames = 17 + 8 * (len(contexts) - 1)
    if frames.shape != (expected_frames, height, width, 3) or frames.dtype != np.uint8 or calls != total:
        raise RuntimeError("Unexpected UniPC replay output or model call count")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npy")
    with partial.open("wb") as handle:
        np.save(handle, frames)
    partial.replace(out)
    print(f"UniPC {expected_frames} frames in {perf_counter() - start:.2f}s, saved {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--contexts", type=Path, default=ROOT / "contexts.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "unipc.npy")
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.checkpoint, args.contexts, args.out)
