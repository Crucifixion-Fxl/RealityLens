"""Cache umT5 prompt embeddings for the Wan 2.1 text cross-attention (same recipe as diffusers WanPipeline).

  python scripts/realook_text.py OUT_DIR   -> OUT_DIR/{pos,neg,empty,pos2,neg2}.pt, each [1, 512, 4096] bfloat16
"""
import argparse
import html
import json
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, UMT5EncoderModel

BASE = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
BASE_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
MAX_LEN = 512
PROMPTS = {
    "pos": ("a sharp, natural daylight dashcam video of an urban city street, crisp vehicles, clear lane markings "
            "and building facades, high detail, realistic photography"),
    "neg": ("blurry, soft focus, smeared, painterly, motion blur, low quality, distorted, deformed, jagged artifacts, "
            "overexposed"),
    "empty": "",
    # v2 (3 Dec): describe the look, not the content; v1 "clear lane markings" made the model invent markings.
    "pos2": "a sharp, natural, photo-realistic video of a city street, fine detail, realistic photography",
    "neg2": "blurry, soft focus, smeared, painterly, low quality, distorted, deformed",
}


def prompt_clean(text):
    # Same as diffusers' Wan pipeline: ftfy (if installed), HTML unescape twice, strip, collapse whitespace.
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


@torch.inference_mode()
def main(out):
    root = Path(snapshot_download(BASE, revision=BASE_REVISION, local_files_only=True,
                                  allow_patterns=["text_encoder/*", "tokenizer/*"]))
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = UMT5EncoderModel.from_pretrained(root / "text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
    out.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS.items():
        tokens = tokenizer([prompt_clean(prompt)], padding="max_length", max_length=MAX_LEN, truncation=True,
                           add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        mask = tokens.attention_mask.to(device)
        hidden = encoder(tokens.input_ids.to(device), mask).last_hidden_state
        length = int(mask.sum())
        embeds = torch.zeros_like(hidden)
        embeds[:, :length] = hidden[:, :length]  # WanPipeline keeps the real tokens and zero-pads to 512
        torch.save(embeds.to(torch.bfloat16).cpu(), out / f"{name}.pt")
        print(f"EMBED {name} tokens={length} shape={tuple(embeds.shape)}", flush=True)
    (out / "prompts.json").write_text(json.dumps(PROMPTS, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
