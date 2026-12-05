#!/bin/bash
set -eu
cd /work
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until test -s models/vace/vae/diffusion_pytorch_model.safetensors; do sleep 5; done
if ! test -s contexts.pt; then /workspace/.venv/bin/python -u backend.py encode; fi
until test -s models/vace/transformer/diffusion_pytorch_model-00001-of-00002.safetensors && test -s models/vace/transformer/diffusion_pytorch_model-00002-of-00002.safetensors; do sleep 5; done
until test -s models/causvid/bidirectional_checkpoint2/model.pt || test -s generator.pt; do sleep 5; done
if ! test -s generated-latent.pt; then /workspace/.venv/bin/python -u backend.py denoise; fi
if ! test -s generated.npy; then /workspace/.venv/bin/python -u backend.py decode; fi
