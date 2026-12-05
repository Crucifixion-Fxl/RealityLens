#!/bin/bash
# Build ext/DrivingForward/.venv-modern: the DrivingForward-SF front end under torch 2.x / CUDA 13 (H200, sm_90).
# Run on the mlp login node from ~/mini-reality-view (no GPU needed):  bash scripts_port/setup_modern.sh
#
# * torch / torchvision / triton / nvidia-* are pinned to exactly what the main .venv has (uv freeze -> constraints),
#   so the front end can later share a process with the Wan renderer.
# * nvcc comes from pip (cuda-toolkit[nvcc] at the main venv's CUDA 13.2; runtime + CCCL headers at the main venv's
#   versions, which cuda-toolkit[cccl] itself would refuse: the main venv has CCCL 13.3) and the venv's nvidia/cu13 tree is the
#   CUDA_HOME. No system CUDA, no conda, nothing written to ext/DrivingForward/.venv or the DrivingForward source.
# * The rasterizer is the ORIGINAL graphdeco diff-gaussian-rasterization that DrivingForward pins (its submodule),
#   copied to ext/DrivingForward/.port-build and rebuilt for sm_75 / sm_86 / sm_90. Only change: #include <cstdint>
#   (gcc 13 no longer pulls it in transitively). Same kernels, same config.h (16x16 tiles), same API.
# * pytorch3d (two pure-torch rotation helpers) is NOT installed: scripts_port/shims/pytorch3d vendors them.
set -euo pipefail
cd "${MRV_ROOT:-$HOME/mini-reality-view}"
V=ext/DrivingForward/.venv-modern
PY="$(.venv/bin/python -c 'import sys; print(sys.base_prefix)')/bin/python3.11"
SRC=ext/DrivingForward/models/gaussian/gaussian-splatting/submodules/diff-gaussian-rasterization
BUILD=ext/DrivingForward/.port-build
ARCHS="${MRV_PORT_ARCHS:-7.5;8.6;9.0}"
export UV_LINK_MODE=copy

if [[ ! -x "$V/bin/python" ]]; then uv venv --python "$PY" "$V"; fi
uv pip freeze --python .venv/bin/python | grep -E '^(torch|torchvision|triton|nvidia-[a-z0-9-]+|cuda-[a-z-]+|numpy|einops|scipy|pyyaml|setuptools)==' \
  > "$V/constraints-main.txt"
echo "== constraints from the main .venv"; cat "$V/constraints-main.txt"
TORCH_VER=$(.venv/bin/python -c 'import torch; print(torch.__version__)')            # e.g. 2.15.0+cu132
CU=${TORCH_VER##*+}
uv pip install --python "$V/bin/python" -c "$V/constraints-main.txt" \
  --extra-index-url "https://download.pytorch.org/whl/$CU" --index-strategy unsafe-best-match \
  "torch==$TORCH_VER" torchvision setuptools ninja wheel \
  "cuda-toolkit[nvcc]==$(uv pip freeze --python .venv/bin/python | sed -n 's/^cuda-toolkit==//p')" \
  nvidia-cuda-runtime nvidia-cuda-cccl \
  numpy scipy einops "e3nn==0.4.0" jaxtyping pyyaml pyquaternion "pillow==9.5.0" lpips tensorboardX

SP="$($V/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
CUDA_HOME="$SP/nvidia/cu13"
ls "$CUDA_HOME/bin/nvcc" >/dev/null
# torch.utils.cpp_extension links -lcudart from $CUDA_HOME/lib(64); the wheel ships only the soname.
[[ -e "$CUDA_HOME/lib/libcudart.so" ]] || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
[[ -e "$CUDA_HOME/lib64" ]] || ln -s lib "$CUDA_HOME/lib64"
"$CUDA_HOME/bin/nvcc" --version | tail -2

mkdir -p "$BUILD"
rsync -a --timeout=60 --delete --exclude build --exclude '*.egg-info' --exclude '*.so' --exclude __pycache__ "$SRC/" "$BUILD/diff-gaussian-rasterization/"
H="$BUILD/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h"
grep -q '#include <cstdint>' "$H" || sed -i '0,/#include/s//#include <cstdint>\n#include/' "$H"
{ git -C "$SRC" rev-parse --show-toplevel HEAD 2>/dev/null || echo unknown; } > "$BUILD/diff-gaussian-rasterization.REVISION"
diff -ru --exclude build --exclude '*.egg-info' --exclude '*.so' --exclude __pycache__ "$SRC" "$BUILD/diff-gaussian-rasterization" \
  > "$BUILD/diff-gaussian-rasterization.patch" || true
echo "== source patch vs the DrivingForward submodule"; cat "$BUILD/diff-gaussian-rasterization.patch"

export CUDA_HOME TORCH_CUDA_ARCH_LIST="$ARCHS" MAX_JOBS="${MAX_JOBS:-16}" PATH="$CUDA_HOME/bin:$PATH"
uv pip install --python "$V/bin/python" --no-build-isolation --reinstall-package diff-gaussian-rasterization \
  "$BUILD/diff-gaussian-rasterization"

"$V/bin/python" - <<'EOF'
import pathlib, sys, torch, diff_gaussian_rasterization as d, e3nn, PIL, numpy
so = next(pathlib.Path(d.__file__).parent.glob("_C*.so"))
print("MODERN_VENV_OK python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda,
      "e3nn", e3nn.__version__, "pillow", PIL.__version__, "numpy", numpy.__version__, "ext", so.name)
EOF
"$CUDA_HOME/bin/cuobjdump" --list-elf "$($V/bin/python -c 'import diff_gaussian_rasterization as d, pathlib; print(next(pathlib.Path(d.__file__).parent.glob("_C*.so")))')" \
  2>/dev/null | sed -n 's/.*\(sm_[0-9]*\).*/\1/p' | sort | uniq -c || echo "cuobjdump unavailable"
