#!/bin/bash
#SBATCH --job-name=mrv-v2p2-smoke
#SBATCH --partition=Teaching
#SBATCH --nodelist=landonia11
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/mini-reality-view"
root="$PWD"
repo="$root/maptr/MapTR"
env_path="$root/envs/maptr"
checkpoint="$root/maptr/ckpts/maptrv2_nusc_r50_24e.pth"
revision=e03f097abef19e1ba3fed5f471a8d80fbfa0a064
checkpoint_id=1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww
checkpoint_sha=f143106dd60da13af9f1462aec0006ebd834fec6da9a2571b9a7a414e305a1dc
export TMPDIR="$root/tmp/maptr" PIP_CACHE_DIR="$root/tmp/pip" CONDA_PKGS_DIRS="$root/tmp/conda-maptr"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$TMPDIR" "$root/maptr/ckpts"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

case "${1:-}" in
  setup)
    if [[ ! -d "$repo/.git" ]]; then
      git init --quiet "$repo"
      git -C "$repo" fetch --depth 1 https://github.com/hustvl/MapTR.git "$revision"
      git -C "$repo" checkout --detach FETCH_HEAD
    fi
    test "$(git -C "$repo" rev-parse HEAD)" = "$revision"
    if [[ ! -s "$checkpoint" ]]; then
      curl --fail --location --retry 3 --max-time 600 \
        "https://drive.usercontent.google.com/download?id=$checkpoint_id&export=download&confirm=t" \
        --output "$checkpoint.part"
      test "$(stat -c %s "$checkpoint.part")" = 484938157
      mv "$checkpoint.part" "$checkpoint"
    fi
    printf '%s  %s\n' "$checkpoint_sha" "$checkpoint" | sha256sum --check
    if [[ ! -f "$env_path/conda-meta/history" ]]; then
      CONDA_PKGS_DIRS="$CONDA_PKGS_DIRS,$HOME/miniconda3/pkgs" conda create --yes --copy \
        --override-channels -c conda-forge -c nvidia/label/cuda-11.3.1 --prefix "$env_path" --clone "$root/envs/bev"
    fi
    conda activate "$env_path"
    export CUDA_HOME="$env_path" CC="$env_path/bin/gcc" CXX="$env_path/bin/g++"
    export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4 FORCE_CUDA=1
    # The Argoverse dataset imports require a newer NumPy than this nuScenes runtime.
    sed -i '/^from \.av2_.* import CustomAV2/d' "$repo/projects/mmdet3d_plugin/datasets/__init__.py"
    python -m pip install --no-deps --no-build-isolation -e "$repo/mmdetection3d"
    python -m pip install --no-deps --no-build-isolation \
      "$repo/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn"
    python -m pip install --no-deps 'shapely==1.8.5.post1'
    cd "$repo"
    python -c 'import torch, mmcv, mmdet3d, projects.mmdet3d_plugin; print(torch.__version__, mmcv.__version__, mmdet3d.__file__, torch.cuda.get_device_name(0))'
    ;;
  smoke)
    conda activate "$env_path"
    export PYTHONPATH="$repo:$root"
    cd "$repo"
    python "$root/scripts/maptr_v2_smoke.py" "$root" "$checkpoint"
    ;;
  *) exit 2 ;;
esac
