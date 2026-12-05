#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-mix-fit
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/vace_mix
big=runs/vace_aligned/big
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/$run/code" TMPDIR="$PWD/$run/tmp"
gpus=${1:-1}
case "$gpus" in
    1|2|3|4) ;;
    *) printf 'Expected 1 to 4 RTX A6000 GPUs\n' >&2; exit 2 ;;
esac
threads=$((SLURM_CPUS_PER_TASK / gpus))
test "$threads" -ge 1
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
mkdir -p "$run/fit" "$TMPDIR"
exec 9>"$run/fit.lock"
flock -n 9
ln -sfn ../../../data "$run/code/data"
ext/DrivingForward/.venv/bin/python -u "$run/code/scripts/ffgs_train.py" verify
shopt -s nullglob
checkpoints=("$run/fit"/checkpoint-*.pt)
resume=()
if (( ${#checkpoints[@]} )); then
    resume=(--checkpoint "${checkpoints[-1]}")
fi

launcher=(.venv/bin/python -u)
parallel=()
if (( gpus > 1 )); then
    export MRV_VACE_STOP_FILE="$TMPDIR/stop-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
    launcher+=(-m torch.distributed.run --standalone --nproc-per-node "$gpus")
    parallel=(--ddp)
fi

"${launcher[@]}" "$run/code/scripts/train_vace_sim.py" train \
    --aligned-sim "$big" --aligned-windows "$big/windows.json" --real-train "$run" \
    --init-checkpoint runs/vace_aligned/fit/checkpoint-03000.pt "${resume[@]}" \
    --revision ec4d2cb062b548996b179d493fdd05340de702a1 --verify-transformer --out "$run/fit" \
    --steps 20000 --save_every 500 --skip-previews "${parallel[@]}" &
pid=$!
stop_fit() {
    if (( gpus > 1 )); then
        touch "$MRV_VACE_STOP_FILE"
    else
        kill -USR1 "$pid"
    fi
    wait "$pid"
    exit 0
}
trap stop_fit USR1
wait "$pid"

test -s "$run/fit/checkpoint-20000.pt"
touch "$run/fit.done"
