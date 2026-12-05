#!/bin/bash
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
# S2 CPU cycle on REAL S1 data (Astra 17:30 precondition: "a Neon-verified CPU cycle with real data, losses and role isolation";
# council/review-20261128-1730-astra.md line 15). CPU only (no GPU requested, CUDA hidden), no ledger, no Wan weights: a tiny
# random-init WanTransformer3DModel with LoRA + WanCond + CausalWan, the real DMD / flow-matching losses (mrv/wan_dmd.py, the code
# the billed timing runs), windows from the first 2 sorted train drives (every opened cache / token file hashed against the
# read-only manifest), cropped to fit; 2 x (1 generator + 5 fresh critic updates) per layout (shared, separate), lead-in 1.
# Prints one line CPU_CYCLE PASS / FAIL; record runs/s2_cpu_cycle/cycle_<job>.json (checks, losses, data hashes, code shas).
#   sbatch --cpus-per-task=4 --mem=24G -J wan-s2cpu -o logs2/%x-%j.out slurm/wan_s2_cpu_cycle.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p $TMPDIR logs2 runs/s2_cpu_cycle
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}
echo "start $(date -u) on $(hostname) job $J (S2 CPU cycle, real data, no GPU, no ledger)"
sha256sum slurm/wan_s2_cpu_cycle.sh scripts/wan_s2_cpu_cycle.py mrv/wan_dmd.py mrv/wan_s2data.py mrv/wan_causal.py mrv/wan_cond.py \
          mrv/wan_plan.py mrv/wan_stage.py scripts/wan_s2_step_timing.py $MANIFEST
$PY scripts/wan_s2_cpu_cycle.py --data real --manifest $MANIFEST --threads ${SLURM_CPUS_PER_TASK:-4} --out runs/s2_cpu_cycle/cycle_$J.json; RC=$?
echo "WAN_S2_CPU_CYCLE done $(date -u) rc=$RC (0 = PASS; 1 = a check failed; 2 = could not run)"
exit $RC
