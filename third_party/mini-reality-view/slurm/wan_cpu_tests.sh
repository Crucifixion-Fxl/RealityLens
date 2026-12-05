#!/bin/bash
#SBATCH --time=0:45:00
# CPU-only test job (Neon 21:30 S1, Fable 21:30 (a)4): runs scripts/wan_tests.py and scripts/wan_tests_r2.py with NO GPU and writes the
# record runs/tests/<key>.json (scripts/wan_test_record.py: key = sha256 over the suites, this script, the S2 timing job + helpers and
# every mrv/*.py). Slice jobs (slurm/wan_s2_timing.sh) refuse, unbilled, unless a recent passing record for the CURRENT files exists, so
# the ~13-min suite never runs inside a slice allocation's --time. No ledger (CPU, no slice).
#   sbatch --cpus-per-task=4 --mem=32G -J wan-cput -o logs2/%x-%j.out slurm/wan_cpu_tests.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES=
mkdir -p $TMPDIR logs2 runs/tests
PY=.venv/bin/python
echo "start $(date -u) on $(hostname) job ${SLURM_JOB_ID:-manual} (CPU tests, no GPU, no ledger)"
sha256sum scripts/wan_tests.py scripts/wan_tests_r2.py scripts/wan_test_record.py slurm/wan_cpu_tests.sh
$PY scripts/wan_test_record.py make; RC=$?
echo "WAN_CPU_TESTS done $(date -u) rc=$RC (0 = record ok; 1 = a suite failed or torch missing)"
exit $RC
