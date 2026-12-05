#!/bin/bash
# Prep / cleanup job for a fixed scratch stage folder (council/shm-r1-fable.md C1-C3; production via slurm/wan_s1_submit.sh).
# CPU, 1 core, off every ledger, on saxa (the folder is node-local):
#   ACTION=prep  STAGE=/disk/scratch/$USER/mrv_stage_s1 : sweep leftovers of jobs no longer in squeue (exact names), remove the
#                folder ONLY if it has no STAGED.json receipt (a killed stage-in: the frozen trainer refuses a non-empty folder
#                without one), print folder + receipt, then >= 150 GB free (bytes already in the folder count) or exit 2 -> the
#                dependent trainer job is cancelled unbilled (--kill-on-invalid-dep=yes)
#   ACTION=clean STAGE=... : print folder + receipt, remove exactly that folder (name-checked; never the parent: reds-v1 lives there)
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD
PY=.venv/bin/python
[ -n "$STAGE" ] || { echo "STAGE not set"; exit 2; }
echo "scratch $ACTION $(date -u) on $(hostname) job ${SLURM_JOB_ID:-manual} stage=$STAGE"
case "$ACTION" in
  prep)
    $PY -m mrv.wan_scratch sweep
    if [ -d "$STAGE" ] && [ ! -f "$STAGE/STAGED.json" ]; then
      echo "$STAGE has no stage receipt (stage-in was killed): removing it so the trainer stages cold"
      $PY -m mrv.wan_scratch rm "$STAGE" || exit 2
    fi
    $PY -m mrv.wan_scratch report "$STAGE"
    $PY -m mrv.wan_scratch free --min_gb 150 --reuse "$STAGE" || { echo "SCRATCH_PREP FAIL: < 150 GB free on /disk/scratch: the trainer job will be cancelled"; exit 2; }
    echo "SCRATCH_PREP ok" ;;
  clean)
    $PY -m mrv.wan_scratch report "$STAGE"
    $PY -m mrv.wan_scratch rm "$STAGE"; exit $? ;;
  *) echo "ACTION must be prep or clean"; exit 2 ;;
esac
