#!/bin/bash
# Off-ledger CPU hash audit of the production stage folder after the train job's first 32-update block (council/resume-r2-fable.md
# (3)(iii)): scripts/wan_stage_audit.py waits for the trigger in runs/wan_s1/log.jsonl, re-hashes every staged file on
# /disk/scratch against the manifest, and on any mismatch cancels the train job (scancel). Submitted by slurm/wan_s1_submit.sh
# with -d after:<train job> (starts when the train job starts) and --kill-on-invalid-dep=yes; no ledger, no GPU, on saxa.
#   env: TRAIN_JOB, STAGE, MANIFEST
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD
PY=.venv/bin/python
[ -n "$TRAIN_JOB" ] && [ -n "$STAGE" ] || { echo "TRAIN_JOB and STAGE must be set"; exit 2; }
echo "stage audit $(date -u) on $(hostname) job ${SLURM_JOB_ID:-manual} train=$TRAIN_JOB stage=$STAGE"
sha256sum scripts/wan_stage_audit.py mrv/wan_stage.py ${MANIFEST:-data/wan_manifest_v1.json}
$PY scripts/wan_stage_audit.py --train_job $TRAIN_JOB --stage $STAGE --manifest ${MANIFEST:-data/wan_manifest_v1.json} --out runs/wan_s1_audit_$TRAIN_JOB.json
rc=$?; echo "stage audit end $(date -u) rc=$rc"; exit $rc
