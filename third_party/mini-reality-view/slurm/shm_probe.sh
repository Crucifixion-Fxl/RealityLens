#!/bin/bash
# Probe (CPU only, off every ledger): does a folder in saxa's /dev/shm survive? Logs once a minute (council 18:30, Fable idea):
# who deletes /dev/shm content during our jobs (control 3757463 lost /dev/shm/mrv_3757463/wan between ~17:52 and ~18:04).
#   sbatch -w saxa --cpus-per-task=1 --mem=1G --time=6:00:00 -J shm-probe -o logs2/%x-%j.out slurm/shm_probe.sh
P=/dev/shm/mrv_probe_$SLURM_JOB_ID; mkdir -p $P/sub; echo probe > $P/sub/file.txt
while true; do
  ok=0; [ -f $P/sub/file.txt ] && ok=1
  echo "$(date -u +%H:%M:%S) probe_file=$ok shm_dirs=$(ls -d /dev/shm/mrv_* 2>/dev/null | tr '\n' ' ')"
  if [ $ok = 0 ]; then echo "PROBE_GONE $(date -u +%H:%M:%S)"; mkdir -p $P/sub; echo probe > $P/sub/file.txt; fi
  sleep 60
done
