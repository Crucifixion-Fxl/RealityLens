#!/bin/bash
# Probe (CPU only, off every ledger; council/shm-r1-fable.md C6 + (3)): twin of slurm/shm_probe.sh on node-local /disk/scratch.
# Every 5 s: does /disk/scratch/$USER/mrv_probe_<job> survive, and does its /dev/shm twin? Once a minute and at every loss: the
# logout-cleanup setting (RemoveIPC in /etc/systemd/logind.conf[.d]), `loginctl show-user $USER`, this account's sessions on the
# node, every /dev/shm entry of this account, the scratch folder listing and free space. Removes only its own folders on exit.
#   sbatch -w saxa --cpus-per-task=1 --mem=1G --time=6:00:00 -J scratch-probe -o logs2/%x-%j.out slurm/scratch_probe.sh
cd $HOME/mini-reality-view
export PYTHONPATH=$PWD; PY=.venv/bin/python
J=${SLURM_JOB_ID:-manual}
P=/disk/scratch/$USER/mrv_probe_$J; Q=/dev/shm/mrv_probe_$J
trap '$PY -m mrv.wan_scratch rm "$P"; [ -n "$J" ] && rm -rf "/dev/shm/mrv_probe_$J"' EXIT
mk() { mkdir -p "$1/sub" && echo probe > "$1/sub/file.txt"; }
env_info() {
  echo "ENV $(date -u +%H:%M:%S) RemoveIPC: $(grep -H -i 'RemoveIPC' /etc/systemd/logind.conf /etc/systemd/logind.conf.d/*.conf 2>&1 | tr '\n' ' ')"
  echo "ENV loginctl show-user: $(loginctl show-user $USER 2>&1 | tr '\n' ' ')"
  echo "ENV sessions: $(loginctl list-sessions --no-legend 2>&1 | grep -w "$USER" | tr '\n' ';') who: $(who 2>/dev/null | grep -w "$USER" | tr '\n' ';')"
  echo "ENV shm (account): $(find /dev/shm -maxdepth 1 -user $USER 2>/dev/null | tr '\n' ' ')"
  echo "ENV scratch: $(ls /disk/scratch/$USER 2>&1 | tr '\n' ' ') | $(df -h /disk/scratch 2>&1 | tail -1)"
}
mk $P; mk $Q; echo "probe start $(date -u) on $(hostname) job $J scratch=$P shm=$Q"; env_info
i=0
while true; do
  s=0; [ -f $P/sub/file.txt ] && s=1; m=0; [ -f $Q/sub/file.txt ] && m=1
  echo "$(date -u +%H:%M:%S) scratch_file=$s shm_file=$m"
  [ $s = 0 ] && { echo "SCRATCH_GONE $(date -u +%H:%M:%S)"; env_info; mk $P; }
  [ $m = 0 ] && { echo "SHM_GONE $(date -u +%H:%M:%S)"; env_info; mk $Q; }
  i=$((i + 1)); [ $((i % 12)) = 0 ] && env_info
  sleep 5
done
