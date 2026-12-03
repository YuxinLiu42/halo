#!/bin/bash
# Starts one first-test worker on each of the given Slurm jobs as soon as it is running. Runs until every job
# has a worker or the claim folder holds all specs.
#   first_test_watch_v2.sh <halo-comp dir> <batch name> <job id>...
set -u
C=$1; BATCH=$2; shift 2
A=$(cd "$(dirname "$0")" && pwd)
LOG=$C/runs/$BATCH; mkdir -p "$LOG/started"
N=$(grep -c . "$A/first-test-specs.txt")
while :; do
  date +%s > "$LOG/watch.heartbeat"
  left=0
  for j in "$@"; do
    [ -e "$LOG/started/$j" ] && continue
    left=1
    if [ "$(squeue -h -j "$j" -o %t 2>/dev/null)" = R ]; then
      touch "$LOG/started/$j"
      echo "$(date -Is) job $j is running: starting a worker" >> "$LOG/workers.log"
      srun --jobid="$j" --overlap -n1 bash "$A/first_test_worker_v2.sh" "$C" "$BATCH" &
    fi
  done
  [ "$left" = 0 ] && break
  [ "$(ls "$LOG/claims" 2>/dev/null | wc -l)" -ge "$N" ] && break
  sleep 60
done
wait
