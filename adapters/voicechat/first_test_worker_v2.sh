#!/bin/bash
# One worker of the first test, with the LLM step cache on (--kv-cache): takes specs from first-test-specs.txt that no other worker has claimed and runs
# them on this node's GPU. Start one per GPU; they share the claim folder.
#   first_test_worker_v2.sh <halo-comp dir> <batch name>
set -u
C=$1; BATCH=$2
A=$(cd "$(dirname "$0")" && pwd)
LOG=$C/runs/$BATCH; mkdir -p "$LOG/claims"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "$(date -Is) $(hostname): the GPU is in use, not starting" >> "$LOG/workers.log"; exit 3
fi
echo "$(date -Is) $(hostname) job ${SLURM_JOB_ID:-?}: worker started" >> "$LOG/workers.log"
cd "$A"
HF_HOME=$C/hf "$C/venvs/voicechat/bin/python" -W ignore run_episode.py --kv-cache --repo "$C/../omni_privacy" \
  --checkpoint "$C/models/VoiceChat-11B" --nemo "$C/nemo-speech" --claim-dir "$LOG/claims" \
  $(cat first-test-specs.txt) > "$LOG/worker-$(hostname)-${SLURM_JOB_ID:-0}.log" 2>&1
echo "$(date -Is) $(hostname) job ${SLURM_JOB_ID:-?}: worker ended rc=$?" >> "$LOG/workers.log"
