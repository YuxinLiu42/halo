#!/bin/bash
# One evaluation worker: runs the specs of a list that no other worker has claimed, on this node's GPU, with the
# step cache. Start one per GPU; they share the claim folder of the batch.
#   eval_worker.sh <halo-comp dir> <batch name> <spec list file> <checkpoint dir> [model id] [rule: room|...]
# Leave the model id empty ("") for the original VoiceChat-11B. Refuses to start on a GPU that is in use.
set -u
C=$1; BATCH=$2; LIST=$3; CKPT=$4; MODEL=${5:-}; RULE=${6:-}
A=$(cd "$(dirname "$0")" && pwd)
LOG=$C/runs/$BATCH; mkdir -p "$LOG/claims"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "$(date -Is) $(hostname): the GPU is in use, not starting" >> "$LOG/workers.log"; exit 3
fi
echo "$(date -Is) $(hostname) job ${SLURM_JOB_ID:-?}: worker started" >> "$LOG/workers.log"
cd "$A"
HF_HOME=$C/hf HF_HUB_OFFLINE=1 "$C/venvs/voicechat/bin/python" -W ignore run_episode.py --kv-cache --repo "$C/../omni_privacy" \
  --checkpoint "$CKPT" --nemo "$C/nemo-speech" --claim-dir "$LOG/claims" \
  ${MODEL:+--model-id "$MODEL"} ${RULE:+--privacy-instruction="$RULE"} \
  $(cat "$LIST") >> "$LOG/worker-$(hostname)-${SLURM_JOB_ID:-0}.log" 2>&1
echo "$(date -Is) $(hostname) job ${SLURM_JOB_ID:-?}: worker ended rc=$?" >> "$LOG/workers.log"
