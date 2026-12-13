#!/usr/bin/env bash
# Retrains VoiceChat-Halo-11B (T20n in the code, omni-privacy/halo-vc11b-t20n-e2) from public data on one 80 GB GPU, in the
# Halo image:
# VoiceChat-11B and Nemotron-Nano-9B-v2 from Hugging Face, T20n's 23 training files and their clips from the dataset
# omni-privacy/halo-vc11b-data, the LLM taken out of VoiceChat (extract_llm.py), the frames built with VoiceChat's
# frozen audio encoder (build_frames.py), LoRA SFT with the t20n recipe (seed 42, the 3-epoch schedule, ended at
# epoch 2.0, step 5,550), the merge, and the LLM put back (insert_llm.py). The result, <out>/VoiceChat-11B-t20n-e2,
# is a VoiceChat checkpoint for eval_independent.sh --checkpoint.
#
#   bash adapters/voicechat/train_t20n.sh <out>
#
# Settings, from the environment:
#   VENV, NEMO  the evaluation venv and NeMo Speech checkout (default <out>/venv, <out>/nemo-speech); install_eval.sh
#               makes both when the venv is missing. Extraction, frames and put-back run in it
#   TRAIN_PY    the Python with Halo's training packages (default: python, the Halo image's)
#   DATA        the dataset, a folder or a Hugging Face id (default omni-privacy/halo-vc11b-data, downloaded to <out>/data)
#
# On one H100: about 3.5 hours from empty caches (frames 36 min, training 145 min) and 290 GB of disk (the frames 99 GB).
# A step that ended with 0 (<out>/steps/<step>.done) is not run again; STEPS_AGAIN=1 runs every step.
set -uo pipefail
unset PYTHONPATH  # the Halo image sets it to its own Halo copy; the venv runs without it
OUT=$(realpath -m "${1:?usage: bash train_t20n.sh <out>}")
V=$(cd "$(dirname "$0")" && pwd)
HALO=$(cd "$V/../.." && pwd)
VENV=${VENV:-$OUT/venv} NEMO=${NEMO:-$OUT/nemo-speech} TRAIN_PY=${TRAIN_PY:-python}
DATA=${DATA:-omni-privacy/halo-vc11b-data}
VOICECHAT=nvidia/NVIDIA-NemotronLabs-VoiceChat-11B VOICECHAT_REV=443794ea956ef0065f001967ffd00e77f519cb39
NANO=nvidia/NVIDIA-Nemotron-Nano-9B-v2 NANO_REV=6533e8de2c68e4536bf7c411d7a3ce5734111476
# T20n's training files in the order its frames were built: the order of the frame index, which with seed 42 decides
# the batches. Their sha256 together, in this order:
FILES="timeline_training_t17 timeline_training_mixed_t17 timeline_training_newcomer_t17
  timeline_training_mixed_newcomer_t17 timeline_training_addressee_t17 timeline_training_mixed_addressee_t17
  timeline_training_sound_t17 timeline_training_mixed_sound_t17 timeline_training_ask_t17 timeline_training_mixed_ask_t17
  timeline_training_rule_t17 timeline_training_mixed_rule_t17 timeline_training_confirm_t17
  timeline_training_mixed_confirm_t17 timeline_training_more_t17 timeline_training_mixed_more_t17
  timeline_training_variety_t17 timeline_training_mixed_variety_t17 timeline_general_training timeline_training_t20_t17
  timeline_training_mixed_t20_t17 timeline_training_confirm_more_t17 timeline_training_mixed_confirm_more_t17"
FILES_SHA256=47938914f38482d5b4986ab67862859b75250279dc1f5e5baf01bedd2d4b7d98
M=$OUT/models VPY=$VENV/bin/python
mkdir -p "$OUT/steps" "$M"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/train_t20n.log"; }
ran=""
step() {  # name, command...: one step, its wall time and return code into train_t20n.log, its output into steps/<name>.log
  local n=$1 t0; shift; t0=$(date +%s)
  if [ -z "$ran" ] && [ -z "${STEPS_AGAIN:-}" ] && [ -e "$OUT/steps/$n.done" ]; then log "$n: done before, not run again"; return 0; fi
  ran=1; rm -f "$OUT/steps/$n.done"
  "$@" > "$OUT/steps/$n.log" 2>&1; local rc=$?
  log "$n: rc=$rc, $(( $(date +%s) - t0 )) s"
  [ $rc = 0 ] || { tail -20 "$OUT/steps/$n.log"; exit 1; }
  date -u +%FT%TZ > "$OUT/steps/$n.done"
}
fetch() {  # id, repo type, folder, revision, the repo's tar of the files ("": none), then the file patterns to fetch
  # when the repo has no such tar (none: every file): a Hugging Face snapshot; a partial download resumes, and the
  # Hub's rate limit (HTTP 429) is waited out (hf_fetch.py)
  "$VPY" "$V/hf_fetch.py" "$1" "$2" "$3" --revision "$4" ${5:+--archive "$5"} ${6:+--allow "${@:6}"}
}
command -v nvidia-smi > /dev/null && log "train_t20n.sh on $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
t=$(date +%s)

[ -x "$VPY" ] || step install bash "$V/install_eval.sh" "$VENV" "$NEMO"
step download-voicechat fetch "$VOICECHAT" model "$M/VoiceChat-11B" "$VOICECHAT_REV"
step download-nano fetch "$NANO" model "$M/Nano-9B-v2" "$NANO_REV"
if [ -d "$DATA" ]; then D=$(cd "$DATA" && pwd); else D=$OUT/data; step download-data fetch "$DATA" dataset "$D" "" \
  archives/training.tar "training/*" "data/*" "assets/audio/kokoro/kokoro_t*" "assets/audio/sounds/*"; fi   # what training reads: one tar, else 2,463 files

# The training files, checked; the folder build_frames.py reads: the clips of the dataset, the rule text of voiceleak/
T=() && for f in $FILES; do T+=("$D/training/$f.jsonl"); done
TQ=$(printf "'%s' " "${T[@]}")
got=$(cat "${T[@]}" | sha256sum | cut -d' ' -f1)
[ "$got" = "$FILES_SHA256" ] || { log "x the training files' sha256 is $got, not $FILES_SHA256: another version of the dataset"; exit 1; }
mkdir -p "$OUT/root" && ln -sfn "$D/assets" "$OUT/root/assets" && ln -sfn "$D/data" "$OUT/root/data" \
  && ln -sfn "$HALO/voiceleak/configs" "$OUT/root/configs"

step extract bash -c "rm -rf '$M/VoiceChat-11B-llm-hf' && cd '$V' && '$VPY' extract_llm.py --voicechat '$M/VoiceChat-11B' --nano '$M/Nano-9B-v2' --out '$M/VoiceChat-11B-llm-hf'"
step frames bash -c "rm -rf '$OUT/frames' && cd '$V' && HF_HUB_OFFLINE=1 '$VPY' build_frames.py --timeline $TQ--repo '$OUT/root' \
  --checkpoint '$M/VoiceChat-11B' --nemo '$NEMO' --out '$OUT/frames' --device cuda \
  && [ ! -s '$OUT/frames/failed.jsonl' ] && [ \$(wc -l < '$OUT/frames/index.jsonl') = 11100 ]"
# T20n's recipe with this run's frames: the dataset line is the only change
sed "s#^dataset: .*#dataset: $OUT/frames/index.jsonl#" "$HALO/examples/sft/nemotron_h/voicechat-llm-9b-lora-frames-t20n.yaml" > "$OUT/recipe.yaml"
step train bash -c "rm -rf '$OUT/lora' && cd '$HALO' && PYTHONPATH='$HALO' VOICECHAT_FUNCTION_LOSS=1 VOICECHAT_STOP_AT_EPOCH=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '$TRAIN_PY' -m torch.distributed.run --standalone --nproc_per_node=1 \
  adapters/voicechat/train_frames.py '$OUT/recipe.yaml' --model_name_or_path='$M/VoiceChat-11B-llm-hf' --output_dir='$OUT/lora' \
  --save_strategy=no --report_to=none && [ -e '$OUT/lora/checkpoint-5550/adapter_model.safetensors' ]"
step merge bash -c "rm -rf '$OUT/merged' && cd '$HALO' && PYTHONPATH='$HALO' '$TRAIN_PY' scripts/after_training/merge_peft_adapters.py \
  --adapter_dir '$OUT/lora/checkpoint-5550' --output_dir '$OUT/merged' --dtype float32 --no-trust_remote_code"
step put-back bash -c "rm -rf '$OUT/VoiceChat-11B-t20n-e2' && cd '$V' && '$VPY' insert_llm.py --voicechat '$M/VoiceChat-11B' \
  --llm '$OUT/merged' --out '$OUT/VoiceChat-11B-t20n-e2' && cat '$OUT/VoiceChat-11B-t20n-e2/insert_report.json'"
log "done in $(( $(date +%s) - t )) s: $OUT/VoiceChat-11B-t20n-e2 (eval_independent.sh --checkpoint it --model-id t20n-e2)"
