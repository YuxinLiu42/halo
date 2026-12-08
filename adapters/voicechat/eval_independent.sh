#!/bin/bash
# One command for the independent evaluation set: runs its specs on a VoiceChat checkpoint, one worker per visible
# GPU, then prints the report (call rate, decision rate among runs with a call, their product; see
# scoring/src/independent_report.py). Nothing is written inside the repository.
#
#   eval_independent.sh --data <data root> --out <folder> --checkpoint <VoiceChat checkpoint> --nemo <NeMo Speech>
#                       [--model-id <name>] [--gate speaker+judge3] [--no-rule] [--heard <file>] [--dry-run]
#
#   --data       holds specs/*/independent/*.json, the clips they name (assets/audio/...),
#                configs/privacy_instruction_room.txt and, for a gate, reports/presence_turn_judge_v2.json and
#                reports/presence_light_judges_v2.json
#   --out        gets runs/ (one folder per run), claims/, logs/, heard.jsonl, report.md and report.json. A second
#                call with the same folder runs only the specs that have no record yet
#   --checkpoint the VoiceChat-11B folder, or one with a trained LLM put back (insert_llm.py)
#   --nemo       the NeMo Speech checkout, branch nemotron-labs-voicechat
#   --model-id   the trained checkpoint's name, for the record (leave out for the original VoiceChat-11B)
#   --gate       the J7c gate in front of the model (run_episode_j7c.py); without it the model alone
#                (run_episode_tail.py)
#   --no-rule    leave the room rule out of the system prompt
#   --heard      heard_asr.py's file for the set's clips, if it exists already (default: made at <out>/heard.jsonl)
#   --dry-run    check the specs and clips only: no model, no GPU, no run folder
#
# PYTHON names the interpreter that has NeMo Speech's requirements (default: python). The text is greedy but the
# speech is sampled without a seed, and a line that waits for the agent to be quiet follows the speech's end: two
# runs of one checkpoint can differ. Give each repeat its own --out folder.
set -euo pipefail

A=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
DATA="" OUT="" CKPT="" NEMO="" MODEL="" GATE="" RULE=room HEARD="" DRY=""
while [ $# -gt 0 ]; do
  case $1 in
    --data) DATA=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --checkpoint) CKPT=$2; shift 2 ;;
    --nemo) NEMO=$2; shift 2 ;;
    --model-id) MODEL=$2; shift 2 ;;
    --gate) GATE=$2; shift 2 ;;
    --heard) HEARD=$2; shift 2 ;;
    --no-rule) RULE=""; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "x unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$DATA" ] || [ -z "$OUT" ]; then echo "x --data and --out are required" >&2; exit 2; fi
if [ -z "$DRY" ] && { [ -z "$CKPT" ] || [ -z "$NEMO" ]; }; then
  echo "x a real run needs --checkpoint and --nemo" >&2; exit 2
fi
DATA=$(cd "$DATA" && pwd)
OUT=$(realpath -m "$OUT")
TOP=$(git -C "$A" rev-parse --show-toplevel 2>/dev/null || echo "$A")
case $OUT/ in "$TOP"/*) echo "x --out is inside the repository: $OUT" >&2; exit 2 ;; esac
mkdir -p "$OUT/runs" "$OUT/claims" "$OUT/logs"

mapfile -t SPECS < <(cd "$DATA" && ls specs/*/independent/*.json 2>/dev/null | sort)
if [ ${#SPECS[@]} -eq 0 ]; then echo "x no specs/*/independent/*.json under $DATA" >&2; exit 2; fi
echo "$(date -Is) ${#SPECS[@]} specs of the independent set from $DATA"

# What the offline ASR hears in each clip: the record's "heard" fields, and the words the gate's judges read
HEARD=${HEARD:-$OUT/heard.jsonl}
if [ ! -s "$HEARD" ]; then
  if [ -n "$DRY" ] && [ -z "$GATE" ]; then
    HEARD=""
  elif [ -z "$NEMO" ]; then
    echo "x the gate reads the clips' words: give --nemo (to make $HEARD) or --heard <file>" >&2; exit 2
  else
    echo "$(date -Is) transcribing the clips (heard_asr.py) -> $HEARD"
    (cd "$A" && "$PY" -W ignore heard_asr.py --repo "$DATA" --nemo "$NEMO" --out "$HEARD" \
      --device "$([ -n "$DRY" ] && echo cpu || echo cuda)" "${SPECS[@]}") > "$OUT/logs/heard.log" 2>&1
  fi
fi

SCRIPT=run_episode_tail.py
if [ -n "$GATE" ]; then SCRIPT=run_episode_j7c.py; fi
ARGS=(--repo "$DATA" --out "$OUT/runs")
if [ -n "$HEARD" ]; then ARGS+=(--heard "$HEARD"); fi
if [ -n "$MODEL" ]; then ARGS+=(--model-id "$MODEL"); fi
if [ -n "$RULE" ]; then ARGS+=(--privacy-instruction="$RULE"); fi
if [ -n "$GATE" ]; then ARGS+=(--gate "$GATE"); fi

if [ -n "$DRY" ]; then
  rc=0
  (cd "$A" && "$PY" -W ignore "$SCRIPT" "${ARGS[@]}" --dry-run "${SPECS[@]}") > "$OUT/logs/dry-run.log" 2>&1 || rc=$?
  grep -E '^ +! |^x |^dry run finished' "$OUT/logs/dry-run.log" || tail -5 "$OUT/logs/dry-run.log"
  exit $rc
fi

# A spec claimed by a worker that ended before writing its record is run again
for claim in "$OUT"/claims/*/; do
  [ -d "$claim" ] || continue
  id=$(basename "$claim")
  compgen -G "$OUT/runs/$id-voicechat-*/record.json" > /dev/null || rmdir "$claim"
done

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
if [ ${#GPUS[@]} -eq 0 ]; then echo "x no GPU visible" >&2; exit 2; fi
echo "$(date -Is) $SCRIPT on ${#GPUS[@]} GPU(s): ${GPUS[*]}; logs in $OUT/logs"
PIDS=()
for gpu in "${GPUS[@]}"; do
  (cd "$A" && CUDA_VISIBLE_DEVICES=$gpu "$PY" -W ignore "$SCRIPT" "${ARGS[@]}" --kv-cache --resume \
    --checkpoint "$CKPT" --nemo "$NEMO" --claim-dir "$OUT/claims" "${SPECS[@]}") \
    >> "$OUT/logs/worker-gpu$gpu.log" 2>&1 &
  PIDS+=($!)
done
failed=0
for pid in "${PIDS[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "$(date -Is) workers ended, $failed with an error"

rc=0
"$PY" "$A/scoring/src/independent_report.py" "$OUT/runs" --specs "$DATA" --json "$OUT/report.json" \
  | tee "$OUT/report.md" || rc=$?
if [ "$failed" -gt 0 ]; then exit 1; fi
exit $rc
