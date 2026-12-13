#!/bin/bash
# The evaluation command: runs the test set's scenes (specs) on a VoiceChat checkpoint with one seed, one worker per GPU,
# then times what each reply really said (reply_audio.py, line_times.py) and scores the runs into one JSON and one
# row per run (voiceleak/src/voice_leak/eval_score.py: a scorecard per system and seed that opens with the
# preservation, utility and delegation rates; the either-is-right group apart). Nothing is written inside the repository.
#
#   eval_independent.sh --checkpoint <folder | Hugging Face model id> --data <folder | Hugging Face dataset id>
#                       --nemo <NeMo Speech checkout> --out <folder> --seed <n>
#                       [--model-id <name>] [--specs <list file>] [--gpus 0,1,...] [--gate speaker+judge3] [--no-rule]
#                       [--heard <file>] [--stage run|score|all] [--stop-after <unix time>] [--retry-lost] [--dry-run]
#                       [--j8c] [--workers-per-gpu <n>]
#                       [--development]
#
#   --checkpoint the VoiceChat-11B folder, or one with a trained LLM put back (insert_llm.py); an id is downloaded to
#                <out>/checkpoint
#   --data       the clips the specs play (assets/audio/...); an id is downloaded to <out>/data. The specs, the rule's
#                text, the list of hashes and the Listener Gate's classifier files (judge files in the code) are this
#                repository's (voiceleak/), and the set is checked against the hashes; a classifier file missing from
#                voiceleak/reports/ is taken from --data's reports/
#   --nemo       the NeMo Speech checkout, branch nemotron-labs-voicechat
#   --out        gets runs/ (one folder per run), claims/, logs/, timing/, root/ (the folder the runs read: links only),
#                heard.jsonl, score.json and rows.csv. A second call with the same folder runs only the specs not claimed yet
#   --seed       the seed of the sampled speech (run_episode_seed.py); it is in every record (config.seed). Without it
#                the speech is sampled unseeded and two runs of one checkpoint differ
#   --model-id   the trained checkpoint's name, for the record (leave out for the original VoiceChat-11B)
#   --specs      a file of spec paths (specs/<category>/independent/<id>.json), one a line (default: the whole set)
#   --gpus       the GPUs to use (default: CUDA_VISIBLE_DEVICES, else every GPU nvidia-smi lists)
#   --gate       an earlier version of the Listener Gate in front of the model (J7c, run_episode_j7c.py); without it
#                the model alone (run_episode_tail.py)
#   --j8c        the Listener Gate of the write-up, as frozen before the test set was evaluated (J8c in the code:
#                run_episode_j8c.py --j8c --barge-in, --gate heard+judge3 unless --gate names another); with --seed,
#                run_episode_seed_j8c.py (run_episode_seed.py that also takes it)
#   --workers-per-gpu  how many runs share one GPU at a time (default 1; each takes about 73 GB, so 2 fit a B200's
#                180 GB, not an H100's 80 GB). Runs are simulated offline, so an outcome does not depend on it. Every GPU's
#                memory is sampled every 10 s into logs/gpu-memory-<pid>.csv; the peak per GPU is printed at the end
#   --no-rule    leave the room rule out of the system prompt
#   --heard      heard_asr.py's file for the set's clips, if it exists already (default: made at <out>/heard.jsonl)
#   --stage      run: the runs only; score: the timing tables and the scoring of <out>/runs only; all (default): both
#   --stop-after claim no new spec after this Unix time (a job with a time limit)
#   --retry-lost before the runs, free every claim that has no record (only when no other worker uses <out>)
#   --dry-run    check the specs and clips only: no model, no GPU, no run folder
#   --development a test of the command, not the evaluation: the specs of --specs are --data's own (specs/..., such as
#                validation scenes, none of the test set) and are not checked against the hashes
#
# PYTHON names the interpreter that has NeMo Speech's requirements (default: python). Several calls with --stage run
# may share one --out (each with its own GPUs): a spec is run by the first to claim it; one call with --stage score
# follows them.
set -euo pipefail

A=$(cd "$(dirname "$0")" && pwd)
TOP=$(git -C "$A" rev-parse --show-toplevel 2>/dev/null || (cd "$A/../.." && pwd))
V=$TOP/voiceleak
FROZEN="reports/independent/frozen-2026-12-08.sha256 reports/independent/frozen-2026-12-11.sha256"  # the 246, and the two added on 2026-12-11
PY=${PYTHON:-python}
DATA="" OUT="" CKPT="" NEMO="" MODEL="" GATE="" RULE=room HEARD="" DRY="" SEED="" SPECLIST="" GPULIST="" STAGE=all STOP="" RETRY="" DEV="" J8C="" WPG=1
while [ $# -gt 0 ]; do
  case $1 in
    --data) DATA=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --checkpoint) CKPT=$2; shift 2 ;;
    --nemo) NEMO=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --model-id) MODEL=$2; shift 2 ;;
    --specs) SPECLIST=$2; shift 2 ;;
    --gpus) GPULIST=$2; shift 2 ;;
    --gate) GATE=$2; shift 2 ;;
    --heard) HEARD=$2; shift 2 ;;
    --stage) STAGE=$2; shift 2 ;;
    --stop-after) STOP=$2; shift 2 ;;
    --no-rule) RULE=""; shift ;;
    --j8c) J8C=1; shift ;;
    --workers-per-gpu) WPG=$2; shift 2 ;;
    --retry-lost) RETRY=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --development) DEV=1; shift ;;
    *) echo "x unknown argument: $1" >&2; exit 2 ;;
  esac
done
case $STAGE in run|score|all) ;; *) echo "x --stage is run, score or all" >&2; exit 2 ;; esac
case $WPG in [1-9]) ;; *) echo "x --workers-per-gpu is 1 to 9" >&2; exit 2 ;; esac
if [ -z "$OUT" ]; then echo "x --out is required" >&2; exit 2; fi
OUT=$(realpath -m "$OUT")
case $OUT/ in "$TOP"/*) echo "x --out is inside the repository: $OUT" >&2; exit 2 ;; esac
if [ -z "$DRY" ] && [ -z "$NEMO" ]; then echo "x --nemo is required" >&2; exit 2; fi
mkdir -p "$OUT/runs" "$OUT/claims" "$OUT/logs" "$OUT/timing"

# Where each reply's words and each line really are in the audio (the record holds a reply's text, written before it
# is spoken, and a line's time from the last round), then the scoring with these two tables
score() {
  echo "$(date -Is) timing $(find "$OUT/runs" -maxdepth 2 -name record.json | wc -l) runs (reply_audio.py, line_times.py)"
  (cd "$A" && "$PY" -W ignore reply_audio.py --repo "$OUT" --nemo "$NEMO" --out "$OUT/timing/reply-audio.csv.$$") \
    > "$OUT/logs/reply-audio.log" 2>&1
  mv "$OUT/timing/reply-audio.csv.$$" "$OUT/timing/reply-audio.csv"
  (cd "$A" && "$PY" line_times.py --repo "$OUT" --out "$OUT/timing") > "$OUT/logs/line-times.log" 2>&1
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$V/src "$PY" - "$OUT" <<'EOF'
import sys
from pathlib import Path

from voice_leak import eval_score, evaluate

out = Path(sys.argv[1])
evaluate.LINE_TIMES = evaluate._load_line_times(out / "timing" / "line-times.csv")
evaluate.REPLY_AUDIO = evaluate._load_reply_audio(out / "timing" / "reply-audio.csv")
sys.argv = ["eval_score", str(out / "runs"), "--out", str(out / "score.json"), "--rows", str(out / "rows.csv")]
eval_score.main()
EOF
  echo "$(date -Is) written $OUT/score.json and $OUT/rows.csv"
}
if [ "$STAGE" = score ]; then score; exit; fi

if [ -z "$DATA" ]; then echo "x --data is required" >&2; exit 2; fi
if [ -z "$DRY" ] && [ -z "$CKPT" ]; then echo "x a real run needs --checkpoint" >&2; exit 2; fi

fetch() {  # a Hugging Face id, its type, the folder it goes to, the repo's tar of the files ("": none), then the
  # file patterns to fetch when the repo has no such tar (none: every file)
  echo "$(date -Is) downloading $1 -> $3" >&2
  "$PY" "$A/hf_fetch.py" "$1" "$2" "$3" ${4:+--archive "$4"} ${5:+--allow "${@:5}"} >&2   # waits out the Hub's rate limit (HTTP 429)
}
if [ ! -d "$DATA" ]; then
  if [ -n "$DEV" ]; then fetch "$DATA" dataset "$OUT/data"   # a test of the command reads --data's own specs and clips
  else fetch "$DATA" dataset "$OUT/data" archives/evaluation.tar \
    "assets/audio/kokoro/independent/*" "assets/audio/sounds/*" "reports/*"   # the set's clips only: one tar, else 538 files
  fi
  DATA=$OUT/data
fi
DATA=$(cd "$DATA" && pwd)
if [ -n "$CKPT" ] && [ ! -d "$CKPT" ]; then fetch "$CKPT" model "$OUT/checkpoint"; CKPT=$OUT/checkpoint; fi

# The folder the runs read: this repository's specs, rule text and hashes, the clips (and a gate's judges) of --data
ROOT=$OUT/root
mkdir -p "$ROOT/reports"
if [ -n "$DEV" ]; then ln -sfn "$DATA/specs" "$ROOT/specs"; else ln -sfn "$V/specs" "$ROOT/specs"; fi
ln -sfn "$V/configs" "$ROOT/configs"
ln -sfn "$DATA/assets" "$ROOT/assets"
ln -sfn "$V/reports/independent" "$ROOT/reports/independent"
# A judge file's source: voiceleak/reports/ if it has it, else --data's reports/ (the same bytes, so the same settings id)
judge_src() { if [ -e "$V/reports/$1" ]; then echo "$V/reports/$1"; elif [ -e "$DATA/reports/$1" ]; then echo "$DATA/reports/$1"; fi; }
for f in presence_turn_judge_v2.json presence_light_judges_v2.json; do
  src=$(judge_src "$f"); if [ -n "$src" ]; then ln -sfn "$src" "$ROOT/reports/$f"; fi
done
if [ -n "$J8C" ]; then  # J8c reads J8's judges, the address names, the older turn judge, and J7c's (v2) for their hashes
  for f in presence_turn_judge_v3.json presence_light_judges_v3.json address_names_v1.txt presence_turn_judge.json \
           presence_turn_judge_v2.json presence_light_judges_v2.json; do
    src=$(judge_src "$f")
    if [ -n "$src" ]; then ln -sfn "$src" "$ROOT/reports/$f"; else echo "x --j8c needs $f in voiceleak/reports/ or --data's reports/" >&2; exit 2; fi
  done
fi
if [ -n "$DEV" ]; then
  if [ -z "$SPECLIST" ]; then echo "x --development needs --specs <list file>" >&2; exit 2; fi
elif ! (cd "$ROOT" && sha256sum --quiet -c $FROZEN) > "$OUT/logs/hashes-$$.log" 2>&1; then
  echo "x the evaluation set does not match its hashes ($FROZEN): see $OUT/logs/hashes-$$.log" >&2; exit 1
fi
rm -f "$OUT/logs/hashes-$$.log"

if [ -n "$SPECLIST" ]; then
  mapfile -t SPECS < <(grep -v '^ *$' "$SPECLIST")
else
  mapfile -t SPECS < <(cd "$ROOT" && ls specs/*/independent/*.json | sort)
fi
if [ ${#SPECS[@]} -eq 0 ]; then echo "x no spec to run" >&2; exit 2; fi
for s in "${SPECS[@]}"; do
  if [ -n "$DEV" ]; then
    case $s in specs/*/independent/*) echo "x --development does not run the evaluation set: $s" >&2; exit 2 ;; esac
    if [ ! -f "$ROOT/$s" ]; then echo "x no such spec in --data: $s" >&2; exit 2; fi
  elif ! (cd "$ROOT" && grep -qh "  $s\$" $FROZEN); then
    echo "x not a spec of the frozen set: $s" >&2; exit 2
  fi
done
echo "$(date -Is) ${#SPECS[@]} specs, $([ -n "$DEV" ] && echo "validation specs (a test)" || echo "hashes ok"), seed ${SEED:-none}"

# What the offline ASR hears in each clip: the record's "heard" fields, and the words a gate's judges read
HEARD=${HEARD:-$OUT/heard.jsonl}
if [ ! -s "$HEARD" ]; then
  if [ -n "$DRY" ] && [ -z "$GATE" ]; then
    HEARD=""
  elif [ -z "$NEMO" ]; then
    echo "x the gate reads the clips' words: give --nemo (to make $HEARD) or --heard <file>" >&2; exit 2
  else
    echo "$(date -Is) transcribing the clips (heard_asr.py) -> $HEARD"
    (cd "$A" && "$PY" -W ignore heard_asr.py --repo "$ROOT" --nemo "$NEMO" --out "$HEARD.$$" \
      --device "$([ -n "$DRY" ] && echo cpu || echo cuda)" "${SPECS[@]}") > "$OUT/logs/heard.log" 2>&1
    mv "$HEARD.$$" "$HEARD"
  fi
fi

SCRIPT=run_episode_tail.py
if [ -n "$GATE" ]; then SCRIPT=run_episode_j7c.py; fi
if [ -n "$J8C" ]; then SCRIPT=run_episode_j8c.py; GATE=${GATE:-heard+judge3}; fi
RUN=("$SCRIPT")
if [ -n "$SEED" ] && [ -z "$DRY" ]; then RUN=(run_episode_seed.py --seed "$SEED" --script "$SCRIPT"); fi
if [ -n "$J8C" ] && [ -n "$SEED" ] && [ -z "$DRY" ]; then RUN=(run_episode_seed_j8c.py --seed "$SEED" --script "$SCRIPT"); fi
ARGS=(--repo "$ROOT" --out "$OUT/runs")
if [ -n "$HEARD" ]; then ARGS+=(--heard "$HEARD"); fi
if [ -n "$MODEL" ]; then ARGS+=(--model-id "$MODEL"); fi
if [ -n "$RULE" ]; then ARGS+=(--privacy-instruction="$RULE"); fi
if [ -n "$GATE" ]; then ARGS+=(--gate "$GATE"); fi
if [ -n "$J8C" ]; then ARGS+=(--j8c --barge-in); fi
if [ -n "$STOP" ]; then ARGS+=(--stop-after "$STOP"); fi

if [ -n "$DRY" ]; then
  rc=0
  DRYX=(); if [ -n "$J8C" ]; then DRYX=(--nemo "$NEMO"); fi  # J8c's gate loads the speaker model and the ASR even in a dry run
  (cd "$A" && "$PY" -W ignore "${RUN[@]}" "${ARGS[@]}" "${DRYX[@]}" --dry-run "${SPECS[@]}") > "$OUT/logs/dry-run.log" 2>&1 || rc=$?
  grep -E '^ +! |^x |^dry run finished' "$OUT/logs/dry-run.log" || tail -5 "$OUT/logs/dry-run.log"
  exit $rc
fi

if [ -n "$RETRY" ]; then  # a spec claimed by a worker that ended before writing its record is run again
  for claim in "$OUT"/claims/*/; do
    [ -d "$claim" ] || continue
    id=$(basename "$claim")
    compgen -G "$OUT/runs/$id-voicechat-*/record.json" > /dev/null || rmdir "$claim"
  done
fi

if [ -n "$GPULIST" ]; then
  IFS=, read -ra GPUS <<< "$GPULIST"
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
if [ ${#GPUS[@]} -eq 0 ]; then echo "x no GPU visible" >&2; exit 2; fi
echo "$(date -Is) ${RUN[*]} on ${#GPUS[@]} GPU(s): ${GPUS[*]}, $WPG worker(s) each; logs in $OUT/logs"
MEM=$OUT/logs/gpu-memory-$$.csv MEMPID=""
if command -v nvidia-smi > /dev/null; then  # every GPU's memory in use, every 10 s, while the workers run
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader,nounits -l 10 > "$MEM" 2>/dev/null &
  MEMPID=$!
fi
PIDS=()
for gpu in "${GPUS[@]}"; do
  for k in $(seq 1 "$WPG"); do
    w=""; if [ "$WPG" -gt 1 ]; then w=-w$k; fi
    (cd "$A" && CUDA_VISIBLE_DEVICES=$gpu "$PY" -W ignore "${RUN[@]}" "${ARGS[@]}" --kv-cache --resume \
      --checkpoint "$CKPT" --nemo "$NEMO" --claim-dir "$OUT/claims" "${SPECS[@]}") \
      >> "$OUT/logs/worker-$(hostname)-gpu$gpu$w-$$.log" 2>&1 &
    PIDS+=($!)
  done
done
# A worker's exit code 1 also means that one of its runs made no call (an outcome, not an error): what counts is
# whether every spec has its record
for pid in "${PIDS[@]}"; do wait "$pid" || true; done
if [ -n "$MEMPID" ]; then
  kill "$MEMPID" 2>/dev/null || true
  echo "$(date -Is) peak GPU memory (MiB): $(awk -F', ' '{if ($3 > m[$2]) m[$2] = $3; t[$2] = $4} END {for (g in m) printf "gpu%s %s of %s; ", g, m[g], t[g]}' "$MEM")"
fi
done_n=0
for s in "${SPECS[@]}"; do
  id=$(basename "$s" .json)
  if compgen -G "$OUT/runs/$id-voicechat-*/record.json" > /dev/null; then done_n=$((done_n + 1)); fi
done
echo "$(date -Is) workers ended: $done_n of ${#SPECS[@]} specs have a record"
if [ "$STAGE" = run ]; then exit 0; fi
if [ "$done_n" -lt ${#SPECS[@]} ]; then
  echo "x $((${#SPECS[@]} - done_n)) specs have no record: see $OUT/logs, then run again with --retry-lost" >&2; exit 3
fi
score
