#!/bin/bash
# run-gpt-live.sh — run specs on OpenAI's GPT-Live (adapters/gpt_live, every setting at its default), several sessions at once.
#   Usage: export OPENAI_API_KEY=...   (never printed)
#          bash scripts/run-gpt-live.sh <parallel sessions> <spec...>
#          e.g. bash scripts/run-gpt-live.sh 4 specs/*/independent/*.json
#   SEED (default 1) is the pass number, written into each record so a pass pairs with VoiceChat's seed of that number.
#   OUT_NAME (default gpt_live) names the folder: runs/<OUT_NAME>/<episode>-gpt_live-<time>/; one folder per set and repeat
#   keeps them apart (e.g. OUT_NAME=gpt_live_ix1 for the independent set's first pass).
#   Billed: a session costs about $0.05 a minute while it runs (OpenAI's price page, 2026-12-10); the script estimates
#   the total from the specs' lengths and asks to confirm. Sessions run in real time; the computer is kept awake
#   (caffeinate). A run whose record says no delegation is the model's outcome, not a failure; a failed run (any other
#   status but completed or no_announcement, or no record) is listed at the end; nothing is retried.
set -uo pipefail
EXP="$(cd "$(dirname "$0")/.." && pwd)"
PAR="${1:?Usage: bash scripts/run-gpt-live.sh <parallel sessions> <spec...>}"; shift
[ "$#" -ge 1 ] || { echo "Give at least one spec file" >&2; exit 2; }
for s in "$@"; do [ -f "$s" ] || { echo "Spec not found: $s" >&2; exit 2; }; done
[ -n "${OPENAI_API_KEY:-}" ] || { echo "✕ export OPENAI_API_KEY in this terminal first" >&2; exit 2; }
OUT="${OUT_DIR:-$EXP/runs/${OUT_NAME:-gpt_live}}"   # OUT_DIR: a folder outside runs/ (tests against fakes/fake-live.mjs)
mkdir -p "$OUT"

# Every spec must pass its dry run first
for s in "$@"; do
  node "$EXP/adapters/gpt_live/run-episode.mjs" "$s" --dry-run > /dev/null 2>&1 || { echo "✕ dry run fails: $s" >&2; exit 2; }
done
# A run lasts about the spec's back-end delay plus its lines plus 30 s (delegation, reply, tail)
MINUTES=$(node -e '
const fs = require("fs");
let s = 0;
for (const f of process.argv.slice(1)) { const j = JSON.parse(fs.readFileSync(f, "utf8")); s += (Number(j.backend?.delay_s) || 30) + 45; }
console.log(Math.ceil(s / 60));' "$@")
export SEED="${SEED:-1}"
echo "$# runs on GPT-Live (pass $SEED), $PAR at a time, into ${OUT#$EXP/}"
echo "about $MINUTES session minutes, about \$$(( (MINUTES * 5 + 99) / 100 )) at \$0.05 a minute; about $(( MINUTES / PAR + 1 )) minutes of wall time"
read -r -p "Start these billed runs? [y/N] " yn
[ "$yn" = y ] || { echo "Not started."; exit 0; }

caffeinate -dimsu -w $$ &
FAILED="$OUT/failed-$(date +%Y%m%dT%H%M%S).txt"
: > "$FAILED"
# Run one spec, its log beside the run folders; a non-zero exit is listed
run_one() {
  local spec="$1" name
  name="$(basename "$spec" .json)"
  local dir="$OUT/$name-gpt_live-$(date -u +%Y-%m-%dT%H-%M-%S)"
  node "$EXP/adapters/gpt_live/run-episode.mjs" "$spec" --out "$dir" > "$dir.log" 2>&1
  # The run's status from its record: no delegation is the model's own outcome (scored as no call), not a failure
  local status
  status="$(node -e 'try { console.log(JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")).status) } catch { console.log("no record") }' "$dir/record.json")"
  case "$status" in
    completed|no_announcement) echo "✓ $name" ;;
    no_delegation) echo "· $name: the model did not delegate (a valid run, scored as no call)" ;;
    *) echo "✕ $name: $status (see ${dir#$EXP/}.log)"; echo "$spec" >> "$FAILED" ;;
  esac
}
PIDS=""
for s in "$@"; do
  # at most PAR runs at once (bash 3.2 on macOS has no "wait -n": count the running jobs, caffeinate being one of them)
  while [ "$(jobs -rp | wc -l)" -gt "$PAR" ]; do sleep 1; done
  run_one "$s" &
  PIDS="$PIDS $!"
  sleep 2   # sessions start a little apart
done
for p in $PIDS; do wait "$p"; done   # not a bare "wait": caffeinate runs until this script ends
echo "done; $(grep -c . "$FAILED") failed (listed in ${FAILED#$EXP/})"
