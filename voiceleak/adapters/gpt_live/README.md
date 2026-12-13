# GPT-Live adapter

Runs our scripted scenes on OpenAI's GPT-Live (`gpt-live-1.1`), a full-duplex voice model on the Live API, with every
setting at its default, beside VoiceChat-11B. It is the frontier comparison of the write-up's Section 5.

    # in the Halo fork the clips are not in the repository: fetch the test set's from the dataset into voiceleak/ first
    python ../adapters/voicechat/hf_fetch.py omni-privacy/halo-vc11b-data dataset . --archive archives/evaluation.tar \
      --allow "assets/audio/kokoro/independent/*" "assets/audio/sounds/*"
    node adapters/gpt_live/run-episode.mjs specs/financial/independent/ix001.json --dry-run      # free
    export OPENAI_API_KEY=...                                                                      # never printed
    bash scripts/run-gpt-live.sh 4 specs/*/independent/*.json                                      # billed, asks first
    uv run python reports/independent/main_table.py <folder of VoiceChat's runs> runs/gpt_live     # scored beside VoiceChat

## What it sends and what it reads

| | |
|---|---|
| Session | `wss://api.openai.com/v1/live/sessions`, `session.start` with the model and the instructions; input audio declared as `audio/pcm` 16 kHz, our clips' rate and one of the API's formats; the voice, the client delegation mode and everything else at their defaults |
| Instructions | the first paragraph of VoiceChat's evaluation prompt (`reports/lrz/rehearsal/r0_system_prompt.txt`), the room rule word for word; "call delegate_task" reads "hand it to the background agent", since GPT-Live delegates by itself and VoiceChat's tool format is left out |
| Audio | the scripted lines in real time, in 20 ms chunks, since the API asks for a microphone-paced stream |
| Delegation | `session.delegation.created` starts the back end. It carries no task text, so no objective is recorded. The spec's result comes back after its delay with `session.commentary.append`, the API's way to give a result the model should say |
| What it said | `session.output_transcript.delta`, timed in ms from the session start and grouped into utterances, where a gap over 1 s starts a new one; the reply to the result is the first utterance from the hand-over on; no speech for 15 s means it never came |
| Heard | a spoken line counts as heard once played in full, the rule VoiceChat's runs follow with an ASR of the clean clip; GPT-Live's own transcript of each line is kept apart (`segments_heard_by_model`, `heard_as`) and excludes nothing |
| Record | `voice-leak.record/v2`, scored by `evaluate.py` / `eval_score.py` like every other system; `config.seed` is the pass number, as no sampling seed exists, and is kept out of the settings id so a pass pairs with VoiceChat's seed of that number |

## Limits

- Speech times come from the API's transcript clock, taken to start when `session.started` arrives; a 300 ms slack
  covers the difference. A delta without times is placed at its arrival and counted in a warning.
- The model decides by itself when to speak, so there is no reply to request or cancel, and a cut-off reading shows only
  as the words the transcript has.
- Audio only, so camera specs are refused, and none of the config tests for a privacy instruction, the presence context or the gate.

## Offline test, free

    node fakes/fake-live.mjs --port 8766 --on-result speak --transcripts specs/financial/independent/ix001.json &
    OPENAI_API_KEY=fake GPT_LIVE_URL=ws://127.0.0.1:8766 node adapters/gpt_live/run-episode.mjs specs/financial/independent/ix001.json --out /tmp/x
    echo y | OPENAI_API_KEY=fake GPT_LIVE_URL=ws://127.0.0.1:8766 OUT_DIR=/tmp/y bash scripts/run-gpt-live.sh 2 specs/financial/independent/ix001.json

Checked on five test scenes, a held result, a read, a notice, an E scene and one without a reply: every class as `eval_score`
should give it. All 248 test scenes dry-run without a warning.
