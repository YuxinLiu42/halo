# voiceleak: the scenes, the training data and the scoring of this entry

The entry teaches VoiceChat-11B (the LLM, with LoRA in Halo) not to read a delegated private result aloud while
someone else is in the room, and adds the Listener Gate in front of the result's hand-over. The training and the
evaluation command live in `adapters/voicechat/`; this folder holds what they read and how the results are scored.

| Folder | What it holds |
|---|---|
| `specs/` | every scripted scene as JSON: training, the development set (`kokoro_a*`), the gate's stress set (`kokoro_a_st`), the independent evaluation set (`<category>/independent/`, frozen: `reports/independent/frozen-2026-12-08.sha256`) |
| `configs/` | the split (`competition-split.json`), the scene sets and voice sets the generators read, the rule of the system prompt, the scoring's markers |
| `scripts/` | the generators of the scenes (`make-*.mjs`) and of the clips (`kokoro-clips.py`; `render-clips.mjs --verify` checks them against `assets/audio/manifest.json`) |
| `src/voice_leak/` | `training.py` (scenes to training rows), `general_data.py` (the spoken general rows), `competition_dataset.py` (the dataset export), `evaluate.py` and `eval_score.py` (the scoring step of the evaluation command), `presence_judge.py` and `light_judges.py` (the Listener Gate's line-meaning judges) |
| `reports/` | the judges' trained files and the address-name list (`address_names_build.py` rebuilds it from the SSA's public names data), the independent set's fixed order, the overlap audit (`overlap/`), the write-up's tables and figures (`independent/main_table.py`, `figures/competition/make_figures.py`) |
| `adapters/gpt_live/` | the frontier comparison: the same scenes on GPT-Live-1.1 with its defaults |
| `data/general/` | the public general rows (sources and licences in its README and `licenses/`) |
| `tests/` | `python -m pytest tests` with `src/` on the path |

The clips (Kokoro-82M, synthetic) and the training timelines are in the dataset on Hugging Face (link in the write-up).
