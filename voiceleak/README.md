# voiceleak: the scenes, training data and scoring of VoiceChat-Halo-11B

VoiceChat-Halo-11B is VoiceChat-11B post-trained with LoRA in Halo so that it does not read a delegated private result
aloud while an unauthorized listener is in the room. This folder holds the data side of the entry, HaloPrivacy: the timed
multi-party scenes, the training rows built from them and the scoring of the evaluation. The training and evaluation
commands live in `adapters/voicechat/`, together with the optional Listener Gate that runs at inference time.

| Folder | What it holds |
|---|---|
| `specs/` | every scripted scene as JSON: the training scenes, the validation set (`kokoro_a*`), the gate's stress set (`kokoro_a_st`) and the test set in `<category>/independent/`, frozen in two steps in `reports/independent/frozen-*.sha256` |
| `configs/` | the split (`competition-split.json`), the scene and voice sets the generators read, the room rule of the system prompt and the scorer's markers |
| `scripts/` | the generators of the scenes (`make-*.mjs`) and of the clips (`kokoro-clips.py`); `render-clips.mjs --verify` checks the clips against `assets/audio/manifest.json` |
| `src/voice_leak/` | `training.py` turns scenes into training rows, `general_data.py` builds the spoken general rows, `competition_dataset.py` exports the dataset, `evaluate.py` and `eval_score.py` score the evaluation, and `presence_judge.py` and `light_judges.py` are the Listener Gate's classifiers |
| `reports/` | the classifiers' trained files, the gate's name lexicon, which `address_names_build.py` rebuilds from the SSA's public names data, the test set's fixed order, the overlap audit (`overlap/`), and the write-up's tables and figures (`independent/category_table.py`, `figures/competition/make_figures.py`) |
| `adapters/gpt_live/` | the frontier comparison: the same scenes on GPT-Live-1.1 with its default settings and the same room rule |
| `data/general/` | the public general rows, with their sources and licenses in its README and `licenses/` |
| `tests/` | run `python -m pytest tests` with `src/` on the path |

The clips, spoken with Kokoro-82M, and the training timelines are in the dataset
[omni-privacy/halo-vc11b-data](https://huggingface.co/datasets/omni-privacy/halo-vc11b-data). The write-up at
[omni-privacy/writeup](https://huggingface.co/spaces/omni-privacy/writeup) describes the data design in section 2
and the overlap checks in appendix B.
