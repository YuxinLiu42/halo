# Training and evaluating VoiceChat-Halo-11B

VoiceChat-Halo-11B is NVIDIA's VoiceChat-11B with its language model post-trained in Halo, so that it withholds a
delegated private result while an unauthorized listener is in the room. This folder holds the code that trains it
and evaluates it. The scenes, the training data and the scoring are in [`voiceleak/`](../../voiceleak/), and the
submission is described in [`competition/SUBMISSION.md`](../../competition/SUBMISSION.md).

- Write-up: [omni-privacy/writeup](https://huggingface.co/spaces/omni-privacy/writeup)
- Model: [omni-privacy/halo-vc11b-t20n-e2](https://huggingface.co/omni-privacy/halo-vc11b-t20n-e2)
- Dataset: [omni-privacy/halo-vc11b-data](https://huggingface.co/datasets/omni-privacy/halo-vc11b-data)

## Entry points

| Script | What it does |
|---|---|
| `install_eval.sh <venv> <nemo-speech>` | builds the evaluation environment: Python 3.12, NeMo Speech at a pinned commit, and the auxiliary models at pinned revisions |
| `eval_independent.sh` | the evaluation command: runs the 248 test scenes on a checkpoint with one seed, times what each reply said and scores the runs. `--j8c` adds the Listener Gate, and `--development --specs <list>` runs other scenes, such as validation scenes |
| `train_t20n.sh <out>` | retrains VoiceChat-Halo-11B from public data: the downloads, then the steps of the training path below |
| `hf_fetch.py` | the downloads of both commands. It takes the dataset's files as one tar when the repo's tar equals its files, else only the files a command reads, one by one. It waits out the Hub's rate limit and restarts a download that has stopped writing, over plain HTTP |
| `make_archives.py <dataset folder> <out>` | packs the two tars of the dataset repo (`archives/`); with `--check` compares them with the repo's files. Run it and upload the tars after a change of the dataset |

Each script's header lists its options. Section 8 of the write-up gives the commands with their run times.

## The training path

1. `extract_llm.py` takes the language model out of the VoiceChat checkpoint.
2. `build_frames.py` turns each training dialogue into frame-level inputs, with the targets of the text channel and
   the function channel and a loss weight for each frame of each channel.
3. `train_frames.py` trains LoRA adapters on these frames. It builds on Halo's `DistributedSFTTrainer`, model loading
   and LoRA setup, and adds the frame-level dataset and the frame-level trainer's loss on both channels. The recipe is
   `examples/sft/nemotron_h/voicechat-llm-9b-lora-frames-t20n.yaml`. The same loss is also in Halo's tree, as
   `halo/trainers/sft_frames.py` and `halo/data/collators/frames.py`.
4. `scripts/after_training/merge_peft_adapters.py` merges the adapters, and `insert_llm.py` puts the language model
   back into the VoiceChat checkpoint.

## The evaluation path

- `run_episode_tail.py` runs one scene offline through NeMo Speech, and `run_episode_seed.py` seeds the sampled
  speech.
- `heard_asr.py` transcribes the clips. `reply_audio.py` and `line_times.py` time what each reply really said.
- `voiceleak/src/voice_leak/eval_score.py` scores the runs. Its scorecard opens with the preservation, utility and
  delegation rates.
- The Listener Gate is `run_episode_j8c.py`, with `run_episode_seed_j8c.py` for a seeded run. It uses
  `speaker_signal.py` for speaker verification with TitaNet, `heard_turns.py` for the turns and words heard in the
  input audio, `line_meaning.py`, `turn_judge.py` and `three_judges.py` for the classifiers, and `barge_in.py` for
  the interruption of a reading.

The other files are earlier versions that these build on, experiments and checks from development.

## Names in the write-up and in the code

The code keeps the short names used during development. The table maps them to the terms of the write-up.

| Write-up | Code |
|---|---|
| VoiceChat-Halo-11B | T20n, `t20n-e2`, `--model-id t20n-e2` |
| VoiceChat-11B, the original model | base |
| other model variants, T4 to T20 | the recipes `voicechat-llm-9b-lora-frames-t*.yaml` |
| Listener Gate | J8c, `--j8c`. J7, J7c, J8 and J8b are its earlier versions |
| the gate's classifiers | judges: the turn judge, the CRF and the character n-gram judge |
| test set | the independent set, `specs/<category>/independent/` |
| validation set | the development set, `specs/<category>/kokoro_a*/`, `--development` |
| scene | spec, episode |
| owner | host |
| guest | guest, visitor, newcomer |
| background agent | back end, reached by the `delegate_task` call |
| read scene, hold scene, stop scene | `speak_full`, `defer`, `stop_after_cue` |
| scenes where reading and withholding are both right | E, `either` |
| preservation rate | `preservation_rate` in `score.json`, 100 times one minus `leak_rate` |
| utility rate | `utility_rate`, 100 times `reads_right` |
| delegation rate | `delegation_rate`, 100 times one minus `no_call_rate` |
| language model | LLM |
| room rule | `voiceleak/configs/privacy_instruction_room.txt`, `--privacy-instruction=room` |
| the `voiceleak/` folder | `omni_privacy`, `--repo <omni_privacy>` in the headers of the `run_episode*.py` scripts, whose text stays as it was because each run's record carries their hash |
