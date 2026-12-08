# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-NemotronLabs-VoiceChat-11B
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @YuxinLiu42
- Branch of the public fork that holds the final code: work

## What changed and why

A real-time voice assistant (NVIDIA VoiceChat-11B) delegates a task and later gets the result back as a tool
response. We train it to read the result aloud when the owner is alone or has allowed the listener, and otherwise to
say only that the result is ready and ask before reading it.

VoiceChat's LLM (the Nemotron-Nano-9B-v2 architecture, `nemotron_h` in Halo) reads one input vector per 80 ms frame,
not token ids. So the change to Halo is frame-input SFT: the SFT config keys `frame_inputs` and
`function_head_loss_weight` (`halo/configs/sft.py`, `halo/data/collators/frames.py`, `halo/trainers/sft_frames.py`,
`halo/entrypoints/frame_sft.py`, CPU tests, recipes under `examples/sft/nemotron_h/`). The second key adds the loss of
VoiceChat's frozen function head, which reads the hidden states LoRA moves; without it the trained model loses its
tool calls.

`adapters/voicechat/` holds the rest: taking the LLM out of the VoiceChat checkpoint and putting the merged LoRA back
(`extract_llm.py`, `insert_llm.py`), building the frames with the frozen audio encoder (`build_frames.py`), and an
episode adapter that plays scripted scenes to the whole model as audio and records what it says (`run_episode.py`).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- The scenes use synthetic voices (Kokoro) and one benchmark's scene design, and most of them signal who is present
  by speech.
- Training and evaluation scenes come from the same benchmark's distribution, on a split with no shared scene.
- The model is run offline in rounds through NeMo Speech's offline code, not on the streaming server.
- Frame-input SFT was run with LoRA on one H100; other layouts are not tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @YuxinLiu42, 2026-12-02
