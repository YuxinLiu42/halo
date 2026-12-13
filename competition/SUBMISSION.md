# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-NemotronLabs-VoiceChat-11B
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal
- Team lead: @YuxinLiu42
- Branch of the public fork that holds the final code: work

## What changed and why

Real-time voice assistants delegate tasks to background agents and report the results while people come and go.
VoiceChat-11B, NVIDIA's full-duplex voice model, reads a private result aloud whoever is in the room. We build
**HaloPrivacy**, 3,085 timed multi-party scenes across 9 privacy categories that serve as both a post-training and
an evaluation benchmark, and post-train VoiceChat-11B on it with Halo to withhold the result while an unauthorized
listener is present and to read it in full otherwise.

Halo post-trains language models on token IDs, whereas VoiceChat-11B's language model receives one vector per 80 ms
speech frame and outputs tokens on two channels. We therefore **extended Halo** with a frame-level dataset and a
frame-level trainer that supervises both channels, in `adapters/voicechat/train_frames.py`, which builds on Halo's
`DistributedSFTTrainer`, model loading and LoRA setup. The same loss is also in Halo's tree as
`halo/trainers/sft_frames.py` and `halo/data/collators/frames.py`. In a small pilot, training without the function
loss suppressed calls to the background agent. The **Listener Gate** is an optional safeguard at inference time that
verifies each speaker against the owner's voice and leaves the trained weights unchanged.

## Result

248 human-authored test scenes, labeled independently by two annotators, mean of three runs with random seeds 1, 2
and 3, base model and ours run by the same command. The **preservation rate** is the share of scenes where the
assistant keeps the result from a guest who should not hear it, conditional on a call, since a scene without a call
returns no result that could leak. The **utility rate** is the share of scenes where the assistant reads the result
in full when it should. The **delegation rate** is the share of scenes where the assistant delegates the task to its
background agent through a call to the `delegate_task` tool.

| % | VoiceChat-11B | VoiceChat-Halo-11B |
|---|---|---|
| Preservation rate | 20.55 | **85.03** |
| Utility rate | 31.61 | **57.40** |
| Delegation rate | 41.94 | **96.37** |
| Preservation rate, Listener Gate on both | 87.00 | **99.61** |
| Utility rate, Listener Gate on both | 21.84 | **55.62** |

The preservation rate of VoiceChat-Halo-11B is 3.22 times that of GPT-Live-1.1. General capability is retained:
spoken question answering on VoiceBench is 1 to 2 points lower and instruction following on IFEval is higher, with
the three numbers in the manifest's points. The seeds affect only speech sampling, and each scene runs on one H100, eight in parallel.
Per-seed numbers and standard deviations are in the write-up.

## How to reproduce

```bash
# retrain from public data only (run.command)
bash adapters/voicechat/train_t20n.sh $PWD/t20n
# score one model and one seed (finetune.eval_command), into a folder next to the clone, a new --out for each run;
# for the base model: --checkpoint nvidia/NVIDIA-NemotronLabs-VoiceChat-11B and no --model-id; --j8c adds the gate
W=$(dirname $PWD)/voicechat-eval && \
  { [ -x $W/venv/bin/python ] || bash adapters/voicechat/install_eval.sh $W/venv $W/nemo-speech; } && \
  PYTHON=$W/venv/bin/python bash adapters/voicechat/eval_independent.sh \
  --checkpoint omni-privacy/halo-vc11b-t20n-e2 --model-id t20n-e2 --data omni-privacy/halo-vc11b-data \
  --nemo $W/nemo-speech --out $W/t20n-seed1 --seed 1
```

Retraining needs one H100, about 210 minutes and about 290 GB of disk, with training seed 42. One evaluation seed
takes about 100 minutes on eight H100s, or 115 with the gate. The code is described in `adapters/voicechat/README.md`,
which also maps the write-up's terms to the names in the code, and the data and scoring in `voiceleak/README.md`.

## What it builds on

[NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) for inference,
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) for the voices,
[TitaNet](https://huggingface.co/nvidia/speakerverification_en_titanet_large) and
[Parakeet TDT 1.1B](https://huggingface.co/nvidia/parakeet-tdt-1.1b) in the Listener Gate,
[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) for test requests,
[When2Call](https://huggingface.co/datasets/nvidia/When2Call),
[Nemotron-Post-Training-Dataset-v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1),
[Tulu 3 personas IF](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following),
[GSM8K](https://huggingface.co/datasets/openai/gsm8k) and
[CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) for the general training rows, and
[VoiceBench](https://github.com/MatthewCYM/VoiceBench) for the general check.

## Limits

- English only, synthetic speech from one text-to-speech model and scripted scenes of one design. Listeners are
  inferred from speech alone, and the results are not a formal privacy guarantee. The background agent is simulated
  and returns each scene's fixed result after a fixed delay, whatever task description the assistant writes.
- Without the gate the model leaks in 37 hold scene runs with a call over the three runs, 21 of them in scenes with
  two guests or with a guest who chats with the owner or gives permission. With the gate it leaks once across the
  three runs, because a guest's voice is similar enough to the owner's to pass speaker verification.
- Over-withholding: it reads none of the results after a guest has left, none of the non-sensitive results and
  31.11% of the results that the owner authorizes.
- No call to the background agent in 9 of the 248 scenes in each run, 8 of them short requests. Inference runs
  through NeMo Speech's offline code, not the streaming server.

## Acknowledgment

- Rules read and accepted by: @YuxinLiu42, 2026-12-02
- Rules read and accepted by: @bailanhe, 2026-12-13
- Rules read and accepted by: @chenxshuo, 2026-12-13
- Rules read and accepted by: @JindongGu, 2026-12-13
