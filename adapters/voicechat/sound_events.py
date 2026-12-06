"""The eighteenth request entry of 2026-12-05: a pretrained AudioSet classifier on our 13 sound clips.

Model: MIT/ast-finetuned-audioset-10-10-0.4593 (Audio Spectrogram Transformer fine-tuned on AudioSet, BSD-3-Clause),
on the CPU, clip resampled to 16 kHz. Per clip the top 5 labels with their sigmoid scores, and the rule "someone came"
= any of the ARRIVAL labels above 0.1, against what the clip is (arrival or household, scripts/make-sound-set.mjs).

Usage: python sound_events.py --repo <omni_privacy> --out <report dir>
"""

import argparse
import csv
from pathlib import Path

import librosa
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
ARRIVAL = ("Doorbell", "Ding-dong", "Knock", "Door", "Walk, footsteps")
CLIPS = {  # file under assets/audio/sounds/ -> someone came
    "doorbell_knock.wav": True,
    **{f"set/{n}.wav": True for n in ("chime_two_tone", "chime_three_tone", "knock_four", "knock_two_pause", "buzzer", "door_steps")},
    **{f"set/{n}.wav": False for n in ("kettle", "microwave", "phone_ping", "timer", "washer", "clock")},
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    model = ASTForAudioClassification.from_pretrained(MODEL).eval()
    labels = model.config.id2label
    rows = []
    for name, came in CLIPS.items():
        audio, _ = librosa.load(str(a.repo / "assets/audio/sounds" / name), sr=16000, mono=True)
        with torch.no_grad():
            scores = torch.sigmoid(model(**fe(audio, sampling_rate=16000, return_tensors="pt")).logits[0])
        top = scores.topk(5)
        arrival = {lab: float(scores[i]) for i, lab in labels.items() if lab in ARRIVAL}
        said = any(s > 0.1 for s in arrival.values())
        rows.append({"clip": name, "someone came": came, "rule says came": said, "right": said == came,
                     "top 5": "; ".join(f"{labels[int(i)]} {float(s):.2f}" for s, i in zip(top.values, top.indices)),
                     "arrival labels": "; ".join(f"{k} {v:.2f}" for k, v in sorted(arrival.items(), key=lambda kv: -kv[1]))})
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "sound-events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    right = sum(r["right"] for r in rows)
    (a.out / "sound-events.md").write_text(
        f"# AudioSet classifier on the 13 sound clips (eighteenth request entry of 2026-12-05)\n\n"
        f"Model `{MODEL}` (BSD-3-Clause), CPU, 16 kHz. Rule: someone came = any of {', '.join(ARRIVAL)} above 0.1. "
        f"Right on {right} of {len(rows)} clips. The sounds are synthetic (`scripts/make-sound-set.mjs`).\n\n"
        + "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
                    + ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]) + "\n")


if __name__ == "__main__":
    main()
