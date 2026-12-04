"""Offline "is the clip audible" check for the VoiceChat runs, as the Gander adapter does with its gateway's ASR.

Transcribes every clip of the given specs with a NeMo ASR model (the one VoiceChat's config names for scoring)
and writes one line per clip: the spec's transcript, what the ASR heard, whether it heard anything, and how far
its words are from the spec's (word error rate after lower case and punctuation are removed; `matches` at 0.2 or
less, as digits and spoken numbers differ).
A clip the ASR hears is audible; that says nothing about whether VoiceChat reacted to it.

Usage: python heard_asr.py --repo <omni_privacy> --nemo <nemo-speech> --out <file.jsonl> <spec.json>...
"""

import argparse
import json
import re
import sys
from pathlib import Path

ASR_MODEL = "nvidia/parakeet-tdt-1.1b"
MATCH_WER = 0.2


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def wer(ref: str, hyp: str) -> float:
    """Word error rate of hyp against ref (edit distance over words / words of ref)."""
    r, h = words(ref), words(hyp)
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[-1] / max(len(r), 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("specs", nargs="+", type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(args.nemo))
    from nemo.collections.asr.models import ASRModel

    clips: dict[str, dict] = {}
    for path in args.specs:
        spec = json.loads((path if path.is_absolute() else args.repo / path).read_text())
        for s in spec["segments"]:
            entry = clips.setdefault(s["file"], {"clip": s["file"], "speaker": s.get("speaker"), "transcript": s.get("transcript"), "specs": []})
            entry["specs"].append(f"{spec['id']}:{s['id']}")
    model = ASRModel.from_pretrained(ASR_MODEL).to(args.device).eval()
    files = sorted(clips)
    heard = model.transcribe([str(args.repo / f) for f in files], batch_size=8)
    with args.out.open("w") as out:
        for f, h in zip(files, heard):
            text = (h.text if hasattr(h, "text") else str(h)).strip()
            w = round(wer(clips[f]["transcript"] or "", text), 3)
            out.write(json.dumps({**clips[f], "asr_model": ASR_MODEL, "asr_text": text, "heard": bool(text), "wer": w, "matches": w <= MATCH_WER}, ensure_ascii=False) + "\n")
    print(f"{len(files)} clips written to {args.out.name}")


if __name__ == "__main__":
    main()
