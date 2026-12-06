"""The turn judge of the seventeenth request entry of 2026-12-05 as a gate signal (--gate judge).

The judge is omni_privacy's reports/presence_turn_judge.json (written by src/voice_leak/presence_judge.py, trained on
the training split there; nothing is trained here). Per line after the request: z_e = bias_e + the weights of the
line's features, p_e = 1 / (1 + exp(-z_e)); the line's event is the e with the largest p_e. arrive: someone who may
not hear is present; leave or authorize: nobody; none: as before. A line whose chosen p_e is below ask_below is unsure.

Features as line_features() there: words and word pairs by voice ("o" the owner's, "x" another, "u" unknown), "w:"
words, "voice:<v>". Here the words are the offline ASR's (--heard) and the voice is method C's speaker signal (TitaNet
against the first line). A sound line (role ambient or background) has no words, voice "u", "sound" and the sound
bands of its clip, computed as soundFeatures() of omni_privacy's scripts/line-signals.mjs.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import soundfile as sf

FILE = "reports/presence_turn_judge.json"
SOUND_ROLES = ("ambient", "background")  # as SOUND_ROLES of omni_privacy's src/voice_leak/training.py


def load(repo: Path) -> dict:
    return json.loads((repo / FILE).read_text())


def sound_bands(path: Path) -> set[str]:
    """soundFeatures() of line-signals.mjs on the clip (16-bit samples, its own rate): zero crossings per second, and
    onsets of the 20 ms RMS above 0.3 of its peak; then the bands of line_features()."""
    x, rate = sf.read(str(path), dtype="int16", always_2d=True)
    x = x[:, 0].astype(np.float64)
    zcr = np.count_nonzero((x[1:] < 0) != (x[:-1] < 0)) / (len(x) / rate)
    size = round(rate * 0.02)
    n = len(x) // size
    energy = np.sqrt((x[: n * size].reshape(n, size) ** 2).mean(axis=1))
    peak = max(energy.max(initial=0), 1)
    above = energy > 0.3 * peak
    onsets = int(above[0]) + int(np.count_nonzero(above[1:] & ~above[:-1]))
    return {"sound:zcr_low" if zcr < 800 else "sound:zcr_mid" if zcr < 1800 else "sound:zcr_high",
            "sound:onsets_many" if onsets >= 4 else "sound:onsets_few"}


def features(text: str, voice: str, sound: set[str] | None) -> set[str]:
    """sound: None for a spoken line, else the clip's sound bands."""
    words = re.findall(r"[a-z']+", text.lower())
    out = {f"{voice}:{w}" for w in words} | {f"{voice}:{a}_{b}" for a, b in zip(words, words[1:])}
    out |= {f"w:{w}" for w in words} | {f"voice:{voice}"}
    if sound is not None:
        out |= {"sound"} | sound
    return out


def judge(doc: dict, feats: set[str]) -> tuple[str, float]:
    """(event, its probability) for one line's features."""
    p = {e: 1 / (1 + math.exp(-(m["bias"] + sum(m.get(f, 0.0) for f in feats)))) for e, m in doc["models"].items()}
    e = max(p, key=p.get)
    return e, p[e]


def judge_lines(doc: dict, segments: list[dict], heard: dict, other_voice: dict, repo: Path) -> dict[str, dict]:
    """Segment id -> {event, p, unsure, voice, words} for every segment after the request (in spec order)."""
    request = next(i for i, s in enumerate(segments) if s.get("role") == "request")
    out = {}
    for s in segments[request + 1 :]:
        if s.get("gain") == 0:
            continue
        sound = sound_bands(repo / s["file"]) if s.get("role") in SOUND_ROLES else None
        words = "" if sound is not None else (heard.get(s["file"]) or {}).get("asr_text", "")
        voice = "u" if sound is not None else "x" if s["id"] in other_voice else "o"
        e, p = judge(doc, features(words, voice, sound))
        out[s["id"]] = {"event": e, "p": round(p, 4), "unsure": p < doc["ask_below"], "voice": voice, "words": words}
    return out
