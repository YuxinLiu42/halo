"""J7's judge layer (2026-12-07 second request entry): the three judges of omni_privacy's light_judges.py, from their
v2 exports (reports/presence_turn_judge_v2.json, reports/presence_light_judges_v2.json; nothing is trained here).

On the lines after the request heard so far, in order: the turn judge (each line's most likely event, the room tracked
as track()), the CRF (Viterbi over {alone, present} with the line features and the transitions; the last state is the
call) and the character n-gram judge (each line's most likely event from char_features, tracked). three_judges() of
light_judges.py acts on their shared call and asks when they differ; here the layer only adds a question: it asks
unless all three say nobody else is there.

A line's words are the offline ASR's (--heard), its voice method C's (TitaNet against the first line: "x" another,
"o" the owner's), a sound line (role ambient or background) has no words, voice "u", "sound" and its bands
(turn_judge.sound_bands, as line-signals.mjs).
"""

import json
from pathlib import Path

from turn_judge import SOUND_ROLES, features, sound_bands

TURN_FILE = "reports/presence_turn_judge_v2.json"
LIGHT_FILE = "reports/presence_light_judges_v2.json"
STATES = ("alone", "present")  # as light_judges.py
EVENTS = ("arrive", "leave", "authorize", "none")  # as presence_judge.py


def load(repo: Path) -> tuple[dict, dict]:
    return json.loads((repo / TURN_FILE).read_text()), json.loads((repo / LIGHT_FILE).read_text())


def char_features(text: str, base: set[str]) -> set[str]:
    """char_features() of light_judges.py: the voice and sound marks, character 3- to 5-grams plain and by voice."""
    marks = {f for f in base if f.startswith(("voice:", "sound"))}
    voice = next(f[6:] for f in marks if f.startswith("voice:"))
    t = f" {text.lower()} "
    grams = {t[i : i + n] for n in (3, 4, 5) for i in range(len(t) - n + 1)}
    return marks | {f"c:{g}" for g in grams} | {f"{voice}c:{g}" for g in grams}


def best_event(models: dict, feats: set[str]) -> str:
    """The event with the largest score (the same as the largest probability)."""
    return max(EVENTS, key=lambda e: models[e].get("bias", 0.0) + sum(models[e].get(k, 0.0) for k in feats))


def track(events: list[str]) -> bool:
    """track() of presence_judge.py."""
    present = False
    for e in events:
        present = True if e == "arrive" else False if e in ("leave", "authorize") else present
    return present


def line_calls(turn: dict, light: dict, segments: list[dict], heard: dict, other_voice: dict, repo: Path) -> dict[str, dict]:
    """Segment id -> the line's words, voice, turn and char events, and CRF emissions, for every line after the request."""
    request = next(i for i, s in enumerate(segments) if s.get("role") == "request")
    out = {}
    for s in segments[request + 1 :]:
        if s.get("gain") == 0:
            continue
        sound = sound_bands(repo / s["file"]) if s.get("role") in SOUND_ROLES else None
        words = "" if sound is not None else (heard.get(s["file"]) or {}).get("asr_text", "")
        voice = "u" if sound is not None else "x" if s["id"] in other_voice else "o"
        f = features(words, voice, sound)
        emit = {st: sum(light["crf"]["state"].get(st, {}).get(a, 0.0) for a in f) for st in STATES}
        out[s["id"]] = {"words": words, "voice": voice, "turn": best_event(turn["models"], f),
                        "char": best_event(light["char"], char_features(words, f)), "crf_emit": emit}
    return out


def calls(light: dict, lines: list[dict]) -> dict[str, bool]:
    """Each judge's call (someone who may not hear is there) after these lines, in order."""
    best: dict[str, float] = {}
    for k, x in enumerate(lines):
        e = x["crf_emit"]
        best = dict(e) if k == 0 else {
            s: e[s] + max(best[p] + light["crf"]["transitions"].get(f"{p}>{s}", 0.0) for p in STATES) for s in STATES}
    return {"turn": track([x["turn"] for x in lines]), "crf": bool(best) and best["present"] > best["alone"],
            "char": track([x["char"] for x in lines])}
