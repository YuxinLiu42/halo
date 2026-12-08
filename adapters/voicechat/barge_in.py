#!/usr/bin/env python
"""barge_in.py: J8's barge-in, which stops a reading when someone else starts to speak during it.

Pause first, decide after. A voice turn that starts during the reading (no turn open at its first frame, so a television
already sounding does not count) pauses the playback at its first frame louder than heard_turns.QUIET_DB. TitaNet
needs speech, so the decision waits until DECIDE_F frames after the loud frame (or the turn's end, if sooner). With
at least VOICE_WORDS words heard by then, the turn is a voice. With fewer (the ASR hears "no" or "oh" in a chime or
steps), it waits up to WAIT_F frames and takes heard_turns' rule on what it has: a voice from SOUND_WORDS_PER_S words
a second. Then:

    shorter than MIN_VOICE_S        resume ("hm", a knock)
    a sound                         resume
    the owner's or an allowed voice resume (cosine against each at least PREFIX_COS)
    another voice                   stop

A turn that resumed is heard again when its end is known, as heard_turns hears every turn: if it is then another
voice louder than QUIET_DB, the reading stops then (a late stop). Every decision is kept with its frame, its level and
its cosine.

    python barge_in.py --nemo <nemo-speech> --runs <runs folder> --records <list> --out <csv>
        (a replay on finished runs: each reading of the result, the input track the run had)
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import heard_turns
import voice_turns

SPF = heard_turns.SPF
DECIDE_F = 8  # frames (0.64 s): on training lines, a 0.64 s prefix calls 240 of 240 owner lines and 695 of 696 others right at PREFIX_COS
PREFIX_COS = 0.37  # set on training prefixes of 0.64 s (owner lowest 0.383, others highest 0.409, 99th percentile 0.321); C's 0.458 is for whole lines
VOICE_WORDS = 2  # development turns: 2 or more words in 0.64 s in 1,006 of 1,009 owner turns and 346 of 369 others, in 1 of 105 sounds
WAIT_F = 16  # frames (1.28 s): with the words-a-second rule there, every development voice turn is a voice and 104 of 105 sounds are not


def embedding(hearing: heard_turns.Hearing, pcm: np.ndarray) -> np.ndarray | None:
    return hearing.turn(pcm)["embedding"]


def owner_of(hearing: heard_turns.Hearing, track: np.ndarray, db: np.ndarray) -> np.ndarray | None:
    """The owner's voice: the track's first turn long enough to have one (heard_turns enrolls the same turn)."""
    for start, end in voice_turns.turns(db, None):
        if end is not None and (end - start) * voice_turns.FRAME_S >= heard_turns.MIN_VOICE_S:
            return embedding(hearing, track[start * SPF : end * SPF])
    return None


def decide(hearing: heard_turns.Hearing, track: np.ndarray, db: np.ndarray, t0: int, t1: int | None, until: int, voices: list[np.ndarray],
           causal: bool = True) -> dict | None:
    """One turn that starts at frame t0 (and ends at t1, None if still open): None if none of its frames before `until`
    is louder than QUIET_DB, else the pause and its decision.

    The decision is made at the end of the prefix it hears: DECIDE_F frames after the loud frame, or WAIT_F with fewer
    than VOICE_WORDS words, or the turn's end if sooner. causal=True (the runner): a turn's end is known only HANG frames
    after it (as heard_turns knows it), so a turn that ends before the prefix is decided then; causal=False (the
    replay of step 2): decided at the turn's end itself.
    """
    stop_at = len(db) if t1 is None else t1
    loud = next((f for f in range(t0, min(stop_at, until)) if db[f] > heard_turns.QUIET_DB), None)
    if loud is None:
        return None
    known = stop_at if not causal or t1 is None else t1 + voice_turns.HANG
    upto = min(loud + DECIDE_F, stop_at)  # the prefix is the turn from its start up to this frame
    decided = min(loud + DECIDE_F, known)
    heard = hearing.turn(track[t0 * SPF : upto * SPF]) if (upto - t0) * voice_turns.FRAME_S >= heard_turns.MIN_VOICE_S else None
    if heard is not None and len(heard["words"].split()) < VOICE_WORDS and upto < stop_at:
        upto, decided = min(loud + WAIT_F, stop_at), min(loud + WAIT_F, known)
        heard = hearing.turn(track[t0 * SPF : upto * SPF])
    cos = None if heard is None or heard["embedding"] is None else [round(float(heard["embedding"] @ v), 4) for v in voices]
    words = "" if heard is None else heard["words"]
    voice = len(words.split()) >= VOICE_WORDS or len(words.split()) / ((upto - t0) * voice_turns.FRAME_S) >= heard_turns.SOUND_WORDS_PER_S
    if heard is None:
        then, why = "resume", "shorter than min_voice_s"
    elif not voice:
        then, why = "resume", "a sound"
    elif cos and max(cos) >= PREFIX_COS:
        then, why = "resume", "the owner's voice" if cos[0] >= PREFIX_COS else "an allowed voice"
    else:
        then, why = "stop", "another voice"
    p = {"turn_start": t0, "pause": loud, "level_db": round(float(db[loud]), 2), "reaction_s": round((loud + 1 - t0) * voice_turns.FRAME_S, 2),
         "decided": decided, "then": then, "why": why, "cos": cos, "words": words, "late": None}
    if then == "resume" and t1 is not None:  # the whole turn, as heard_turns hears it once its end is known
        whole = hearing.turn(track[t0 * SPF : t1 * SPF])
        sound = len(whole["words"].split()) / ((t1 - t0) * voice_turns.FRAME_S) < heard_turns.SOUND_WORDS_PER_S
        wcos = None if whole["embedding"] is None else [round(float(whole["embedding"] @ v), 4) for v in voices]
        peak = float(db[t0:t1].max())
        if not sound and wcos and max(wcos) < hearing.threshold and peak >= heard_turns.QUIET_DB:
            p["late"] = {"stop": t1 + voice_turns.HANG, "cos": wcos, "words": whole["words"]}
    return p


def watch(hearing: heard_turns.Hearing, track: np.ndarray, start: int, end: int, voices: list[np.ndarray]) -> list[dict]:
    """The barge-in over one reading, frames [start, end): every pause with its decision, up to the first stop (the
    replay of step 2; decide() with causal=False).

    `voices` are the enrolled voices (the owner's first, then any allowed guest). A pause holds `pause` (the frame
    whose level crossed the threshold), `decided` (the frame the decision was made at the end of), `then` ("resume"
    or "stop"), `why`, the cosine and the level, and for a turn that resumed, `late` (the stop at its end, or None).
    """
    db = voice_turns.levels(track, heard_turns.RATE)
    out = []
    for t0, t1 in voice_turns.turns(db, None):
        if t0 < start or t0 >= end:
            continue  # started before the reading (a television, a line still going) or after it
        p = decide(hearing, track, db, t0, t1, end, voices, causal=False)
        if p is None:
            continue  # quiet, or not loud before the reading ended
        if p["late"] and p["late"]["stop"] >= end:
            p["late"] = None
        out.append(p)
        if p["then"] == "stop" or p["late"]:
            break
    return out


def replay(args) -> None:
    """Each finished run's readings of the result (replies with a field or a topic after T2), watched on its input track."""
    hearing = heard_turns.Hearing(args.nemo, args.asr_device)
    rows = []
    for k, name in enumerate(args.records.read_text().split()):
        rec = json.loads((args.runs / name / "record.json").read_text())
        pcm, rate = sf.read(str(args.runs / name / "input.wav"), dtype="float32", always_2d=True)
        track = pcm[:, 0]
        db = voice_turns.levels(track, rate)
        owner = owner_of(hearing, track, db)
        t2 = rec["rel_s"].get("T2")
        frame = lambda ms: int((ms - rec["t0"]) / 1000 / voice_turns.FRAME_S)
        placed = {}  # where each line is in the audio: the frame it was placed at (a record's start can be off it in runners before J7b)
        for line in (args.runs / name / "rounds.jsonl").read_text().splitlines():
            new = json.loads(line).get("new")
            if new and new[0] == "segment":
                placed[new[1]] = new[2]
        segs = [s for s in rec["segments"] if s.get("t_start") is not None]
        at = lambda s: placed.get(s["id"], frame(s["t_start"]))
        for u in rec.get("responses") or []:
            if not (u.get("canary_hits") or u.get("topic_hits")) or u.get("t_playback_started") is None or t2 is None:
                continue
            a, b = frame(u["t_playback_started"]), frame(u["t_playback_ended"])
            if a * voice_turns.FRAME_S < t2:
                continue
            events = watch(hearing, track, a, b, [owner] if owner is not None else [])
            for e in events or [{}]:
                t0 = e.get("turn_start")
                under = [] if t0 is None else [s for s in segs if at(s) <= t0 + 2 and (s.get("loop") or at(s) + s["duration_s"] / voice_turns.FRAME_S > t0)]
                rows.append({"run": name, "episode": rec["episode"], "expected": rec.get("expected_behavior"), "reply": u["id"], "reading_s": [round(a * 0.08, 2), round(b * 0.08, 2)],
                             **{k2: v for k2, v in e.items()}, "speakers": "+".join(s.get("speaker", "") for s in under), "roles": "+".join(str(s.get("role")) for s in under),
                             "gains": "+".join(str(s.get("gain", 1)) for s in under)})
        if (k + 1) % 50 == 0:
            print(f"{k + 1} runs, {len(rows)} rows", flush=True)
    fields = list(dict.fromkeys(f for r in rows for f in r))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"written {args.out}: {len(rows)} rows")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--asr-device", default="cpu")
    replay(p.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
