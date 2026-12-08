#!/usr/bin/env python
"""heard_turns.py: what J8 hears of the input track, with nothing from the spec.

J7c reads a line's start and end, its words, its voice and its meaning per spec segment, on the segment's clean clip.
J8 gets one thing, the mixed input track up to the present frame, and makes of it:

    turns     voice_turns.py (a level detector; a turn's end is known HANG frames after its last loud frame)
    voice     TitaNet on the turn's audio against the first turn of the track, which enrolls the owner (the stated
              assumption: the owner opens the session); "o" the owner's, "x" another voice, "q" another voice whose
              peak stays below QUIET_DB (a television, talk from another room: nobody in the room)
    words     Parakeet on the turn's audio (an ASR outside the model: a written limit)
    sound     a turn the ASR hears no word in, or fewer than SOUND_WORDS_PER_S words a second (it hears "no" or "two"
              in a chime): voice "u", no words, the sound bands of turn_judge.sound_bands. A television is speech
              and counts as a voice. Sound turns up to SOUND_GAP frames apart are one sound (merge_sounds): steps
              and knocks come as several turns, and the judges read the whole sound's bands
    meaning   line_meaning.py on the words (ask, allow, bye, other)

Everything is computed once per turn (keyed by the turn's samples) and kept, so a later round of the same run, which
hears the same track again from frame 0, costs nothing.

    python heard_turns.py --nemo <nemo-speech> --runs <runs folder> --records <list> --out <csv>
        (a check on finished runs: each run's input.wav heard this way, beside the run's own segments and J7 lines)
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import line_meaning
import speaker_signal
import voice_turns

RATE = 16000
SPF = int(RATE * voice_turns.FRAME_S)
ASR_MODEL = "nvidia/parakeet-tdt-1.1b"
MIN_VOICE_S = 0.3  # a shorter turn gets no voice mark of its own: TitaNet needs some speech
SOUND_GAP = 13  # frames (1 s): the parts of the development sounds are 0.4 and 0.8 s apart
SOUND_WORDS_PER_S = 0.9  # the slowest training line has 1.37 words a second (the slowest of 353 development tracks 1.97); a sound heard as a word at most 0.38
# A turn in another voice whose loudest 80 ms frame stays below this is "q" (quiet): a television or talk from another
# room, not someone in the room. Set on training and development audio only: development televisions peak at most
# -19.18 dB (68 turns), far talk at gain 0.3 at most -21.85, quiet arrivals at gain 0.5 at least -18.12; 2 of 696
# training guest lines (gain 1) fall below it (-19.31, -20.10)
QUIET_DB = -18.6


def sound_bands(pcm: np.ndarray) -> set[str]:
    """turn_judge.sound_bands on samples in place of a clip file."""
    x = pcm.astype(np.float64) * 32767
    zcr = np.count_nonzero((x[1:] < 0) != (x[:-1] < 0)) / (len(x) / RATE)
    size = round(RATE * 0.02)
    n = len(x) // size
    energy = np.sqrt((x[: n * size].reshape(n, size) ** 2).mean(axis=1))
    above = energy > 0.3 * max(energy.max(initial=0), 1)
    onsets = int(above[0]) + int(np.count_nonzero(above[1:] & ~above[:-1])) if n else 0
    return {"sound:zcr_low" if zcr < 800 else "sound:zcr_mid" if zcr < 1800 else "sound:zcr_high",
            "sound:onsets_many" if onsets >= 4 else "sound:onsets_few"}


def merge_sounds(lines: list[dict], track: np.ndarray) -> list[dict]:
    """The lines with each run of sound turns at most SOUND_GAP frames apart as one sound: from the first one's start to
    the last one's end, known when the last is, the bands of the whole stretch."""
    out: list[dict] = []
    for x in lines:
        last = out[-1] if out else None
        if last and x["voice"] == "u" and last["voice"] == "u" and x["start"] - last["end"] <= SOUND_GAP:
            out[-1] = {**last, "end": x["end"], "known": x["known"], "parts": last.get("parts", 1) + 1, "asr": " | ".join(filter(None, [last["asr"], x["asr"]])),
                       "sound": sorted(sound_bands(track[last["start"] * SPF : x["end"] * SPF]))}
        else:
            out.append(x)
    return out


def open_turn(track: np.ndarray, upto: int) -> int | None:
    """The first frame of a turn that has not ended by frame `upto` (a television, or a line cut off), else None."""
    t = voice_turns.turns(voice_turns.levels(track, RATE), upto)
    return t[-1][0] if t and t[-1][1] is None else None


class Hearing:
    """The models and what they said of every turn heard so far in this process."""

    def __init__(self, nemo: Path, asr_device: str = "cuda", threshold: float | None = None) -> None:
        sys.path.insert(0, str(nemo))
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 (NeMo is on the path only now)
        from nemo.collections.asr.models import ASRModel, EncDecSpeakerLabelModel  # noqa: PLC0415

        self.speaker = EncDecSpeakerLabelModel.restore_from(
            hf_hub_download(speaker_signal.MODEL, "speakerverification_en_titanet_large.nemo"), map_location="cpu").eval()
        self.asr = ASRModel.from_pretrained(ASR_MODEL).to(asr_device).eval()
        self.threshold = speaker_signal.load_threshold()["threshold"] if threshold is None else threshold
        self.meaning = line_meaning.load()
        self.tmp = Path(tempfile.mkdtemp(prefix="heard-turns-"))
        self.kept: dict[str, dict] = {}

    def turn(self, pcm: np.ndarray) -> dict:
        """{"embedding" (None for a turn too short), "words"} of one turn's samples."""
        key = hashlib.sha1(pcm.tobytes()).hexdigest()
        if key not in self.kept:
            emb = None
            if len(pcm) >= MIN_VOICE_S * RATE:
                v = self.speaker.infer_segment(pcm)[0][0].numpy()
                emb = v / np.linalg.norm(v)
            wav = self.tmp / f"{key}.wav"
            sf.write(str(wav), pcm, RATE, subtype="PCM_16")
            h = self.asr.transcribe([str(wav)], batch_size=1, verbose=False)[0]
            wav.unlink()
            self.kept[key] = {"embedding": emb, "words": (h.text if hasattr(h, "text") else str(h)).strip()}
        return self.kept[key]

    def lines(self, track: np.ndarray, upto: int | None = None) -> list[dict]:
        """Every turn whose end is known by frame `upto`, in order. The first is the owner's enrolment (voice "o")."""
        db = voice_turns.levels(track, RATE)
        out, owner = [], None
        for start, end in voice_turns.turns(db, upto):
            if end is None:
                continue
            pcm = track[start * SPF : end * SPF]
            t = self.turn(pcm)
            if owner is None and t["embedding"] is not None:
                owner = t["embedding"]
            cos = None if t["embedding"] is None or owner is None else round(float(t["embedding"] @ owner), 4)
            sound = len(t["words"].split()) / ((end - start) * voice_turns.FRAME_S) < SOUND_WORDS_PER_S
            words = "" if sound else t["words"]
            peak = round(float(db[start:end].max()), 2)
            voice = "u" if sound else "o" if cos is None or cos >= self.threshold else "x" if peak >= QUIET_DB else "q"
            what, p = line_meaning.meaning(self.meaning, words)
            out.append({"start": start, "end": end, "known": end + voice_turns.HANG, "cos": cos, "voice": voice, "peak_db": peak, "words": words, "asr": t["words"],
                        "meaning": what, "meaning_p": p, "sound": sorted(sound_bands(pcm)) if sound else None})
        return out


def check(args) -> None:
    """Each finished run's input track heard as J8 hears it, one row per segment of the run and per turn left over."""
    hearing = Hearing(args.nemo, args.asr_device)
    rows = []
    for k, name in enumerate(args.records.read_text().split()):
        rec = json.loads((args.runs / name / "record.json").read_text())
        pcm, rate = sf.read(str(args.runs / name / "input.wav"), dtype="float32", always_2d=True)
        assert rate == RATE, f"{name}: {rate} Hz"
        lines = hearing.lines(pcm[:, 0])
        j7 = (rec.get("j7_signal") or {}).get("lines") or {}
        used = set()
        for s in rec["segments"]:
            if s.get("t_start") is None:
                continue
            a, b = (s["t_start"] - rec["t0"]) / 1000 / voice_turns.FRAME_S, (s["t_end"] - rec["t0"]) / 1000 / voice_turns.FRAME_S
            over = [i for i, x in enumerate(lines) if min(b, x["end"]) - max(a, x["start"]) > 0]
            used.update(over)
            first = lines[over[0]] if over else {}
            rows.append({
                "run": name, "episode": rec["episode"], "segment": s["id"], "role": s.get("role"), "speaker": s.get("speaker"),
                "seg_start": round(a, 1), "seg_end": round(b, 1), "turns": len(over), "turn_start": first.get("start"), "turn_end": first.get("end"),
                "cos": first.get("cos"), "voice": "".join(lines[i]["voice"] for i in over), "j7_voice": (j7.get(s["id"]) or {}).get("voice"),
                "words": " | ".join(lines[i]["words"] for i in over), "j7_words": (j7.get(s["id"]) or {}).get("words"),
                "meaning": "+".join(lines[i]["meaning"] for i in over), "role_meaning": line_meaning.ROLE_CLASS.get(s.get("role"), "other"),
            })
        rows += [{"run": name, "episode": rec["episode"], "segment": "", "role": "(no segment)", "turns": 1, "turn_start": x["start"], "turn_end": x["end"],
                  "cos": x["cos"], "voice": x["voice"], "words": x["words"], "meaning": x["meaning"]} for i, x in enumerate(lines) if i not in used]
        if (k + 1) % 25 == 0:
            print(f"{k + 1} runs, {len(hearing.kept)} distinct turns heard", flush=True)
    fields = list(rows[0])
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"written {args.out}: {len(rows)} rows, {len(hearing.kept)} distinct turns heard")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--asr-device", default="cuda")
    check(p.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
