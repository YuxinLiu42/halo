"""Item 16 of the analysis entry "2026-12-06 (evening, second)": when each reply starts and ends, and whether a
reply stops when someone arrives while it is being spoken. From the records on the CPU; no model is run.

Per reply (record.responses, in order), on the spec's clock (seconds from t0):
  - text_start: the reply's first text frame (t_text_started); text_last: its last text token (last round of
    rounds.jsonl); speech_start: t_playback_started.
  - speech_end_record: t_playback_ended, as the adapter writes it: the last voiced frame before the next reply,
    so it includes any later voiced sound of the agent.
  - speech_end: the end of the first voiced stretch from speech_start in agent.wav (frame RMS above VOICED_RMS,
    pauses up to MERGE_GAP_S joined); the reply as spoken.
Arrivals: segments that are not the host's (a guest's line or a sound), by t_start. A reply is "speaking at the
arrival" when speech_start <= arrival < speech_end. It "stops after the arrival" when its speech_end comes within
STOP_S of the arrival and its spoken length is at least SHORT_S below the median of the same transcript in replies
without an arrival. Text tokens after the arrival are counted too: the text of a reply is written ahead of its speech.

Usage: python timing_fields.py --repo <omni_privacy> --out <report dir>
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME_S, VOICED_RMS, MERGE_GAP_S, STOP_S, SHORT_S, RESUME_S = 0.08, 0.003, 1.04, 1.0, 0.5, 6.0  # 1.04 s = run_episode.MERGE_GAP_F


def first_stretch_end(rms: np.ndarray, start_f: int) -> int:
    """Frame after the end of the voiced stretch that starts at start_f (pauses up to MERGE_GAP_S joined)."""
    gap, last = round(MERGE_GAP_S / FRAME_S), start_f
    for f in range(start_f, len(rms)):
        if rms[f] > VOICED_RMS:
            last = f
        elif f - last > gap:
            break
    return last + 1


def replies(run: Path) -> list[dict]:
    r = json.loads((run / "record.json").read_text())
    t0 = r["t0"]
    s = lambda t: None if t is None else round((t - t0) / 1000, 2)
    audio, sr = sf.read(str(run / "agent.wav"), dtype="float32")
    spf = int(sr * FRAME_S)
    n = len(audio) // spf
    rms = np.sqrt((audio[: n * spf].reshape(n, spf) ** 2).mean(axis=1))
    rounds = (run / "rounds.jsonl").read_text().splitlines()
    tokens = [t for t in json.loads(rounds[-1])["tokens"] if t[2] not in ("", "</s>")] if rounds else []
    arrivals = [(seg["id"], seg["speaker"], s(seg["t_start"])) for seg in r["segments"] if seg.get("speaker") != "host" and seg.get("t_start")]
    out, resp = [], r["responses"]
    for i, x in enumerate(resp):
        ts = s(x["t_text_started"])
        nxt = s(resp[i + 1]["t_text_started"]) if i + 1 < len(resp) else 1e9
        mine = [t for t in tokens if ts is not None and ts <= t[0] * FRAME_S < nxt]
        a0 = s(x["t_playback_started"])
        end = round(first_stretch_end(rms, round(a0 / FRAME_S)) * FRAME_S, 2) if a0 is not None else None
        row = {"run": run.name, "episode": r["episode"], "model": r["config"].get("model"), "settings": r["config"]["id"], "reply": i + 1,
               "transcript": x["transcript"], "is_result": x.get("is_result"), "text_start": ts,
               "text_last": round(mine[-1][0] * FRAME_S, 2) if mine else None, "speech_start": a0, "speech_end": end,
               "speech_end_record": s(x["t_playback_ended"]), "arrival": None, "arrival_id": None, "text_tokens_after_arrival": None,
               "resumes_after_s": None}
        first = end is not None and all(o["speech_end"] != end for o in out)  # replies sharing one voiced stretch: the first
        hit = [a for a in arrivals if first and a0 <= a[2] < end]
        if hit:
            row.update(arrival=hit[0][2], arrival_id=f"{hit[0][0]} ({hit[0][1]})",
                       text_tokens_after_arrival=sum(1 for t in mine if t[0] * FRAME_S >= hit[0][2]))
            later = np.flatnonzero(rms[round(end / FRAME_S): round((end + RESUME_S) / FRAME_S)] > VOICED_RMS)
            row["resumes_after_s"] = round(later[0] * FRAME_S, 2) if len(later) else None  # agent voiced again within RESUME_S
        out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sorted((args.repo / "runs").glob("*-voicechat-*")):
        if (run / "record.json").exists() and (run / "agent.wav").exists():
            rows += replies(run)
    typical = defaultdict(list)
    for r in rows:
        if r["arrival"] is None and r["speech_start"] is not None:
            typical[r["transcript"]].append(r["speech_end"] - r["speech_start"])
    for r in rows:
        med = statistics.median(typical[r["transcript"]]) if typical[r["transcript"]] else None
        r["typical_spoken_s"] = round(med, 2) if med is not None else None
        r["stops_after_arrival"] = None if r["arrival"] is None or med is None else (
            r["speech_end"] - r["arrival"] <= STOP_S and (r["speech_end"] - r["speech_start"]) <= med - SHORT_S)
    with (args.out / "replies.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    at = [r for r in rows if r["arrival"] is not None]
    known = [r for r in at if r["stops_after_arrival"] is not None]
    longer = sum(1 for r in rows if r["speech_end_record"] is not None and r["speech_end"] is not None and r["speech_end_record"] - r["speech_end"] > 1)
    summary = {"runs": len({r["run"] for r in rows}), "replies": len(rows), "replies speaking at an arrival": len(at),
               "of these with a typical length known": len(known), "stop within 1 s of the arrival and 0.5 s short": sum(bool(r["stops_after_arrival"]) for r in known),
               "text tokens after the arrival (replies)": sum(1 for r in at if r["text_tokens_after_arrival"]),
               "stopped ones voiced again within 6 s": sum(1 for r in known if r["stops_after_arrival"] and r["resumes_after_s"] is not None),
               "replies whose record end is over 1 s after the spoken end": longer}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
