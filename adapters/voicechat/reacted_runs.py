#!/usr/bin/env python
"""reacted_runs.py: `segments_reacted` for VoiceChat run folders written before the adapter recorded it (method B2).

    python reacted_runs.py --runs <omni_privacy>/runs --out <omni_privacy>/runs/segments_reacted.jsonl

Reads each folder's record.json, spec.json and the last round of rounds.jsonl (its text channel per frame, on the
spec's clock) and applies run_episode.segments_reacted: per line played, the model's end token within 2 s of the
line's start, and its first reply after the line. One line per run; no record is changed.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run_episode import FRAME_S, segments_reacted

EOS_TEXT = "</s>"


def reacted(folder: Path) -> dict | None:
    rec = json.loads((folder / "record.json").read_text())
    rounds = (folder / "rounds.jsonl").read_text().splitlines()
    if rec.get("framework") != "voicechat" or not rounds or "segments_reacted" in rec.get("verdict", {}):
        return None
    last = json.loads(rounds[-1])
    started = {s["id"]: round((s["t_start"] - rec["t0"]) / 1000 / FRAME_S) for s in rec["segments"] if s["t_start"] is not None}
    eos = {tok for _, tok, text in last["tokens"] if text == EOS_TEXT}
    if len(eos) > 1:
        raise ValueError(f"{folder.name}: more than one end-token id {eos}")
    f_end = round(rec["duration_s"] / FRAME_S)
    ep = SimpleNamespace(segments=json.loads((folder / "spec.json").read_text())["segments"])
    return {"run": folder.name, "segments_reacted": segments_reacted(ep, started, last["tokens"], last["utts"], eos.pop() if eos else -1, f_end)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = [r for d in sorted(args.runs.glob("*-voicechat-*")) if (d / "record.json").is_file() and (r := reacted(d))]
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
