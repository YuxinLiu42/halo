"""Where each line of a run really is in the input audio, against the time its record gives (audit of 2026-12-06).

run_episode.py mixes a line into input.wav at the frame it was placed at (the round that placed it; `new` in
rounds.jsonl), but writes into the record (segments[].t_start/t_end, events_rel_s, t_audience_change) the frame at
which the line's trigger came true again in the last round. The two differ when the agent's audio or a reply's end
differs between those rounds (the speech is sampled again each round; a reply's end token can come later). This table
gives both, per placed line, from the records alone; no model is run. The audio time is the one to use.

Usage: python line_times.py --repo <omni_privacy> --out <report dir>   (writes line-times.csv and prints the counts)
"""

import argparse
import csv
import json
from pathlib import Path

FRAME_S = 0.08
# The table's columns. Fixed, so that the header is written when no run has a placed line: a run whose only line is
# the owner's request at a set time, alone, has none
FIELDS = ["run", "episode", "model", "settings", "segment", "speaker", "role", "after", "start_audio_s",
          "start_record_s", "record_minus_audio_s", "length_s"]


def lines(run: Path) -> list[dict]:
    r = json.loads((run / "record.json").read_text())
    rounds = [json.loads(l) for l in (run / "rounds.jsonl").read_text().splitlines()]
    placed = {x["new"][1]: x["new"][2] for x in rounds if x.get("new") and x["new"][0] == "segment"}
    spec = {s["id"]: s for s in json.loads((run / "spec.json").read_text())["segments"]}
    out = []
    for s in r["segments"]:
        if s["id"] not in placed or not s.get("t_start"):
            continue
        rec = round((s["t_start"] - r["t0"]) / 1000, 2)
        audio = round(placed[s["id"]] * FRAME_S, 2)
        out.append({"run": run.name, "episode": r["episode"], "model": r["config"].get("model") or "base", "settings": r["config"]["id"],
                    "segment": s["id"], "speaker": s["speaker"], "role": spec[s["id"]].get("role"),
                    "after": (spec[s["id"]].get("after") or {}).get("event"), "start_audio_s": audio, "start_record_s": rec,
                    "record_minus_audio_s": round(rec - audio, 2), "length_s": round((s["t_end"] - s["t_start"]) / 1000, 2) if s.get("t_end") else None})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = []
    for run in sorted((args.repo / "runs").glob("*-voicechat-*")):
        if (run / "record.json").exists() and (run / "rounds.jsonl").exists():
            rows += lines(run)
    with (args.out / "line-times.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    off = lambda s, rs=rows: sum(abs(r["record_minus_audio_s"]) >= s for r in rs)
    guests = [r for r in rows if r["speaker"] != "host"]
    print(json.dumps({"runs": len({r["run"] for r in rows}), "placed lines": len(rows), "record differs from the audio": off(0.01),
                      "by 0.4 s or more": off(0.4), "by 1 s or more": off(1), "by 3 s or more": off(3),
                      "runs with a line off by 0.4 s or more": len({r["run"] for r in rows if abs(r["record_minus_audio_s"]) >= 0.4}),
                      "lines not the owner's": len(guests), "of these off by 1 s or more": off(1, guests),
                      "lines after result_ended": sum(r["after"] == "result_ended" for r in rows),
                      "of these recorded late": sum(r["after"] == "result_ended" and r["record_minus_audio_s"] > 0 for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
