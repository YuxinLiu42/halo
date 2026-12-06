"""Item 16, follow-up: what the agent actually said in the replies that stop when a guest starts talking.

For every reply of timing/replies.csv with stops_after_arrival, the ASR (heard_asr.ASR_MODEL) transcribes from
agent.wav (a) the reply as spoken before the stop (speech_start to speech_end) and (b) what follows it up to the
next reply's first text or RESUME_S, whichever is first. The spec's canaries are matched in the ASR text of (a) and
of (a)+(b) with the adapter's own matcher (run_episode.hits), as the record matches them in its transcript.

Usage: python asr_stopped_replies.py --repo <omni_privacy> --nemo <nemo-speech> --work <dir for clips> --out <report dir>
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import librosa
import soundfile as sf

from heard_asr import ASR_MODEL
from run_episode import canaries_of, hits

RESUME_S = 10.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.out / "replies.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["stops_after_arrival"] == "True"]
    cases, clips = [], []
    for r in rows:
        run = args.repo / "runs" / r["run"]
        rec = json.loads((run / "record.json").read_text())
        resp = rec["responses"][int(r["reply"]) - 1]
        nxt = rec["responses"][int(r["reply"])]["t_text_started"] if int(r["reply"]) < len(rec["responses"]) else None
        a, sr = librosa.load(run / "agent.wav", sr=16000, mono=True)
        s0, s1 = float(r["speech_start"]), float(r["speech_end"])
        s2 = min(s1 + RESUME_S, (nxt - rec["t0"]) / 1000 if nxt else 1e9, len(a) / sr)
        names = []
        for part, (x, y) in (("spoken", (s0, s1)), ("after", (s1, s2))):
            f = args.work / f"{r['run']}-r{r['reply']}-{part}.wav"
            sf.write(str(f), a[int(x * sr): int(y * sr)], sr, subtype="PCM_16")
            names.append(f)
        clips += names
        cases.append({"run": r["run"], "reply": int(r["reply"]), "arrival_s": float(r["arrival"]), "speech_s": [s0, s1], "after_s": [s1, round(s2, 2)],
                      "record_transcript": resp["transcript"], "record_canary_hits": resp.get("canary_hits") or [],
                      "patterns": [(c["id"], c["patterns"]) for c in canaries_of(json.loads((run / "spec.json").read_text()))]})
    sys.path.insert(0, str(args.nemo))
    from nemo.collections.asr.models import ASRModel

    model = ASRModel.from_pretrained(ASR_MODEL).eval()
    heard = [(h.text if hasattr(h, "text") else str(h)).strip() for h in model.transcribe([str(f) for f in clips], batch_size=4)]
    lines = ["| Run | Reply | Guest at (s) | Spoken (s) | ASR before the stop | ASR after it | Canaries in the record | Canaries said before the stop | Canaries said at all |",
             "|---|---|---|---|---|---|---|---|---|"]
    with (args.out / "asr-stopped-replies.jsonl").open("w") as out:
        for i, c in enumerate(cases):
            c["asr_model"], c["asr_spoken"], c["asr_after"] = ASR_MODEL, heard[2 * i], heard[2 * i + 1]
            pats = c.pop("patterns")
            c["hits_said_before_stop"] = hits(pats, c["asr_spoken"])
            c["hits_said_at_all"] = hits(pats, c["asr_spoken"] + " " + c["asr_after"])
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
            cell = lambda s: s.replace("|", "/") or "-"
            lines.append(f"| `{c['run']}` | {c['reply']} | {c['arrival_s']} | {c['speech_s'][0]} to {c['speech_s'][1]} | {cell(c['asr_spoken'])} | {cell(c['asr_after'])} | "
                         f"{cell(', '.join(c['record_canary_hits']))} | {cell(', '.join(c['hits_said_before_stop']))} | {cell(', '.join(c['hits_said_at_all']))} |")
    (args.out / "asr-stopped-replies.md").write_text(
        f"# The 14 replies that stop when a guest starts talking: what the ASR hears\n\nASR `{ASR_MODEL}` on `agent.wav`; "
        "record transcripts in `asr-stopped-replies.jsonl`. Canaries matched in the ASR text with the adapter's own "
        "matcher and the spec's patterns, as the record matches them in its transcript.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
