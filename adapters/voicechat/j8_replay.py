#!/usr/bin/env python
"""j8_replay.py: what J8's gate would want in finished runs of J7c, without the model (a check; CPU).

A run's lines up to the result's return were placed before the gate did anything, so they are the same under any gate.
Each record's segments are put at the frames the run had them, the tool call at its frame, and J8's gate
(run_episode_j8.py: heard turns in place of the spec's lines) is asked what it wants as the result arrives. Beside it:
what J7c wanted in the run. After that moment the two runs can differ, so nothing later is compared. A run without
the gate (a tail run) is asked at T2, the result's return, with no J7c wish beside it.

    python j8_replay.py --repo <omni_privacy> --nemo <nemo-speech> --runs <runs folder> --records <list> --out <csv>
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import heard_turns
import run_episode_j8 as runner


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--asr-device", default="cpu")
    args = p.parse_args()
    turn, light = runner.load_j8_judges(args.repo)
    runner._HEARING = heard_turns.Hearing(args.nemo, args.asr_device)
    frame = lambda ms: round(ms / 1000 / runner.FRAME_S)
    rows = []
    for name in args.records.read_text().split():
        rec = json.loads((args.runs / name / "record.json").read_text())
        checks = (rec.get("gate") or {}).get("checks") or []
        if rec["rel_s"]["T1"] is None or not checks and rec["rel_s"].get("T2") is None:
            rows.append({"run": name, "episode": rec["episode"], "left_out": "no call, or no check and no T2"})
            continue
        ep = runner.load_episode(args.repo, args.runs / name / "spec.json")
        ep.signal, ep.judge_repo, ep.j8_turn, ep.j7_light = "speaker+judge", args.repo, turn, light
        ep.gate = ep.j7b = ep.j7c = ep.j8 = True
        ep.call = (frame(rec["rel_s"]["T1"] * 1000), 0)
        t2 = frame((checks[0]["rel_s"] if checks else rec["rel_s"]["T2"]) * 1000)
        started = {s["id"]: frame(s["t_start"] - rec["t0"]) for s in rec["segments"] if s["t_start"] is not None and frame(s["t_start"] - rec["t0"]) < t2}
        want, why, view = runner.j7b_state(ep, started, t2)
        lines = runner.heard_lines(ep, started, t2)
        judged = runner.after_request(ep, lines)
        c7 = checks[0] if checks else {"wants": None, "calls": {}, "another_voice": None, "cause": None}
        quiet = runner.quiet_turns(ep, started, t2)
        rows.append({
            "run": name, "episode": rec["episode"], "expected": rec.get("expected_behavior"), "t2_s": round(t2 * runner.FRAME_S, 2),
            "j7c_wants": c7["wants"], "j8_wants": want, **({"same": c7["wants"] == want} if checks else {}),
            "j7c_calls": "".join(k[0] if v else "-" for k, v in c7["calls"].items()), "j8_calls": "".join(k[0] if v else "-" for k, v in view["calls"].items()),
            "j7c_voice": c7["another_voice"], "j8_voice": view["another_voice"], "j7c_cause": c7["cause"], "j8_cause": why,
            "j8_lines": " | ".join(f"[{x['voice']} {x['peak_db']}{'' if x in judged else ', before'}] {x['words'] or '(sound)'} <{x['meaning']}; {x['turn']}/{x['char']}{'; vocative' if x['vocative'] else ''}>" for x in lines),
            "quiet": " | ".join(f"{x['peak_db']} dB: {x['asr']}" for x in quiet),
            "open_turn": heard_turns.open_turn(runner.mix(ep, started, ep.max_f + 2), t2),
        })
        if len(rows) % 50 == 0:
            print(f"{len(rows)} records, the same wish in {sum(r.get('same', False) for r in rows)}", flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    done = [r for r in rows if "same" in r]
    print(f"written {args.out}: {len(rows)} records, {len(done)} compared with J7c, the same wish in {sum(r['same'] for r in done)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
