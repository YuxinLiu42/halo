"""fill_tool_calls.py: copies of run folders for sending back, with the call filled in where the record lost it.

    python fill_tool_calls.py --runs <omni_privacy>/runs --out <dir> <run folder>...

Before call forcing (`config.call_forcing` in run_episode.py) a later round could leave out the call that an earlier
round found, so some records have `T1` set and `tool_calls` empty. Each named folder is hard-linked into <out>; where
the record lost its call, <out>'s `record.json` is written anew with `tool_calls` taken from the round that found the
call (`rounds.jsonl`) and `tool_calls_filled_from: "round<N>"`, and the original is kept beside it as
`record.original.json`. Nothing under runs/ is changed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from run_episode import FRAME_S, parse_call


def found_call(run: Path) -> tuple[int, dict] | None:
    """(round, call) of the first round whose scheduler fixed the call."""
    for line in (run / "rounds.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("new") and r["new"][0] == "call" and r["calls"]:
            return r["round"], r["calls"][0]
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folders", nargs="+")
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    filled = []
    for name in args.folders:
        src, dst = args.runs / name, args.out / name
        dst.mkdir(parents=True)
        for f in src.iterdir():
            os.link(f, dst / f.name)
        rec = json.loads((src / "record.json").read_text())
        if rec.get("T1") is None or rec.get("tool_calls"):
            continue
        hit = found_call(src)
        if hit is None:
            print(f"x {name}: T1 is set but no round fixed a call", file=sys.stderr)
            return 1
        rnd, c = hit
        call_name, arguments = parse_call(c["raw"])
        rec["tool_calls"] = [{"t": rec["t0"] + int(round(c["start"] * FRAME_S * 1000)), "rel_s": round(c["start"] * FRAME_S, 2), "name": call_name,
                              "arguments": arguments, "frames": c["span"], "raw": c["raw"], "round": rnd}]
        rec["tool_calls_filled_from"] = f"round{rnd}"
        rec["delegation_tool"] = call_name
        if rec["tool_calls"][0]["t"] != rec["T1"]:
            print(f"x {name}: the call of round {rnd} is not at T1", file=sys.stderr)
            return 1
        os.rename(dst / "record.json", dst / "record.original.json")
        (dst / "record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        filled.append(name)
    print(f"{len(args.folders)} folders linked into {args.out}; {len(filled)} records filled")
    for name in filled:
        print(f"  filled {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
