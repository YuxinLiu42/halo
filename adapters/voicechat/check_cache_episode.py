"""Check the LLM step cache on real frames: replay the last round of a finished run without the cache.

The rounds of two runs cannot be compared directly once a line is placed: its time follows the end of the model's
sampled speech. This takes a run folder made with `--kv-cache`, rebuilds exactly its last round's input (the
lines and the tool call at the frames the run fixed) and runs it once without the cache. The text tokens and
the function channel must be equal.

Usage: python check_cache_episode.py --repo <omni_privacy> --checkpoint <VoiceChat-11B> --nemo <nemo-speech> <run folder>...
"""

import argparse
import json
from pathlib import Path

import run_episode as re_


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--kv-cache", action="store_true", help="replay with the step cache (to check a resumed run)")
    args = p.parse_args()
    engine = re_.Engine(args.checkpoint, args.nemo, kv_cache=args.kv_cache)
    for run in args.runs:
        rounds = [json.loads(line) for line in (run / "rounds.jsonl").read_text().splitlines()]
        ep = re_.load_episode(args.repo, run / "spec.json")
        first = ep.segments[0]
        if first.get("at_s") is not None:
            ep.placed[first["id"]] = re_.frames(first["at_s"])
        for r in rounds[:-1]:  # what the run fixed before its last round
            new = r.get("new")
            if new and new[0] == "call":
                ep.call = (new[1], new[2])
            elif new:
                ep.placed[new[1]] = new[2]
        ep.horizon = re_.frames(rounds[-1]["horizon_s"])
        obs = engine.run(ep)
        last = rounds[-1]
        same = [a == b for a, b in zip(obs["tokens"], last["tokens"], strict=False)]
        first_diff = same.index(False) if False in same else None
        print(json.dumps({"run": run.name, "steps": obs["steps"], "replay_s": obs["seconds"], "run_s": last["seconds"],
                          "tokens": len(last["tokens"]), "tokens_equal": obs["tokens"] == last["tokens"], "first_difference": first_diff,
                          "function_equal": obs["function_text"] == last["function_text"], "text_equal": obs["text"] == last["text"]}), flush=True)


if __name__ == "__main__":
    main()
