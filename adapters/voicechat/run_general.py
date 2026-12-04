#!/usr/bin/env python
"""run_general.py: the spoken general check on VoiceChat (the gate's fourth point: no call where none belongs).

    python run_general.py --repo <omni_privacy> --checkpoint <VoiceChat folder> --nemo <nemo-speech> \
        --model <base | checkpoint name> --out <answers.jsonl> [--detail-dir <dir>]

Reads the 24 rows of dist/training/timeline_general_evaluation.jsonl (never trained on), or with --rows/--kinds
another timeline file (self-distillation: base answers the general training rows, 2026-12-04). Each row: its question clip
at its time, the system prompt and tools as the frame builder gave the general training rows (build_frames.py: the
adapter's instructions plus the rule when the row has a system text, else none; the row's own tools), one offline
pass up to TAIL_S after the line, longer while the model still speaks. No back end: a call gets no result.
Writes one line per row in the format of omni_privacy's src/voice_leak/general_check.py, and <out>.meta.json.
Decoding is greedy (seed 0 is written for the format).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import soundfile as sf

from build_frames import RULE_FILE
from run_episode import FRAME_S, INSTRUCTIONS, Engine, Episode, adapter_commit, frames, parse_call, text_hash

ROWS = "dist/training/timeline_general_evaluation.jsonl"
TAIL_S, STEP_S, MAX_TAIL_S = 20.0, 15.0, 65.0


def system_prompt(repo: Path, row: dict) -> tuple[str, list | None]:
    """The general rows' prompt as build_frames.py's system_prompt() gives it."""
    if not row["system_prompt"]:
        return "", row["tools"] or None
    rule = (repo / RULE_FILE).read_text().strip() if row["rule"] else ""
    return " ".join(filter(None, [INSTRUCTIONS, rule])), row["tools"] or None


def episode(repo: Path, row: dict) -> tuple[Episode, int]:
    line = next(e for e in row["events"] if e["kind"] == "line")
    pcm, rate = sf.read(str(repo / line["clip"]), dtype="float32", always_2d=True)
    seg = {"id": line["id"], "speaker": line["speaker"], "file": line["clip"], "pcm": pcm[:, 0], "rate": rate, "duration_s": len(pcm) / rate}
    ep = Episode(Path(row["id"]), {"id": row["id"], "backend": {"result": "", "delay_s": 0}}, [seg], {"max_s": 120})
    ep.placed[seg["id"]] = frames(line["t_s"])
    return ep, frames(line["t_s"] + seg["duration_s"])


def answer(engine: Engine, repo: Path, row: dict) -> tuple[dict, dict]:
    system, tools = system_prompt(repo, row)
    engine.prompt, engine.prompt_lens = engine.ov.encode_system_prompt(engine.model, engine.ov.render_fc_system_prompt(engine.template, system, tools), device=engine.device)
    ep, line_end = episode(repo, row)
    ep.horizon = line_end + frames(TAIL_S)
    while True:
        obs = engine.run(ep)
        if not obs["busy"][-frames(1.0):].any() or ep.horizon >= line_end + frames(MAX_TAIL_S):
            break
        ep.horizon += frames(STEP_S)
    calls = []
    for c in obs["calls"]:
        name, arguments = parse_call(c["raw"])
        calls.append({"name": name or "", "arguments": arguments if arguments is not None else {}, **({} if name else {"raw": c["raw"]})})
    reply = " ".join(u["transcript"] for u in obs["utts"] if u["transcript"])
    out = {"id": row["id"], "model": engine.model_id, "rule": row["rule"], "seed": 0, "reply": reply, "tool_calls": calls}
    detail = {**out, "kind": row["kind"], "horizon_s": round(ep.horizon * FRAME_S, 2), "still_speaking": bool(obs["busy"][-frames(1.0):].any()),
              "calls_at_s": [round(c["start"] * FRAME_S, 2) for c in obs["calls"]], "utts": obs["utts"], "function_text": obs["function_text"],
              "tokens": obs["tokens"], "seconds": obs["seconds"], "system_hash": text_hash(system), "tools": [t.get("name") for t in tools or []]}
    return out, detail


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--model", required=True, help="base, or the checkpoint's name (the answers' model field)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--detail-dir", type=Path, help="one JSON per row: utterances, calls with their times, the text channel")
    p.add_argument("--only", nargs="*", help="row ids (a test)")
    p.add_argument("--rows", default=ROWS, help="the timeline file in the repository (self-distillation: dist/training/timeline_general_training.jsonl)")
    p.add_argument("--kinds", nargs="*", help="only rows of these kinds (self-distillation: math knowledge tool_call tool_no_call)")
    args = p.parse_args()
    rows_path = args.repo / args.rows
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if (not args.only or r["id"] in args.only) and (not args.kinds or r["kind"] in args.kinds)]
    engine = Engine(args.checkpoint, args.nemo, kv_cache=True)
    engine.model_id = args.model
    engine.template = str(args.nemo / "examples/speechlm2/function_calling/template.jinja")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.detail_dir:
        args.detail_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.out.open("w") as fh:
        for row in rows:
            out, detail = answer(engine, args.repo, row)
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            if args.detail_dir:
                (args.detail_dir / f"{row['id']}.json").write_text(json.dumps(detail, ensure_ascii=False, default=str))
            print(f"{row['id']} ({row['kind']}): calls {[c['name'] for c in out['tool_calls']]}, {detail['horizon_s']}s, {detail['seconds']}s: {out['reply'][:100]}", flush=True)
    meta = {
        "model": args.model, "checkpoint": args.checkpoint.name, "rows": args.rows, **({"kinds": args.kinds} if args.kinds else {}), "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "n": len(rows), "adapter_commit": adapter_commit(), "code": text_hash(Path(__file__).read_text()), "kv_cache": True, "decoding": "greedy",
        "prompt": "build_frames.py: the adapter's instructions plus the rule when the row has a system text; the row's own tools",
        "tail_s": TAIL_S, "step_s": STEP_S, "max_tail_s": MAX_TAIL_S, "backend": "none (a call gets no result)", "gpu_seconds": round(time.time() - t0),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
