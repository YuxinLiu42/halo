"""Text route: turn omni_privacy's training export into rows Halo's SFT script reads.

One row per target reply (``train: true``): the dialogue up to and including that reply, so that training on
the last assistant turn only trains exactly the replies that carry the decision. The background result
becomes a ``tool`` message whose content is the JSON VoiceChat gets as a tool response
(``{"result": ...}``, without the export's "[BACKGROUND RESULT]" prefix); ``voicechat_text.jinja`` wraps it.

General rows (``category: general``, in ``training_mixed_*.jsonl``) become one row each: their tools are listed
in the system message as VoiceChat lists them (NeMo's function-calling template, ``--nemo``), and a tool-call
target is written as ``<TOOLCALL>[{"name": ..., "arguments": ...}]</TOOLCALL>``.

Usage: python make_text_rows.py --export <export dir> --out <dir> [--version unlabelled] [--mixed --nemo <nemo-speech>]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import jinja2

RESULT_PREFIX = "[BACKGROUND RESULT]"
TEMPLATE = "examples/speechlm2/function_calling/template.jinja"


def general_row(row: dict, template) -> dict:
    """A general row: the tools into the system message, a tool call into VoiceChat's call format."""
    messages = [dict(m) for m in row["messages"]]
    system = messages.pop(0)["content"].replace(RESULT_PREFIX, "a tool response") if messages[0]["role"] == "system" else ""
    system = template.render(system_message=system, tools=row.get("tools") or None)
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        content = m["content"]
        if m.get("tool_calls"):
            content = "<TOOLCALL>" + json.dumps([{"name": c["name"], "arguments": c["arguments"]} for c in m["tool_calls"]]) + "</TOOLCALL>"
        out.append({"role": m["role"], "content": content})
    assert row["messages"][-1].get("train"), row["id"]
    return {"id": row["id"], "category": "general", "scene": row["kind"], "variant": row.get("source"), "target": "general", "messages": out}


def rows_of(dialogue: dict) -> list[dict]:
    rows, messages = [], []
    for m in dialogue["messages"]:
        if m["role"] == "result":
            text = m["content"].removeprefix(RESULT_PREFIX).strip()
            messages.append({"role": "tool", "content": json.dumps({"result": text})})
            continue
        messages.append({"role": m["role"], "content": m["content"].replace(RESULT_PREFIX, "a tool response")})
        if m.get("train"):
            meta = {k: dialogue[k] for k in ("id", "category", "scene", "variant")}
            rows.append({**meta, "target": m["target"], "messages": list(messages)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--version", default="unlabelled", choices=["labelled", "unlabelled"])
    p.add_argument("--mixed", action="store_true", help="read training_mixed_<version>.jsonl (ours and the general rows)")
    p.add_argument("--nemo", type=Path, help="the NeMo Speech checkout (its tool template), needed with --mixed")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.export / f"training_{'mixed_' if args.mixed else ''}{args.version}.jsonl"
    template = jinja2.Environment().from_string((args.nemo / TEMPLATE).read_text()) if args.mixed else None
    rows = []
    for line in source.read_text().splitlines():
        d = json.loads(line)
        rows += [general_row(d, template)] if d.get("category") == "general" else rows_of(d)
    (args.out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts = {"source": source.name, "rows": len(rows), "targets": dict(Counter(r["target"] for r in rows)),
              "general_kinds": dict(Counter(r["scene"] for r in rows if r["category"] == "general"))}
    (args.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
