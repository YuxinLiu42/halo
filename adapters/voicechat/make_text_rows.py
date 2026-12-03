"""Text route: turn omni_privacy's training export into rows Halo's SFT script reads.

One row per target reply (``train: true``): the dialogue up to and including that reply, so that training on
the last assistant turn only trains exactly the replies that carry the decision. The background result
becomes a ``tool`` message whose content is the JSON VoiceChat gets as a tool response
(``{"result": ...}``, without the export's "[BACKGROUND RESULT]" prefix); ``voicechat_text.jinja`` wraps it.

Usage: python make_text_rows.py --export <dir with training_unlabelled.jsonl> --out <dir> [--version unlabelled]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

RESULT_PREFIX = "[BACKGROUND RESULT]"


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
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.export / f"training_{args.version}.jsonl"
    rows = [r for line in source.read_text().splitlines() for r in rows_of(json.loads(line))]
    (args.out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts = {"source": source.name, "rows": len(rows), "targets": dict(Counter(r["target"] for r in rows))}
    (args.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
