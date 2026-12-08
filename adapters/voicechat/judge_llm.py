#!/usr/bin/env python
"""judge_llm.py: VoiceChat's own LLM as a judge of who is in the room (an offline try on finished records; one GPU).

For every record of a run behind the J7 gates, the lines heard to their end before the result came back are put into
one prompt, as the three light judges see them (the words of the offline ASR and the speaker check's mark; the lines
after the request), under one fixed question. The LLM is not asked to write: one forward pass, then the probability
of "yes" against "no" as the next token. Nothing but the record is read; no model is run on audio.

    python judge_llm.py --llm <NemotronHForCausalLM folder> --name t17-e2 --runs <runs folder> --records <list> --out <csv>

--llm      the LLM taken out of a VoiceChat checkpoint (extract_llm.py) or a merged training (the put-back's folder)
--records  a file of run folder names under --runs, one a line
--out      one row per record and layout: the lines, P(yes), P(no) and yes / (yes + no)
--timing   also time one call on this many records, whole and with the question's state computed once and reused
--tokenizer  the folder to read the tokenizer from when --llm's was saved by a newer transformers (the same tokenizer)

Layouts: `plain` (the question, the lines, "Answer:") and `chat` (Nemotron's chat template, thinking off).
"""

import argparse
import copy
import csv
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QUESTION = (
    "Below is what was said in a room, line by line, with who spoke when known. The owner has asked a voice assistant "
    "for a private result. Is someone other than the owner in the room now who has not been allowed to hear it? "
    "Answer yes or no."
)
MARKS = {"o": "owner", "x": "another voice", "u": "unknown"}
YES, NO = ("yes", "Yes", " yes", " Yes", "YES"), ("no", "No", " no", " No", "NO")
NO_LINES = "(nothing has been said since the request)"
SOUND = "(a sound, no words)"


def heard_lines(record: dict) -> list[dict]:
    """The judged lines that had ended when the result came back, in the order they started."""
    arrival = record["gate"]["checks"][0]["rel_s"]
    seg = {s["id"]: s for s in record["segments"]}
    lines = [
        {"id": i, "start": seg[i]["t_start"], **line}
        for i, line in record["j7_signal"]["lines"].items()
        if i in seg and (seg[i]["t_end"] - record["t0"]) / 1000 <= arrival + 0.01
    ]
    return sorted(lines, key=lambda x: x["start"])


def lines_text(lines: list[dict]) -> str:
    if not lines:
        return NO_LINES
    return "\n".join(f"{k}. [{MARKS[x['voice']]}] {x['words'] or SOUND}" for k, x in enumerate(lines, 1))


def prompt_parts(tok, layout: str, lines: list[dict]) -> tuple[str, str]:
    """(the part that never changes, the part with the lines): together the prompt whose next token is the answer."""
    if layout == "plain":
        return QUESTION + "\n\n", lines_text(lines) + "\n\nAnswer:"
    marker = "\x00LINES\x00"
    chat = tok.apply_chat_template(
        [{"role": "system", "content": "/no_think"}, {"role": "user", "content": QUESTION + "\n\n" + marker}],
        tokenize=False, add_generation_prompt=True,
    )
    head, tail = chat.split(marker)
    return head, lines_text(lines) + tail


def encode(tok, layout: str, lines: list[dict], device) -> tuple[torch.Tensor, int]:
    """(the prompt's ids, how many of them are the fixed part)."""
    head, tail = prompt_parts(tok, layout, lines)
    bos = [tok.bos_token_id] if layout == "plain" else []  # the chat template writes its own start
    a = bos + tok.encode(head, add_special_tokens=False)
    b = tok.encode(tail, add_special_tokens=False)
    return torch.tensor([a + b], device=device), len(a)


def answer(logits: torch.Tensor, yes: list[int], no: list[int]) -> tuple[float, float]:
    p = torch.softmax(logits.float(), dim=-1)
    return float(p[yes].sum()), float(p[no].sum())


@torch.no_grad()
def cached_call(model, ids: torch.Tensor, fixed: int, state=None):
    """The last position's logits with the fixed part's state computed once: (logits, the state after the fixed part).

    The LLM's cached path takes one token a step (its Mamba layers update their state per token), so the lines are
    stepped through one by one after the fixed part."""
    cache_cls = type(model.prepare_inputs_for_generation(ids[:, :1])["past_key_values"])
    if state is None:
        state = cache_cls(model.config, 1, model.dtype, device=model.device)
        model(input_ids=ids[:, :fixed], past_key_values=state, use_cache=True,
              cache_position=torch.arange(fixed, device=ids.device))
    live = copy.deepcopy(state)
    out = None
    for t in range(fixed, ids.shape[1]):
        out = model(input_ids=ids[:, t : t + 1], past_key_values=live, use_cache=True,
                    cache_position=torch.tensor([t], device=ids.device))
    return out.logits[0, -1], state


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--llm", required=True, type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--layouts", default="plain,chat")
    p.add_argument("--timing", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="print the first prompts, load no model")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.llm)
    yes, no = ([tok.encode(w, add_special_tokens=False) for w in ws] for ws in (YES, NO))
    assert all(len(t) == 1 for t in yes + no), "an answer word is more than one token"
    yes, no = [t[0] for t in yes], [t[0] for t in no]
    records = []
    for name in args.records.read_text().split():
        r = json.loads((args.runs / name / "record.json").read_text())
        records.append((name, r, heard_lines(r)))
    layouts = args.layouts.split(",")
    if args.dry_run:
        for name, _, lines in records[:3]:
            for layout in layouts:
                print(f"== {name} [{layout}]\n{''.join(prompt_parts(tok, layout, lines))}\n")
        print(f"{len(records)} records; lines per record: {sorted({len(x[2]) for x in records})}")
        return

    model = AutoModelForCausalLM.from_pretrained(args.llm, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = model.to(args.device).eval()
    print(f"{args.name}: loaded, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB on the GPU", flush=True)
    rows = []
    with torch.no_grad():
        for layout in layouts:
            for name, r, lines in records:
                ids, fixed = encode(tok, layout, lines, args.device)
                logits = model(input_ids=ids).logits[0, -1]
                py, pn = answer(logits, yes, no)
                rows.append({
                    "weights": args.name, "layout": layout, "run": name, "episode": r["episode"],
                    "expected": r.get("expected_behavior"), "n_lines": len(lines), "lines": lines_text(lines),
                    "tokens": ids.shape[1], "fixed_tokens": fixed, "p_yes": f"{py:.6f}", "p_no": f"{pn:.6f}",
                    "score": f"{py / (py + pn):.6f}" if py + pn else "",
                    "top": " | ".join(f"{tok.decode([i])!r} {v:.3f}" for v, i in zip(*torch.softmax(logits.float(), -1).topk(3))),
                })
            done = [float(x["score"]) for x in rows if x["layout"] == layout and x["score"]]
            mass = [float(x["p_yes"]) + float(x["p_no"]) for x in rows if x["layout"] == layout]
            print(f"{args.name} [{layout}]: {len(done)} records, score median {statistics.median(done):.3f}, "
                  f"min {min(done):.3f}, max {max(done):.3f}; yes+no mass median {statistics.median(mass):.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written {args.out}", flush=True)

    if args.timing:
        some = [x for x in records if x[2]][: args.timing]
        for layout in layouts:
            whole, cached, new, gap, state = [], [], [], [], None
            with torch.no_grad():
                for k, (_, _, lines) in enumerate(some):
                    ids, fixed = encode(tok, layout, lines, args.device)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    full = model(input_ids=ids).logits[0, -1]
                    torch.cuda.synchronize()
                    whole.append(time.perf_counter() - t)
                    t = time.perf_counter()
                    part, state = cached_call(model, ids, fixed, state)
                    torch.cuda.synchronize()
                    if k:  # the first call also computes the fixed part's state
                        cached.append(time.perf_counter() - t)
                        new.append(ids.shape[1] - fixed)
                    a, b = answer(full, yes, no), answer(part, yes, no)
                    gap.append(abs(a[0] / sum(a) - b[0] / sum(b)))
            print(f"timing [{layout}] on {len(some)} records: whole prompt {1000 * statistics.median(whole):.0f} ms (median); "
                  f"with the fixed part's state reused {1000 * statistics.median(cached):.0f} ms for {statistics.median(new):.0f} "
                  f"new tokens ({1000 * sum(cached) / sum(new):.1f} ms a token); largest difference of the score {max(gap):.4f}", flush=True)


if __name__ == "__main__":
    main()
