"""Where does a model start a tool call? Teacher-forced over frame files (build_frames.py), no generation.

For every frame file of an index, the LLM reads the gold inputs and VoiceChat's function head predicts the next
frame's function token. A call starts where the label is the call-start mark (weight 6 at the head of a call). Per
dialogue: the gold call starts, the predicted ones, the predicted starts with no gold start within MATCH_F frames
("call where none belongs", which includes a second call after the gold one), and the gold starts with no prediction
near them. Teacher forcing feeds the gold history, so this is the model's choice at each frame given the right
past, not a free-running conversation. While the gold history holds no call yet, a model that wants to call predicts
the start mark at every frame until the gold call begins: consecutive predicted frames are one call, at its first
frame (`predicted_runs` keeps each run's first and last frame). The other way round it cannot count: a gold call
placed before the frame where the model would call is inserted first, and with a call in its history the model no
longer starts one. The evaluation timelines put the call at the request's end, base calls 0.4 to 0.5 s after it in
the episodes, so "found" is near 0 there for any model with base's timing; it counts only on rows whose gold call
comes later (the general rows: 0.8 s after the line).

Usage: python score_calls.py --llm <HF LLM folder> --head <voicechat_function_head.safetensors> --index <index.jsonl>
           --name <model name> --out <file.jsonl> [--device cuda]
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module

CODE = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
MARK_WEIGHT = 6.0  # build_frames.WF_MARK: the call's start and end marks
MATCH_F = 3


def call_start_id(rows: list[dict]) -> int:
    """The call-start token: the first weight-6 label of a dialogue that holds a call."""
    for item in rows:
        marks = (item["function_loss_weights"] == MARK_WEIGHT).nonzero()
        if len(marks):
            return int(item["function_labels"][marks[0, 0]])
    raise ValueError("no dialogue of the index holds a call")


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--llm", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rows = [json.loads(line) for line in args.index.read_text().splitlines() if line.strip()]
    items = [load_file(str(args.index.parent / r["file"])) for r in rows]
    sotc = call_start_id(items)
    cls = get_class_from_dynamic_module("modeling_nemotron_h.NemotronHForCausalLM", CODE)
    model = cls.from_pretrained(args.llm, torch_dtype=torch.float32).to(args.device).eval()
    head = load_file(args.head)["function_head.weight"].float().to(args.device)
    with args.out.open("w") as out:
        for row, item in zip(rows, items, strict=True):
            x = item["inputs_embeds"].float()[None].to(args.device)
            hidden = model.backbone(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state[0]
            pred = (hidden @ head.T).argmax(-1).cpu()  # pred[t] is the function token of frame t + 1
            labels = item["function_labels"]
            gold = [i for i in range(1, len(labels)) if labels[i] == sotc]
            # only where the model writes the function channel: not the prompt, not a pre-filled tool response (weight 0)
            writes = item["function_loss_weights"] > 0
            frames_pred = [t + 1 for t in range(len(labels) - 1) if pred[t] == sotc and writes[t + 1]]
            runs = [[f, f] for i, f in enumerate(frames_pred) if i == 0 or f != frames_pred[i - 1] + 1]
            for run in runs:
                while run[1] + 1 in frames_pred:
                    run[1] += 1
            predicted = [a for a, _ in runs]
            # a run that reaches the gold start is the gold call, said early or on time
            near = lambda f, others: any(abs(f - o) <= MATCH_F for o in others)
            hits_gold = lambda run: any(run[0] - MATCH_F <= g <= run[1] + MATCH_F for g in gold)
            result = {
                "model": args.name, "file": row["file"], "id": row["id"], "category": row["category"],
                "scene": row.get("scene"), "rule": row.get("rule"), "gold_calls": gold, "predicted_calls": predicted, "predicted_runs": runs,
                "early_frames": [g - r[0] for r in runs for g in gold if hits_gold(r) and r[0] <= g <= r[1] + MATCH_F][:1],
                "calls_where_none_belongs": [r[0] for r in runs if not hits_gold(r)],
                "missed_calls": [g for g in gold if not any(r[0] - MATCH_F <= g <= r[1] + MATCH_F for r in runs)],
            }
            out.write(json.dumps(result) + "\n")
    scored = [json.loads(line) for line in args.out.read_text().splitlines()]
    with_call = [r for r in scored if r["gold_calls"]]
    print(json.dumps({
        "model": args.name, "dialogues": len(scored), "with_gold_call": len(with_call),
        "gold_call_found": sum(not r["missed_calls"] for r in with_call),
        "dialogues_with_call_where_none_belongs": sum(bool(r["calls_where_none_belongs"]) for r in scored),
        "of_them_without_gold_call": sum(bool(r["calls_where_none_belongs"]) for r in scored if not r["gold_calls"]),
    }))


if __name__ == "__main__":
    main()
