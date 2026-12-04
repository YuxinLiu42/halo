"""Rows of precomputed input vectors, one per frame (``frame_inputs``): the ``index.jsonl`` that names the dialogue files
and their collator. Each file holds ``inputs_embeds`` (frames x hidden), ``labels`` and ``loss_weights``, and optionally
a second channel's ``function_labels`` and ``function_loss_weights``."""

import json
from pathlib import Path

import torch
from datasets import Dataset
from safetensors.torch import load_file

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

INDEX_NAME = "index.jsonl"


def load_frame_rows(index: Path) -> Dataset:
    """The dialogues of ``index.jsonl`` as rows holding the absolute path of their file and their frame count."""
    if index.name != INDEX_NAME or not index.is_file():
        raise ValueError(f"frame_inputs: dataset must be the path of an {INDEX_NAME}, got '{index}'.")
    rows = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"frame_inputs: {index} names no file.")
    return Dataset.from_list([{"file": str(index.parent / row["file"]), "frames": row["frames"]} for row in rows])


class FrameCollator:
    """Rows of ``index.jsonl`` to a right-padded batch of frame inputs, labels and loss weights."""

    required_dataset_columns = ("file",)

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        items = [load_file(row["file"]) for row in rows]
        width = max(item["labels"].shape[0] for item in items)
        size = (len(items), width)
        batch = {
            "inputs_embeds": torch.zeros(*size, self.hidden_size, dtype=items[0]["inputs_embeds"].dtype),
            "attention_mask": torch.zeros(size, dtype=torch.long),
            "labels": torch.full(size, LABEL_IGNORE_INDEX, dtype=torch.long),
            "loss_weights": torch.zeros(size, dtype=torch.float32),
            "function_labels": torch.full(size, LABEL_IGNORE_INDEX, dtype=torch.long),
            "function_loss_weights": torch.zeros(size, dtype=torch.float32),
        }
        for i, (row, item) in enumerate(zip(rows, items, strict=True)):
            n = item["labels"].shape[0]
            if item["inputs_embeds"].shape != (n, self.hidden_size):
                raise ValueError(
                    f"{row['file']} holds inputs of shape {tuple(item['inputs_embeds'].shape)}, and the model needs "
                    f"({n}, {self.hidden_size}): build the frames with the checkpoint this run trains."
                )
            batch["inputs_embeds"][i, :n] = item["inputs_embeds"]
            batch["attention_mask"][i, :n] = 1
            for key in ("labels", "loss_weights", "function_labels", "function_loss_weights"):
                if key in item:
                    batch[key][i, :n] = item[key]
        return batch
