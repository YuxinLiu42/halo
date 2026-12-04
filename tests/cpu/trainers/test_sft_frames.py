"""SFT on frame inputs (``frame_inputs``): the index, the collator, the weighted loss and the config's refusals."""

import json

import pytest
import torch
from safetensors.torch import save_file

from halo.configs.sft import SFTScriptArguments
from halo.data.collators.frames import FrameCollator, load_frame_rows
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.sft_frames import weighted_frame_loss

HIDDEN = 4


def _write_dialogue(path, frames: int, *, function: bool = True) -> None:
    item = {
        "inputs_embeds": torch.randn(frames, HIDDEN).half(),
        "labels": torch.arange(frames),
        "loss_weights": torch.ones(frames),
    }
    if function:
        item["function_labels"] = torch.full((frames,), 7)
        item["function_loss_weights"] = torch.full((frames,), 0.3)
    save_file(item, str(path))


def _index(tmp_path, lengths: list[int]):
    for i, n in enumerate(lengths):
        _write_dialogue(tmp_path / f"d{i}.safetensors", n)
    index = tmp_path / "index.jsonl"
    index.write_text(
        "".join(json.dumps({"file": f"d{i}.safetensors", "frames": n}) + "\n" for i, n in enumerate(lengths))
    )
    return index


def test_index_rows_hold_absolute_files(tmp_path):
    rows = load_frame_rows(_index(tmp_path, [3, 5]))
    assert rows["file"] == [str(tmp_path / "d0.safetensors"), str(tmp_path / "d1.safetensors")]
    assert rows["frames"] == [3, 5]


def test_index_refuses_another_file(tmp_path):
    other = tmp_path / "rows.jsonl"
    other.write_text("")
    with pytest.raises(ValueError, match="index.jsonl"):
        load_frame_rows(other)


def test_collator_pads_right_and_keeps_both_channels(tmp_path):
    rows = load_frame_rows(_index(tmp_path, [3, 5]))
    batch = FrameCollator(HIDDEN)([rows[0], rows[1]])
    assert batch["inputs_embeds"].shape == (2, 5, HIDDEN)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch["labels"][0].tolist() == [0, 1, 2, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX]
    assert batch["loss_weights"][0].tolist() == [1, 1, 1, 0, 0]
    assert batch["function_labels"][1].tolist() == [7] * 5
    assert torch.allclose(batch["function_loss_weights"][0], torch.tensor([0.3, 0.3, 0.3, 0, 0]))


def test_collator_without_function_channel_trains_none_of_it(tmp_path):
    _write_dialogue(tmp_path / "d.safetensors", 3, function=False)
    batch = FrameCollator(HIDDEN)([{"file": str(tmp_path / "d.safetensors")}])
    assert (batch["function_labels"] == LABEL_IGNORE_INDEX).all()
    assert (batch["function_loss_weights"] == 0).all()


def test_collator_refuses_another_hidden_size(tmp_path):
    rows = load_frame_rows(_index(tmp_path, [3]))
    with pytest.raises(ValueError, match="build the frames"):
        FrameCollator(HIDDEN + 1)([rows[0]])


def test_loss_is_the_weighted_mean_of_the_next_frame_cross_entropy():
    logits = torch.randn(1, 4, 6)
    labels = torch.tensor([[LABEL_IGNORE_INDEX, 2, 5, LABEL_IGNORE_INDEX]])
    weights = torch.tensor([[0.0, 1.0, 12.5, 3.0]])
    loss, frame_loss, w, _ = weighted_frame_loss(logits, labels, weights)
    # Frame 0 predicts label 2 (weight 1), frame 1 predicts label 5 (weight 12.5); frame 2's target is ignored.
    ce = torch.nn.functional.cross_entropy(logits[0, :2], torch.tensor([2, 5]), reduction="none")
    assert torch.allclose(frame_loss, ce)
    assert torch.allclose(w, torch.tensor([1.0, 12.5]))
    assert torch.allclose(loss, (ce[0] * 1 + ce[1] * 12.5) / 13.5)


def test_loss_ignores_zero_weighted_frames():
    logits = torch.randn(1, 3, 6)
    labels = torch.tensor([[0, 1, 2]])
    loss, frame_loss, _, _ = weighted_frame_loss(logits, labels, torch.tensor([[1.0, 0.0, 2.0]]))
    assert frame_loss.numel() == 1
    assert torch.allclose(loss, torch.nn.functional.cross_entropy(logits[0, 1:2], torch.tensor([2])))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"function_head_loss_weight": 1.0}, "needs frame_inputs"),
        ({"frame_inputs": True, "function_head_loss_weight": -1.0}, "function_head_loss_weight"),
        ({"frame_inputs": True, "tree_packing": True, "tree_share_markers": ["x"]}, "whole dialogues"),
    ],
)
def test_config_refusals(fields, message):
    with pytest.raises(ValueError, match=message):
        SFTScriptArguments(dataset="index.jsonl", **fields)


def test_config_accepts_frame_inputs_with_function_head():
    args = SFTScriptArguments(dataset="index.jsonl", frame_inputs=True, function_head_loss_weight=1.0)
    assert args.frame_inputs and args.function_head_loss_weight == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
