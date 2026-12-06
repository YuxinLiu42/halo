#!/usr/bin/env python
"""train_frames.py with the early-layer adapter (voice_adapter.py) trained beside the LoRA.

train_frames.py itself is not changed. The frames come from build_frames_voice.py (they carry the encoder layer's
output). Per batch the adapter's output is added to the LLM's inputs at the audio rows; in a share of the rows
(VOICECHAT_VOICE_DROPOUT, default 0.3) it is left out, so the LoRA still learns from the words alone and the model
stays usable with the module switched off. The adapter is in float32 (as peft keeps the LoRA weights) and is saved
into every checkpoint folder as `voice_adapter.safetensors` with `voice_adapter.json`.

Environment: VOICECHAT_VOICE_LAYER (6 or 12, required), VOICECHAT_VOICE_DROPOUT, and train_frames.py's own.
Launch: as train_frames.py.
"""

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import TrainerCallback

import train_frames as tf
from voice_adapter import D_ENCODER, D_MID, WINDOW_F, VoiceAdapter

LAYER = int(os.environ["VOICECHAT_VOICE_LAYER"])
DROPOUT = float(os.environ.get("VOICECHAT_VOICE_DROPOUT", "0.3"))


class VoiceCollator(tf.FrameCollator):
    """FrameCollator plus the layer's output on the encoder's frames and where those frames sit in the rows."""

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        batch = super().__call__(rows)
        items = [load_file(row["file"]) for row in rows]
        width = max(item["audio_pos"].shape[0] for item in items)
        batch["voice_feats"] = torch.zeros(len(items), width, D_ENCODER, dtype=torch.float16)
        batch["voice_pos"] = torch.full((len(items), width), -1, dtype=torch.long)
        for i, item in enumerate(items):
            n = item["audio_pos"].shape[0]
            batch["voice_feats"][i, :n] = item[f"voice{LAYER}"]
            batch["voice_pos"][i, :n] = item["audio_pos"]
        return batch


class SaveVoiceAdapter(TrainerCallback):
    """Writes the adapter into each checkpoint folder the trainer saves."""

    def __init__(self, adapter: VoiceAdapter) -> None:
        self.adapter = adapter

    def on_save(self, args, state, control, **kwargs):
        out = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if state.is_world_process_zero and out.is_dir():
            save_file({k: v.detach().float().cpu() for k, v in self.adapter.state_dict().items()}, str(out / "voice_adapter.safetensors"))
            (out / "voice_adapter.json").write_text(json.dumps(
                {"layer": LAYER, "d_in": D_ENCODER, "d_mid": D_MID, "d_out": self.adapter.up.out_features, "window_frames": WINDOW_F,
                 "row_dropout": DROPOUT, "step": state.global_step, "epoch": state.epoch}, indent=2) + "\n")


class VoiceSFTTrainer(tf.FrameSFTTrainer):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        embed = self.model.get_input_embeddings().weight
        # A submodule of the model, so the optimizer (built from the model's trainable parameters) trains it
        self.model.voice_adapter = VoiceAdapter(d_out=embed.shape[1]).to(device=embed.device, dtype=torch.float32)
        self.voice_adapter = self.model.voice_adapter
        self.add_callback(SaveVoiceAdapter(self.voice_adapter))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        feats, pos = inputs.pop("voice_feats"), inputs.pop("voice_pos")
        x = inputs["inputs_embeds"].to(self._input_dtype).clone()
        valid = pos >= 0
        delta = self.voice_adapter(feats.to(device=x.device, dtype=torch.float32), valid.to(x.device))
        for b in range(x.shape[0]):
            if self.model.training and torch.rand(()).item() < DROPOUT:
                continue  # this row without the adapter
            x[b, pos[b][valid[b]]] += delta[b][valid[b]].to(x.dtype)
        inputs["inputs_embeds"] = x
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)


if __name__ == "__main__":
    tf.FrameCollator = VoiceCollator
    tf.FrameSFTTrainer = VoiceSFTTrainer
    tf.with_distributed_teardown(tf.main)()
