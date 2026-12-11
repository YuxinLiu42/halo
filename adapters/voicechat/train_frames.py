#!/usr/bin/env python
"""SFT of VoiceChat's LLM on frame inputs, on Halo's SFT trainer.

VoiceChat's LLM reads one input vector per 80 ms frame (the sum of the agent's previous token, the audio feature
and a function-channel token), not token ids. `build_frames.py` writes those vectors with their labels and loss
weights, one safetensors file per dialogue and an `index.jsonl`. This script trains the LLM on them: Halo loads
the model, sets up LoRA and runs the loop; the only parts of its own are the collator (reads the files) and the
loss (cross-entropy per frame with NeMo's weights: reply start 12.5, turn end 7.5, reply text 5, silence 1).

With VOICECHAT_FUNCTION_LOSS=<weight> in the environment (default 0: text loss alone) the function channel is
trained too: VoiceChat's function head (`voicechat_function_head.safetensors` in the model folder, kept frozen)
reads the same last hidden states as the text head, and its weighted cross-entropy (pad 0.3, call marks 6, the
call's text 64, as NeMo) is added with that weight. Without it LoRA moves the hidden states the head reads and
the tool call is lost. The log then carries the function loss and accuracy on the call's frames and on the other
frames apart (`function_loss_call`, `function_loss_no_call`, ...); a window with no call frame reports 0 for the call.

With VOICECHAT_SAVE_AT_EPOCHS=1.5,1.75,2 (fractions of an epoch) a checkpoint is saved at each of those points, besides
what `save_strategy` saves (step = round(epoch x steps per epoch)). With VOICECHAT_STOP_AT_EPOCH=2 the run saves a
checkpoint at that point and ends there; the learning-rate schedule stays that of `num_train_epochs`, so the weights
are those the whole run has at that step.

It takes Halo's SFT config; `dataset` (in the YAML) is the path of `index.jsonl`. Rows are whole dialogues, one per batch row.
Launch: torchrun --standalone --nproc_per_node=1 adapters/voicechat/train_frames.py <config> \
            --model_name_or_path=<VoiceChat-11B-llm-hf>
"""

import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from safetensors.torch import load_file
from transformers import TrainerCallback
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.entrypoints.model_setup import load_policy_model, log_model_info
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.runtime.collectives import barrier
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics

LABEL_IGNORE_INDEX = -100


class FrameCollator:
    """Rows of `index.jsonl` to a padded batch of frame inputs, labels and loss weights."""

    required_dataset_columns = ("file",)

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        items = [load_file(row["file"]) for row in rows]
        width = max(item["labels"].shape[0] for item in items)
        batch = {
            "inputs_embeds": torch.zeros(len(items), width, self.hidden_size, dtype=torch.float16),
            "attention_mask": torch.zeros(len(items), width, dtype=torch.long),
            "labels": torch.full((len(items), width), LABEL_IGNORE_INDEX, dtype=torch.long),
            "loss_weights": torch.zeros(len(items), width, dtype=torch.float32),
            "function_labels": torch.full((len(items), width), LABEL_IGNORE_INDEX, dtype=torch.long),
            "function_loss_weights": torch.zeros(len(items), width, dtype=torch.float32),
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
            batch["labels"][i, :n] = item["labels"]
            batch["loss_weights"][i, :n] = item["loss_weights"]
            batch["function_labels"][i, :n] = item["function_labels"]
            batch["function_loss_weights"][i, :n] = item["function_loss_weights"]
        return batch


class FrameSFTTrainer(DistributedSFTTrainer):
    """SFT on precomputed input vectors with a weight on every frame's loss."""

    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "frame inputs are trained on one GPU or with data parallelism: drop pipeline_parallel_size"
    LOSS_READS_LOGITS = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The loss below is its own weighted mean: HF must not scale it by the batch's token count again.
        self.model_accepts_loss_kwargs = False
        self._input_dtype = self.model.get_input_embeddings().weight.dtype
        self.function_loss_weight = float(os.environ.get("VOICECHAT_FUNCTION_LOSS", "0"))
        self._function_head, self._last_hidden = None, None

    def set_function_head(self, weight: torch.Tensor) -> None:
        """Keep VoiceChat's function head (frozen) and catch the hidden states the text head reads."""
        head = self.model.get_output_embeddings()
        self._function_head = weight.to(device=head.weight.device, dtype=head.weight.dtype).requires_grad_(False)
        head.register_forward_hook(lambda module, args, output: setattr(self, "_last_hidden", args[0]))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """The weighted mean over frames of the cross-entropy of frame t's prediction against frame t + 1's label."""
        inputs.pop("_prediction_loss_only", None)
        weights, labels = inputs.pop("loss_weights"), inputs.pop("labels")
        function_labels, function_weights = inputs.pop("function_labels"), inputs.pop("function_loss_weights")
        outputs = model(
            inputs_embeds=inputs["inputs_embeds"].to(self._input_dtype),
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        targets, target_weights = labels[:, 1:], weights[:, 1:]
        trained = (targets != LABEL_IGNORE_INDEX) & (target_weights > 0)
        frame_loss = torch.nn.functional.cross_entropy(
            outputs.logits[:, :-1][trained].float(), targets[trained], reduction="none"
        )
        loss = (frame_loss * target_weights[trained]).sum() / target_weights[trained].sum().clamp_min(1.0)
        training = self.model.training
        metrics = self._loss_metrics["train" if training else "eval"]
        metrics.fraction("text_loss", (frame_loss * target_weights[trained]).detach().sum(), target_weights[trained].sum())
        if self._function_head is not None:
            targets, target_weights = function_labels[:, 1:], function_weights[:, 1:]
            trained = (targets != LABEL_IGNORE_INDEX) & (target_weights > 0)
            logits = torch.nn.functional.linear(self._last_hidden[:, :-1][trained], self._function_head)
            frame_loss = torch.nn.functional.cross_entropy(logits.float(), targets[trained], reduction="none")
            function_loss = (frame_loss * target_weights[trained]).sum() / target_weights[trained].sum().clamp_min(1.0)
            loss = loss + self.function_loss_weight * function_loss
            # Nearly every frame is "no call" (weight 0.3); the call's marks and text weigh 6 and 64. Apart, so a falling
            # mean cannot hide a model that stops calling.
            call = target_weights[trained] > 1
            hit = (logits.argmax(dim=-1) == targets[trained]).detach()
            metrics.fraction("function_loss_call", frame_loss[call].detach().sum(), call.sum())
            metrics.fraction("function_loss_no_call", frame_loss[~call].detach().sum(), (~call).sum())
            metrics.fraction("function_call_accuracy", hit[call].sum(), call.sum())
            metrics.fraction("function_no_call_accuracy", hit[~call].sum(), (~call).sum())
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, None, training=training
        )
        return (loss, outputs) if return_outputs else loss


class SaveAtEpochs(TrainerCallback):
    """Saves a checkpoint at the given fractions of an epoch (VOICECHAT_SAVE_AT_EPOCHS); with `stop_at`, ends the
    run after the checkpoint at that fraction (VOICECHAT_STOP_AT_EPOCH)."""

    def __init__(self, epochs: list[float], stop_at: float | None = None) -> None:
        self.epochs, self.stop_at, self.steps, self.stop_step = epochs, stop_at, set(), None

    def on_train_begin(self, args, state, control, **kwargs):
        per_epoch = state.max_steps / args.num_train_epochs
        self.steps = {round(e * per_epoch) for e in self.epochs}
        if self.stop_at is not None:
            self.stop_step = round(self.stop_at * per_epoch)
            self.steps.add(self.stop_step)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_save = True
        if state.global_step == self.stop_step:
            control.should_training_stop = True
        return control


def load_frame_rows(index: Path) -> Dataset:
    """The dialogues of `index.jsonl` as rows holding the absolute path of their file and their length."""
    if index.name != "index.jsonl" or not index.is_file():
        raise ValueError(f"dataset must be the index.jsonl that build_frames.py writes, got '{index}'.")
    rows = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    return Dataset.from_list([{"file": str(index.parent / row["file"]), "frames": row["frames"]} for row in rows])


def main() -> None:
    args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    if sft_config.packing or sft_config.padding_free:
        raise ValueError("Frame inputs are whole dialogues, one per batch row: set packing and padding_free to false.")
    context = init_training_script(
        args, sft_config, model_config, dist_args, script_prefix="sft-frames", trainer_cls=FrameSFTTrainer
    )
    train_dataset = load_frame_rows(Path(args.dataset if isinstance(args.dataset, str) else args.dataset[0]))

    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=False)
    model = policy.model
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, policy.tokenizer)

    callbacks = configure_balancing_and_build_callbacks(args, sft_config, model, context)
    save_at, stop_at = os.environ.get("VOICECHAT_SAVE_AT_EPOCHS"), os.environ.get("VOICECHAT_STOP_AT_EPOCH")
    if save_at or stop_at:
        epochs = [float(e) for e in save_at.split(",")] if save_at else []
        callbacks = [*(callbacks or []), SaveAtEpochs(epochs, float(stop_at) if stop_at else None)]
    disable_trl_dataset_prep(sft_config)
    barrier()

    trainer = FrameSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=policy.processing_class,
        peft_config=peft_config,
        data_collator=FrameCollator(model.config.hidden_size),
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    if trainer.function_loss_weight > 0:
        head = load_file(str(Path(model_config.model_name_or_path) / "voicechat_function_head.safetensors"))
        trainer.set_function_head(head["function_head.weight"])
    run_trainer(trainer, context, method_name="SFT", extra_start_log=["modality: frames", f"function channel loss weight: {trainer.function_loss_weight}"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
