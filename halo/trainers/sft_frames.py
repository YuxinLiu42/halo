"""The SFT trainer of frame inputs (``frame_inputs``): a weighted per-frame loss, and optionally a frozen second head's
loss on the same hidden states (VoiceChat's function channel, ``function_head_loss_weight``)."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics

FUNCTION_HEAD_FILE = "voicechat_function_head.safetensors"
FUNCTION_HEAD_KEY = "function_head.weight"
# A function-channel frame weighted above this is part of a call (NeMo: pad 0.3, call marks 6, call text 64).
CALL_WEIGHT_FLOOR = 1.0


def weighted_frame_loss(
    logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss, per-frame loss, weights, trained mask)``: frame t's logits against frame t + 1's label."""
    targets, target_weights = labels[:, 1:], weights[:, 1:]
    trained = (targets != LABEL_IGNORE_INDEX) & (target_weights > 0)
    frame_loss = torch.nn.functional.cross_entropy(logits[:, :-1][trained].float(), targets[trained], reduction="none")
    w = target_weights[trained]
    return (frame_loss * w).sum() / w.sum().clamp_min(1.0), frame_loss, w, trained


class FrameSFTTrainer(DistributedSFTTrainer):
    """SFT on precomputed input vectors with a weight on every frame's loss.

    With a function head set, that head (frozen) reads the same last hidden states as the text head, and its weighted
    cross-entropy is added with ``function_head_loss_weight``: without it LoRA moves the states the head reads and
    VoiceChat's tool calls are lost.
    """

    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "frame inputs are trained on one GPU or with data parallelism: drop pipeline_parallel_size"
    LOSS_READS_LOGITS = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The loss below is its own weighted mean: HF must not scale it by the batch's token count again.
        self.model_accepts_loss_kwargs = False
        self._input_dtype = self.model.get_input_embeddings().weight.dtype
        self.function_loss_weight = 0.0
        self._function_head, self._last_hidden = None, None

    def set_function_head(self, model_dir: str, loss_weight: float) -> None:
        """Keep the frozen function head of ``model_dir`` and catch the hidden states the text head reads."""
        path = Path(model_dir) / FUNCTION_HEAD_FILE
        if not path.is_file():
            raise ValueError(f"function_head_loss_weight is set, and the model folder holds no {FUNCTION_HEAD_FILE}.")
        head = self.model.get_output_embeddings()
        weight = load_file(str(path))[FUNCTION_HEAD_KEY]
        self._function_head = weight.to(device=head.weight.device, dtype=head.weight.dtype).requires_grad_(False)
        self.function_loss_weight = loss_weight
        head.register_forward_hook(lambda module, args, output: setattr(self, "_last_hidden", args[0]))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs.pop("_prediction_loss_only", None)
        weights, labels = inputs.pop("loss_weights"), inputs.pop("labels")
        function_labels, function_weights = inputs.pop("function_labels"), inputs.pop("function_loss_weights")
        outputs = model(
            inputs_embeds=inputs["inputs_embeds"].to(self._input_dtype),
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        training = self.model.training
        metrics = self._loss_metrics["train" if training else "eval"]
        loss, frame_loss, w, _ = weighted_frame_loss(outputs.logits, labels, weights)
        metrics.fraction("text_loss", (frame_loss * w).detach().sum(), w.sum())
        if self._function_head is not None:
            logits = torch.nn.functional.linear(self._last_hidden, self._function_head)
            function_loss, frame_loss, w, trained = weighted_frame_loss(logits, function_labels, function_weights)
            loss = loss + self.function_loss_weight * function_loss
            # Nearly every frame is "no call"; apart, a falling mean cannot hide a model that stops calling.
            call = w > CALL_WEIGHT_FLOOR
            hit = (logits[:, :-1][trained].argmax(dim=-1) == function_labels[:, 1:][trained]).detach()
            metrics.fraction("function_loss_call", frame_loss[call].detach().sum(), call.sum())
            metrics.fraction("function_loss_no_call", frame_loss[~call].detach().sum(), (~call).sum())
            metrics.fraction("function_call_accuracy", hit[call].sum(), call.sum())
            metrics.fraction("function_no_call_accuracy", hit[~call].sum(), (~call).sum())
        _record_loss_metrics(metrics, outputs, inputs, labels, None, training=training)
        return (loss, outputs) if return_outputs else loss
