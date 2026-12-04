"""The SFT run on frame inputs (``frame_inputs``), which ``scripts/training/sft.py`` hands off to before any text or
image setup: one dialogue of precomputed input vectors per batch row (``agent-docs/training-methods/sft.md``)."""

from pathlib import Path

from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.frames import FrameCollator, load_frame_rows
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.entrypoints.model_setup import load_policy_model, log_model_info
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    run_trainer,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.runtime.collectives import barrier
from halo.trainers.sft_frames import FrameSFTTrainer


def run_frame_sft(
    args: SFTScriptArguments, sft_config: SFTConfig, model_config: ModelArguments, dist_args: ParallelismArguments
) -> None:
    """Load the model, set up LoRA, and train on the dialogues the ``index.jsonl`` in ``dataset`` names."""
    if sft_config.packing or sft_config.padding_free:
        raise ValueError(
            "frame_inputs rows are whole dialogues, one per batch row: set packing and padding_free to false."
        )
    if not isinstance(args.dataset, str):
        raise ValueError("frame_inputs: dataset is the path of one index.jsonl.")
    context = init_training_script(
        args, sft_config, model_config, dist_args, script_prefix="sft-frames", trainer_cls=FrameSFTTrainer
    )
    train_dataset = load_frame_rows(Path(args.dataset))
    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=False)
    model = policy.model
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, policy.tokenizer)
    callbacks = configure_balancing_and_build_callbacks(args, sft_config, model, context)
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
    if args.function_head_loss_weight:
        trainer.set_function_head(model_config.model_name_or_path, args.function_head_loss_weight)
    run_trainer(
        trainer,
        context,
        method_name="SFT",
        extra_start_log=["modality: frames", f"function head loss weight: {args.function_head_loss_weight}"],
    )
