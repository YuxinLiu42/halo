"""Put an LLM back into a VoiceChat checkpoint: the reverse of extract_llm.py.

Takes a Hugging Face NemotronHForCausalLM folder (the extracted LLM, or a trained one with its adapters
merged) and writes a VoiceChat checkpoint folder in which only the LLM's tensors are replaced:
    backbone.embeddings.* -> stt_model.embed_tokens.*
    backbone.X            -> stt_model.llm.X
    lm_head.*             -> stt_model.lm_head.*
Everything else (speech encoder, function head, speech decoder, codec) is copied from the original, and the
other files of the checkpoint folder are linked. Tensors are stored as fp32, as in the original.

Usage: python insert_llm.py --voicechat <VoiceChat-11B dir> --llm <HF folder> --out <new checkpoint dir>
"""

import argparse
import glob
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def rename(key: str) -> str:
    if key.startswith("backbone.embeddings."):
        return "stt_model.embed_tokens." + key[len("backbone.embeddings.") :]
    if key.startswith("backbone."):
        return "stt_model.llm." + key[len("backbone.") :]
    return "stt_model." + key  # lm_head.*


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--voicechat", required=True, type=Path)
    p.add_argument("--llm", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    new = {}
    for shard in sorted(glob.glob(str(args.llm / "model*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            new.update({rename(k): f.get_tensor(k).to(torch.float32) for k in f.keys()})

    tensors, changed, max_diff = {}, 0, 0.0
    with safe_open(str(args.voicechat / "model.safetensors"), framework="pt") as f:
        metadata = f.metadata()
        for key in f.keys():
            old = f.get_tensor(key)
            if key in new:
                assert new[key].shape == old.shape, f"{key}: {tuple(new[key].shape)} != {tuple(old.shape)}"
                diff = float((new[key] - old).abs().max())
                changed += diff > 0
                max_diff = max(max_diff, diff)
                tensors[key] = new.pop(key)
            else:
                tensors[key] = old
    assert not new, f"LLM tensors with no place in the checkpoint: {sorted(new)[:5]}"
    save_file(tensors, str(args.out / "model.safetensors"), metadata=metadata)
    for path in args.voicechat.iterdir():
        if path.name not in ("model.safetensors", ".cache") and not (args.out / path.name).exists():
            (args.out / path.name).symlink_to(path.resolve())
    report = {"llm": args.llm.name, "tensors": len(tensors), "llm_tensors_changed": int(changed), "max_abs_diff": max_diff}
    (args.out / "insert_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
