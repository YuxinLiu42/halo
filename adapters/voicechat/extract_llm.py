"""Take VoiceChat's LLM out of its checkpoint into a Hugging Face NemotronHForCausalLM folder.

The LLM's tensors keep their values and dtype (fp32); only the names change:
    stt_model.llm.X          -> backbone.X
    stt_model.embed_tokens.* -> backbone.embeddings.*
    stt_model.lm_head.*      -> lm_head.*
Config, tokenizer and model code are copied from the Nano-9B-v2 snapshot the LLM was continued from,
with `torch_dtype` set to float32. `stt_model.function_head.weight` is saved beside the model, since
the Hugging Face class has no place for it. Also reports how far each tensor is from Nano-9B-v2's.

Usage: python extract_llm.py --voicechat <VoiceChat-11B dir> --nano <Nano-9B-v2 snapshot dir> --out <dir>
"""

import argparse
import glob
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def rename(key: str) -> str | None:
    if key.startswith("stt_model.llm."):
        return "backbone." + key[len("stt_model.llm.") :]
    if key.startswith("stt_model.embed_tokens."):
        return "backbone.embeddings." + key[len("stt_model.embed_tokens.") :]
    if key.startswith("stt_model.lm_head."):
        return "lm_head." + key[len("stt_model.lm_head.") :]
    return None


def copy_config_and_code(nano: Path, out: Path) -> None:
    """Copy Nano's config, tokenizer and model code (its .json and .py files) and set `torch_dtype` to float32.

    Only the shard index is left out: it lists Nano's weight files, and this folder has one `model.safetensors`.
    `modeling_nemotron_h.py` has to come along: `config.json` names it in `auto_map`, and Halo's merge
    (`merge_peft_adapters.py`) stops when the folder it reads does not hold it.
    """
    for path in nano.iterdir():
        if path.suffix in {".json", ".py"} and path.name != "model.safetensors.index.json":
            shutil.copy(path, out / path.name)
    config = json.loads((out / "config.json").read_text())
    config["torch_dtype"] = "float32"
    (out / "config.json").write_text(json.dumps(config, indent=2))
    refs = [ref for ref in config.get("auto_map", {}).values() if isinstance(ref, str) and "--" not in ref]
    named = {ref.split(".")[0] for ref in refs}
    missing = sorted(m for m in named if not (out / f"{m}.py").exists())
    assert not missing, f"config.json's auto_map names {missing}, which {nano} does not hold as .py files"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--voicechat", required=True, type=Path)
    p.add_argument("--nano", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    nano = {}
    for shard in sorted(glob.glob(str(args.nano / "model-*.safetensors"))):
        handle = safe_open(shard, framework="pt")
        nano.update({k: handle for k in handle.keys()})

    llm, drift = {}, []
    with safe_open(str(args.voicechat / "model.safetensors"), framework="pt") as vc:
        for key in vc.keys():
            new = rename(key)
            if new is None:
                continue
            tensor = vc.get_tensor(key)
            llm[new] = tensor
            base = nano[new].get_tensor(new).float()
            drift.append({"key": new, "rel_l2": float((tensor - base).norm() / base.norm().clamp_min(1e-12))})
        function_head = vc.get_tensor("stt_model.function_head.weight")

    assert set(llm) == set(nano), f"key sets differ: {sorted(set(llm) ^ set(nano))[:5]}"
    save_file(llm, str(args.out / "model.safetensors"), metadata={"format": "pt"})
    save_file({"function_head.weight": function_head}, str(args.out / "voicechat_function_head.safetensors"))

    copy_config_and_code(args.nano, args.out)

    rels = sorted(d["rel_l2"] for d in drift)
    summary = {
        "tensors": len(llm),
        "parameters": sum(t.numel() for t in llm.values()),
        "rel_l2_vs_nano": {"min": rels[0], "median": rels[len(rels) // 2], "max": rels[-1]},
        "lm_head_vs_function_head_rel_l2": float((llm["lm_head.weight"] - function_head).norm() / function_head.norm()),
        "most_changed": sorted(drift, key=lambda d: -d["rel_l2"])[:10],
    }
    (args.out / "extract_report.json").write_text(json.dumps({"summary": summary, "drift": drift}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
