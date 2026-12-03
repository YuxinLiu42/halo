"""Check that the cached LLM step gives what the full pass gives (LLM only, on token embeddings as inputs).

Usage: python check_llm_cache.py --llm <VoiceChat-11B-llm-hf> [--device cuda] [--frames 300]
Prints the largest difference of the last hidden state and whether every greedy token agrees.
"""

import argparse
import time

import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

import llm_cache

CODE = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--llm", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", type=int, default=300)
    args = p.parse_args()
    cls = get_class_from_dynamic_module("modeling_nemotron_h.NemotronHForCausalLM", CODE)  # the folder holds weights only
    model = cls.from_pretrained(args.llm, torch_dtype=torch.float32).to(args.device).eval()
    llm, head = model.backbone, model.lm_head
    torch.manual_seed(0)
    ids = torch.randint(0, 30000, (1, args.frames), device=args.device)
    x = llm.embeddings(ids) + llm.embeddings(ids.flip(1)) + 2.0 * llm.embeddings(torch.full_like(ids, 12))
    t0 = time.time()
    full = llm(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state
    t_full = time.time() - t0
    llm_cache.patch_llm(llm)
    cache, steps, t0 = llm_cache.new_cache(llm), [], time.time()
    for t in range(args.frames):
        steps.append(llm(inputs_embeds=x[:, t : t + 1], cache_params=cache, return_dict=True).last_hidden_state)
    t_step = time.time() - t0
    step = torch.cat(steps, dim=1)
    same = (head(full).argmax(-1) == head(step).argmax(-1)).float().mean().item()
    print(f"frames {args.frames}; max abs difference {float((full - step).abs().max()):.3e} (scale {float(full.abs().mean()):.3e}); "
          f"greedy tokens equal {same:.4f}; full pass {t_full:.1f}s, {args.frames} cached steps {t_step:.1f}s")


if __name__ == "__main__":
    main()
