"""Step cache for VoiceChat's LLM, so that offline inference costs one LLM step per frame.

NeMo's offline loop turns the cache off for Nemotron and runs the whole prefix again at every frame (the time per
frame grows with the length). The reason is in the LLM's own code: its attention layers are never handed the cache,
and nothing counts the position. This module hands the cache to the attention layers, counts the position, and
makes `_init_inference` start with a cache. The weights and the inputs are the same; the numbers can differ in
the last digits from the uncached run, so the outputs are checked against it (`check_llm_cache.py`).

Usage: `llm_cache.install(model.stt_model)` once after the model is built.
"""

import sys

import torch


class StateList(list):
    """A list of per-layer states that can carry a `device`."""


def patch_llm(llm) -> None:
    """Make `llm(inputs_embeds=..., cache_params=cache)` a correct cached step."""
    current = {"cache": None}
    for block in llm.layers:
        if block.block_type == "attention":
            block.mixer.forward = lambda hs, _f=block.mixer.forward, **kw: _f(hs, past_key_value=current["cache"], **kw)
    plain = llm.forward

    def forward(inputs_embeds=None, cache_params=None, use_cache=None, **kw):
        if cache_params is None:
            return plain(inputs_embeds=inputs_embeds, use_cache=False, **kw)
        n = inputs_embeds.shape[1]
        kw["cache_position"] = torch.arange(cache_params.seen, cache_params.seen + n, device=inputs_embeds.device)
        cache_params.seen += n
        current["cache"] = cache_params
        try:
            return plain(inputs_embeds=inputs_embeds, cache_params=cache_params, use_cache=True, **kw)
        finally:
            current["cache"] = None

    llm.forward = forward


def new_cache(llm, batch: int = 1):
    """An empty cache for one sequence."""
    weight = next(llm.parameters())
    cache = sys.modules[type(llm).__module__].HybridMambaAttentionDynamicCache(llm.config, batch, dtype=weight.dtype, device=weight.device)
    # The model's code reads three things the class never sets: the kernel size, and a device on the two state lists.
    cache.conv_kernel_size = llm.config.conv_kernel
    cache.conv_states, cache.ssm_states = StateList(cache.conv_states), StateList(cache.ssm_states)
    cache.conv_states.device = cache.ssm_states.device = weight.device
    cache.seen = 0
    return cache


def install(stt) -> None:
    """Patch the LLM and let NeMo's offline loop use the cache."""
    patch_llm(stt.llm)
    plain = stt._init_inference

    def _init_inference(*args, **kwargs):
        state = plain(*args, **kwargs)
        state["cache"], state["use_cache"] = new_cache(stt.llm, state["B"]), True
        return state

    stt._init_inference = _init_inference
