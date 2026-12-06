#!/usr/bin/env python
"""run_episode.py with the early-layer adapter (voice_adapter.py) switched on or off.

run_episode.py itself is not changed (a queue runs it); this file imports it and changes two things:

- `--voice-adapter on`: the adapter beside the model (`voice_adapter.safetensors` and `voice_adapter.json` in the
  --checkpoint folder) reads its encoder layer in every call of the speech encoder on audio and its output is added
  to what the encoder hands the LLM. The silence template (the encoder on zeros, for the frames of calls and tool
  responses) gets nothing, as in training. `--voice-adapter off`: nothing is added: the same LoRA without the module.
- `record.config.voice_adapter` holds the layer, on or off and the weights' hash (a settings id of its own for each).

At the end it prints how often the adapter was applied and the mean size of what it added.

Usage: python run_episode_voice.py --voice-adapter on|off <run_episode.py arguments>
       python run_episode_voice.py --voice-adapter on|off --check-replay --privacy-instruction <rule> --repo <omni_privacy>
           <check_cache_episode.py arguments>     (the last round of a run replayed without resuming, under its rule)
"""

import argparse
import functools
import json
import sys
from pathlib import Path

import run_episode as re_
from voice_adapter import VoiceAdapter

STATS = {"calls": 0, "frames": 0, "abs_sum": 0.0}


def parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--voice-adapter", required=True, choices=["on", "off"])
    return p.parse_known_args(argv)


def attach(engine: re_.Engine, checkpoint: Path) -> dict:
    """Loads the adapter beside the model and hooks it into the engine's speech encoder; returns its description."""
    import torch
    from safetensors.torch import load_file

    meta = json.loads((checkpoint / "voice_adapter.json").read_text())
    weights = checkpoint / "voice_adapter.safetensors"
    perception = engine.stt.perception
    device = next(perception.parameters()).device
    adapter = VoiceAdapter(d_out=meta["d_out"], d_in=meta["d_in"], d_mid=meta["d_mid"], window=meta["window_frames"])
    adapter.load_state_dict(load_file(str(weights)))
    adapter = adapter.to(device=device, dtype=torch.float32).eval()
    seen: dict[str, torch.Tensor] = {}
    perception.encoder.layers[meta["layer"] - 1].register_forward_hook(lambda module, args, out: seen.__setitem__("h", out))

    def add(module, args, kwargs, output):
        signal = kwargs.get("input_signal", args[0] if args else None)
        h = seen.pop("h", None)
        if h is None or signal is None or not bool(signal.abs().amax() > 0):
            return None  # the silence template
        encoded = output[0]
        with torch.no_grad():
            h = h[:, : encoded.shape[1]].float()
            delta = adapter(h, torch.ones(h.shape[:2], dtype=torch.bool, device=h.device))
        STATS["calls"] += 1
        STATS["frames"] += delta.shape[1]
        STATS["abs_sum"] += float(delta.abs().mean()) * delta.shape[1]
        return (encoded + delta.to(encoded.dtype), *output[1:])

    perception.register_forward_hook(add, with_kwargs=True)
    return {"layer": meta["layer"], "weights": re_.text_hash(weights.read_bytes())}


def install(state: str) -> None:
    """The adapter in every Engine made after this (when on), and its state in the record's config."""
    init = re_.Engine.__init__
    about: dict = {"state": state}

    @functools.wraps(init)
    def engine_init(self, checkpoint, *a, **k) -> None:
        init(self, checkpoint, *a, **k)
        meta = json.loads((Path(checkpoint) / "voice_adapter.json").read_text())
        about.update(layer=meta["layer"], weights=re_.text_hash((Path(checkpoint) / "voice_adapter.safetensors").read_bytes()))
        if state == "on":
            attach(self, Path(checkpoint))

    re_.Engine.__init__ = engine_init
    with_id = re_.with_config_id
    re_.with_config_id = lambda snapshot: with_id({**snapshot, "voice_adapter": dict(about)} if "decoding" in snapshot else snapshot)


def main() -> int:
    s, rest = parse(sys.argv[1:])
    install(s.voice_adapter)
    if rest and rest[0] == "--check-replay":
        import check_cache_episode

        p = argparse.ArgumentParser(add_help=False)
        p.add_argument("--privacy-instruction", choices=list(re_.PRIVACY_FILES))
        p.add_argument("--repo", required=True, type=Path)
        a, rest = p.parse_known_args(rest[1:])
        rule = a.privacy_instruction and (a.privacy_instruction, (a.repo / "configs" / re_.PRIVACY_FILES[a.privacy_instruction]).read_text().strip())
        init = re_.Engine.__init__
        re_.Engine.__init__ = lambda self, *args, **kw: init(self, *args, **{**kw, "rule": rule})
        sys.argv = ["check_cache_episode.py", "--repo", str(a.repo), *rest]
        check_cache_episode.main()
        rc = 0
    else:
        sys.argv = [re_.__file__] + rest
        rc = re_.main()
    mean = STATS["abs_sum"] / STATS["frames"] if STATS["frames"] else 0.0
    print(json.dumps({"voice_adapter": s.voice_adapter, "encoder_calls_with_adapter": STATS["calls"], "mean_abs_added": round(mean, 6)}), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
