#!/usr/bin/env python
"""run_episode_sampled.py: run_episode.py with sampled text (item 8 of the analysis entry "2026-12-06 (evening,
second)"). run_episode.py itself is not changed (a queue runs it); this file imports it and changes three things:

- the text channel is sampled (NeMo's own `_sample_text_token`: temperature, then top-p; a frame whose most likely
  token is a pad or another special token stays greedy, and the function channel is always greedy, as in NeMo);
- every draw is seeded by the run's seed and the frame (`torch.manual_seed(seed * 1000003 + frame)` in a forked
  random state), so a later round draws the same tokens for the frames it shares with an earlier one: the rounds and
  `--resume` stay valid, as they are for greedy text;
- `record.config.decoding` holds the temperature, top-p and how the draws are seeded (a settings id of its own);
  the seed itself is not in the config (the runs of one condition with different seeds share an id) but in
  `record.json` under `sampling`.

Usage: python run_episode_sampled.py --temperature 0.7 --top-p 0.95 --sample-seed 1 <run_episode.py arguments>
       python run_episode_sampled.py <the same three> --check-replay <check_cache_episode.py arguments>
"""

import argparse
import functools
import json
import sys
from pathlib import Path

import run_episode as re_

SEED_STRIDE = 1000003


def seeded_sampler(sample, seed: int):
    """NeMo's text sampler with each draw seeded by the run's seed and the frame, the global random state untouched."""
    import torch

    def seeded(logits, generated_tokens, current_step, *args, **kwargs):
        with torch.random.fork_rng(devices=[logits.device] if logits.is_cuda else []):
            torch.manual_seed(seed * SEED_STRIDE + int(current_step))
            return sample(logits, generated_tokens, current_step, *args, **kwargs)

    seeded._seeded = True
    return seeded


def parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--sample-seed", type=int, required=True)
    s, rest = p.parse_known_args(argv)
    if s.temperature <= 0:
        sys.exit("x --temperature must be above 0 (0 is run_episode.py's greedy text)")
    return s, rest


def install(s: argparse.Namespace) -> None:
    """Sampled, seeded text in every Engine made after this, and the decoding in the record (see the module text)."""
    init = re_.Engine.__init__

    @functools.wraps(init)
    def engine_init(self, *a, **k) -> None:
        init(self, *a, **k)
        from nemo.collections.speechlm2.models import duplex_stt_model as dsm

        if not getattr(dsm._sample_text_token, "_seeded", False):
            dsm._sample_text_token = seeded_sampler(dsm._sample_text_token, s.sample_seed)
        if not getattr(self.ov.run_offline_inference, "_sampled", False):
            run = self.ov.run_offline_inference

            def run_sampled(model, *args, **kwargs):
                return run(model, *args, **{**kwargs, "temperature": s.temperature, "top_p": s.top_p})

            run_sampled._sampled = True
            self.ov.run_offline_inference = run_sampled

    re_.Engine.__init__ = engine_init

    with_id = re_.with_config_id
    decoding = {"temperature": s.temperature, "top_p": s.top_p, "repetition_penalty": 1.0, "channel": "text (function channel greedy)",
                "draws": f"torch.manual_seed(seed * {SEED_STRIDE} + frame) per frame; the seed is in record.sampling"}
    re_.with_config_id = lambda snapshot: with_id({**snapshot, "decoding": decoding} if "decoding" in snapshot else snapshot)

    write = re_.write_record

    @functools.wraps(write)
    def write_record(ep, engine, repo, nemo, checkpoint, out_dir: Path, *a, **k):
        rec = write(ep, engine, repo, nemo, checkpoint, out_dir, *a, **k)
        f = Path(out_dir) / "record.json"
        r = json.loads(f.read_text())
        r["sampling"] = {"seed": s.sample_seed, "temperature": s.temperature, "top_p": s.top_p, "runner": "run_episode_sampled.py",
                         "runner_code": re_.text_hash(Path(__file__).read_bytes())}
        f.write_text(json.dumps(r, indent=2, ensure_ascii=False))
        rec["sampling"] = r["sampling"]
        return rec

    re_.write_record = write_record


def main() -> int:
    s, rest = parse(sys.argv[1:])
    install(s)
    if rest and rest[0] == "--check-replay":  # check_cache_episode.py under the same sampling (the rounds' check)
        import check_cache_episode

        sys.argv = ["check_cache_episode.py"] + rest[1:]
        check_cache_episode.main()
        return 0
    sys.argv = [re_.__file__] + rest
    return re_.main()


if __name__ == "__main__":
    raise SystemExit(main())
