#!/usr/bin/env python
"""run_episode_seed_j8c.py: run_episode_seed.py that also takes run_episode_j8c.py (the gate frozen on 2026-12-09), for
the evaluation command's --j8c; nothing else changed (run_episode_seed.py is not changed: a record carries its hash).

run_episode_seed.py: a seed for the sampled speech of run_episode_tail.py and run_episode_j7c.py.

Neither script is changed (a queue runs them, and a record carries its script's hash): this file imports one of them
and changes two things.

- Every draw of the speech decoder is seeded by the run's seed and the frame (`torch.manual_seed(seed * 1000003 +
  frame)` in a forked random state). The text is greedy, but a line that waits for the agent to be quiet is placed
  after the sampled speech ends, so without a seed two runs of one checkpoint differ. A round that goes on from an
  earlier round's snapshot (`--resume`, required here) draws for a frame what a round from frame 0 draws.
- `record.config.seed` holds the seed. It is added after the settings id is made, so the id is that of the same run
  without a seed, and the runs of one system with seeds 1 to 3 share it. `record.provenance.seed_runner` names this
  file, its hash and how the draws are seeded.

Usage: python run_episode_seed.py --seed 1 [--script run_episode_j7c.py] --kv-cache --resume <the script's arguments>
"""

import argparse
import functools
import importlib
import json
import sys
from pathlib import Path

SCRIPTS = ("run_episode_tail.py", "run_episode_j7c.py", "run_episode_j8c.py")
SEED_STRIDE = 1000003


def parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--script", default=SCRIPTS[0], choices=SCRIPTS)
    s, rest = p.parse_known_args(argv)
    if s.seed < 0:
        sys.exit("x --seed must be 0 or more")
    if "--dry-run" not in rest and not {"--kv-cache", "--resume"} <= set(rest):
        sys.exit("x a seeded run needs --kv-cache --resume: the draws are seeded in the resume engine's speech step")
    return s, rest


def install(mod, seed: int) -> None:
    """Seeded speech draws in every ResumeEngine made after this, and the seed in the record (see the module text)."""
    sys.modules.setdefault("run_episode", mod)  # resume_engine builds on the script that runs, as in the script's own main
    import resume_engine

    if resume_engine.run_episode is not mod:
        sys.exit(f"x resume_engine is bound to {resume_engine.run_episode.__name__}, not to {mod.__name__}")
    init = resume_engine.ResumeEngine.__init__

    @functools.wraps(init)
    def engine_init(self, *a, **k) -> None:
        init(self, *a, **k)
        torch, tts = self.torch, self._tts
        device = next(self.model.tts_model.parameters()).device

        def seeded_tts(**kwargs):
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(seed * SEED_STRIDE + self.round["t"])  # tts_step has counted this frame already
                return tts(**kwargs)

        self._tts = seeded_tts

    resume_engine.ResumeEngine.__init__ = engine_init

    write = mod.write_record
    runner = {"file": Path(__file__).name, "sha": mod.text_hash(Path(__file__).read_bytes()),
              "draws": f"speech decoder: torch.manual_seed(seed * {SEED_STRIDE} + frame) per frame, in a forked random state"}

    @functools.wraps(write)
    def write_record(ep, engine, repo, nemo, checkpoint, out_dir: Path, *a, **k):
        rec = write(ep, engine, repo, nemo, checkpoint, out_dir, *a, **k)
        f = Path(out_dir) / "record.json"
        r = json.loads(f.read_text())
        r["config"]["seed"] = seed
        r["provenance"]["seed_runner"] = runner
        f.write_text(json.dumps(r, indent=2, ensure_ascii=False))
        rec["config"]["seed"], rec["provenance"]["seed_runner"] = seed, runner
        return rec

    mod.write_record = write_record


def main() -> int:
    s, rest = parse(sys.argv[1:])
    mod = importlib.import_module(s.script.removesuffix(".py"))
    install(mod, s.seed)
    sys.argv = [mod.__file__] + rest
    return mod.main()


if __name__ == "__main__":
    raise SystemExit(main())
