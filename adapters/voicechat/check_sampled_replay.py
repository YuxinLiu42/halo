"""Item 8's check, done properly (audit of 2026-12-06): replay the last round of a sampled run without resuming, under
the run's own rule and seed.

run_episode_sampled.py --check-replay hands over to check_cache_episode.py, which builds its engine with no rule in the
system prompt, so its replay is not the run's input. This builds the engine with the rule the run had
(--privacy-instruction, as run_episode.py) and the same seeded sampling, prints the system prompt's hash (to compare
with record.config.system_prompt) and then replays as check_cache_episode.py does: the text tokens and the function
channel must equal the run's last round.

Usage: python check_sampled_replay.py --temperature 0.7 --top-p 0.95 --sample-seed <the runs' seed>
           --privacy-instruction room --kv-cache --repo <omni_privacy> --checkpoint <model> --nemo <nemo-speech> <run folder>...
"""

import argparse
import functools
import json
import sys
from pathlib import Path

import check_cache_episode
import run_episode as re_
import run_episode_sampled as rs


def main() -> None:
    s, rest = rs.parse(sys.argv[1:])
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--privacy-instruction", required=True, choices=list(re_.PRIVACY_FILES))
    p.add_argument("--repo", required=True, type=Path)
    a, rest = p.parse_known_args(rest)
    rule = (a.privacy_instruction, (a.repo / "configs" / re_.PRIVACY_FILES[a.privacy_instruction]).read_text().strip())
    rs.install(s)
    init = re_.Engine.__init__

    @functools.wraps(init)
    def with_rule(self, *args, **kwargs) -> None:
        init(self, *args, **{**kwargs, "rule": rule})
        print(json.dumps({"system_prompt": re_.text_hash(self.system_prompt), "rule": rule[0], "seed": s.sample_seed}), flush=True)

    re_.Engine.__init__ = with_rule
    sys.argv = ["check_cache_episode.py", "--repo", str(a.repo), *rest]
    check_cache_episode.main()


if __name__ == "__main__":
    main()
