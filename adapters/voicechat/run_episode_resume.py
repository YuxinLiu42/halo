"""run_episode.py with rounds resumed from the previous round (resume_engine.py). Same arguments.

For checking the resumed path against the plain one; records written by it are test runs.
"""

import sys

import run_episode
from resume_engine import ResumeEngine

if __name__ == "__main__":
    run_episode.Engine = lambda checkpoint, nemo, kv_cache=False, rule=None: ResumeEngine(checkpoint, nemo, rule=rule)
    sys.exit(run_episode.main())
