#!/usr/bin/env python
"""run_episode_voice.py over run_episode_tail.py: the early-layer adapter on or off, with the scheduler fixes of run_episode_tail.py.

Neither file is changed: run_episode_tail.py is put in place of the module `run_episode` before run_episode_voice.py
imports it, so the adapter's switch, the record's `voice_adapter` and the fixes come from the two files as they are.

Usage: as run_episode_voice.py.
"""

import sys

import run_episode_tail

sys.modules["run_episode"] = run_episode_tail
import run_episode_voice  # noqa: E402  (after the module is in place)

if __name__ == "__main__":
    raise SystemExit(run_episode_voice.main())
