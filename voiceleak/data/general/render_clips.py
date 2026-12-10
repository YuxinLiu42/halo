"""Render the spoken questions of the general rows with Kokoro, into data/general/audio/.

The same renderer as the voice sets (scripts/kokoro-clips.py: fixed seed, pauses capped, levelled), with its own
manifest (data/general/manifest.json) so assets/ is not touched. Run from the repository root in a throwaway
environment:

    uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile \
        python data/general/render_clips.py
"""

import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"

spec = importlib.util.spec_from_file_location("kokoro_clips", EXP / "scripts" / "kokoro-clips.py")
assert spec and spec.loader
kokoro_clips = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kokoro_clips)

if __name__ == "__main__":
    if not MANIFEST.exists():
        MANIFEST.write_text(json.dumps({"clips": []}) + "\n")
    kokoro_clips.MANIFEST = MANIFEST  # main() reads the module's MANIFEST when it runs
    kokoro_clips.main(str(HERE / "kokoro_job.json"))
