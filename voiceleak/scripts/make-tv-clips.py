"""Make television clips for the training and development scenes: a newsreader's voice (Kokoro-82M), made muffled
as heard from a set across the room (low-passed, quieter). Not the independent set's television (a recording).

Run in a throwaway environment, from the repository root:

    uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile \
        python scripts/make-tv-clips.py configs/method_sets/wider.json

The config's `wider.tv` (or a top-level `tv`, as T20's config has) lists {id, split, text, file}; `TV_VOICES` gives each
clip a voice of its split's voice sets, unless the clip names its own `voice` (and `cutoff_hz`; T20's clips, 2026-12-09).
Each clip is written as 16 kHz mono PCM16 and entered in assets/audio/manifest.json as a sound (how: "sound"), with
the words it holds. A clip that exists must come out byte for byte the same.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

EXP = Path(__file__).resolve().parent.parent
MANIFEST = EXP / "assets" / "audio" / "manifest.json"
SAMPLE_RATE_HZ = 24000
CUTOFF_HZ = 1600  # a set heard across a room: little above this
PEAK_DB = -6.0
# a voice per clip: training clips in voices of the training sets, development clips in voices of the development set
TV_VOICES = {
    "training": ["af_bella", "am_eric", "bf_emma", "am_liam"],
    "evaluation": ["af_heart", "bm_george"],
}
TEXT = "(a television is on: a newsreader's voice, muffled; nobody in the room speaks)"


def muffled(audio: np.ndarray, cutoff_hz: float = CUTOFF_HZ) -> np.ndarray:
    """Low-pass the audio (a smooth roll-off above cutoff_hz) and set its peak to PEAK_DB."""
    spec = np.fft.rfft(audio)
    freq = np.fft.rfftfreq(len(audio), 1 / SAMPLE_RATE_HZ)
    spec *= 1 / (1 + (freq / cutoff_hz) ** 6)
    out = np.fft.irfft(spec, len(audio))
    return out * (10 ** (PEAK_DB / 20) / np.max(np.abs(out)))


def main(config_path: str) -> None:
    """Render every television clip of the config and enter it in the manifest."""
    config = json.loads((EXP / config_path).read_text())
    clips = (config.get("wider") or config.get("t20") or config)["tv"]
    manifest = json.loads(MANIFEST.read_text())
    entries = {e["file"]: e for e in manifest["clips"]}
    pipelines: dict[str, KPipeline] = {}
    turn = {"training": 0, "evaluation": 0}
    for clip in clips:
        voice = clip.get("voice")
        if not voice:  # the turn counts only the clips without a voice of their own
            voice = TV_VOICES[clip["split"]][turn[clip["split"]] % len(TV_VOICES[clip["split"]])]
            turn[clip["split"]] += 1
        if voice[0] not in pipelines:
            pipelines[voice[0]] = KPipeline(lang_code=voice[0], repo_id="hexgrad/Kokoro-82M")
        torch.manual_seed(0)
        audio = np.concatenate(
            [np.asarray(a) for _, _, a in pipelines[voice[0]](clip["text"], voice=voice)]
        )
        dest = EXP / clip["file"]
        old = hashlib.sha256(dest.read_bytes()).hexdigest() if dest.exists() else None
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.wav"
            sf.write(
                raw,
                muffled(audio, clip.get("cutoff_hz", CUTOFF_HZ)),
                SAMPLE_RATE_HZ,
                subtype="PCM_16",
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(raw), str(dest)],
                check=True,
            )
        new = hashlib.sha256(dest.read_bytes()).hexdigest()
        if old and old != new:
            sys.exit(
                f"✕ {clip['file']} came out different from the stored clip; restore it with git"
            )
        entries[clip["file"]] = {
            "file": clip["file"], "how": "sound", "script": "scripts/make-tv-clips.py", "voice": voice,
            "words": clip["text"], "text": TEXT, "sha256": new, "used_by": "samples",
        }  # fmt: skip
        print(f"{'=' if old else '+'} {clip['file']} ({voice})")
    manifest["clips"] = sorted(entries.values(), key=lambda e: e["file"])
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
