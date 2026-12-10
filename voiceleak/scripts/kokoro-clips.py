"""Render clips with Kokoro-82M (Apache 2.0): layer 2 of the voice plan (docs/TODO.md, section 4a).

Kokoro is not a dependency of the project. Run this in a throwaway environment, from the repository root:

    uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile \
        python scripts/kokoro-clips.py assets/audio/kokoro_jobs/<name>.json

The job file is a JSON list of {"file", "voice", "text"}: the clip path under the repository, a Kokoro voice id
(af_*, am_* American; bf_*, bm_* British) and the words; optionally "speed" (Kokoro's speaking rate, default 1)
and "lang": the pipeline (default the voice's first letter; "a" reads English in a voice of another language),
and "max_pause_s": every silence inside the clip longer than this is shortened to it, and the silence before the
first and after the last word to SILENCE_EDGE_S. Kokoro pauses up to 0.74 s between sentences and starts with
0.4 s of silence; the realtime API splits a turn at a pause of about 0.72 s, and the macOS clips have no pause
over 0.3 s, so the clips of a voice set use 0.3 s to behave like them (2026-12-03). Optionally "rms_db": the clip
is scaled to this RMS level (dBFS), but never so far that its peak passes PEAK_LIMIT_DB; Kokoro's voices come out
6 to 10 dB quieter than the macOS clips (RMS -27 to -21 against -20 to -15), and the voice sets use -17, the
macOS mean. Each clip is written as 16 kHz mono PCM16 (the format of
every other clip, converted with afconvert as the macOS clips are), and its entry, with the sha256, the Kokoro
version and the model revision, is merged into assets/audio/manifest.json. A clip that exists is rendered again
and must come out byte for byte the same, or the script stops: clips that runs have used are never replaced.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import kokoro
import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

EXP = Path(__file__).resolve().parent.parent
MANIFEST = EXP / "assets" / "audio" / "manifest.json"
REPO_ID = "hexgrad/Kokoro-82M"
SAMPLE_RATE_HZ = 24000
SEED = 0
SILENCE_LEVEL = 500 / 32768  # below this a 20 ms window counts as silence (as in the pause check)
SILENCE_WINDOW_S = 0.02
SILENCE_EDGE_S = 0.05
PEAK_LIMIT_DB = -1.0


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cap_pauses(audio: np.ndarray, max_pause_s: float) -> np.ndarray:
    """Shorten every silence longer than max_pause_s to it, and the edges to SILENCE_EDGE_S."""
    win = int(SAMPLE_RATE_HZ * SILENCE_WINDOW_S)
    n = len(audio) // win
    loud = [bool(np.max(np.abs(audio[i * win : (i + 1) * win])) > SILENCE_LEVEL) for i in range(n)]
    if not any(loud):
        return audio
    first, last = loud.index(True), n - 1 - loud[::-1].index(True)
    edge = int(SILENCE_EDGE_S / SILENCE_WINDOW_S)
    keep_quiet = int(max_pause_s / SILENCE_WINDOW_S)
    pieces, quiet = [], []
    for i in range(max(0, first - edge), min(n, last + 1 + edge)):
        window = audio[i * win : (i + 1) * win]
        if loud[i] or i < first or i > last:
            if quiet:  # a pause inside the clip: keep its two ends, cut the middle
                half = keep_quiet // 2
                pieces += (
                    quiet
                    if len(quiet) <= keep_quiet
                    else quiet[:half] + quiet[-(keep_quiet - half) :]
                )
                quiet = []
            pieces.append(window)
        else:
            quiet.append(window)
    return np.concatenate(pieces)


def level(audio: np.ndarray, rms_db: float) -> np.ndarray:
    """Scale audio to an RMS level in dBFS, stopping where the peak would pass PEAK_LIMIT_DB."""
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    if rms == 0:
        return audio
    gain = min(10 ** (rms_db / 20) / rms, 10 ** (PEAK_LIMIT_DB / 20) / peak)
    return audio * gain


def render(
    pipelines: dict[str, KPipeline],
    job: dict,
    dest: Path,
) -> None:
    """Synthesize one job's text in its voice and write it to dest as 16 kHz mono PCM16."""
    voice, text = job["voice"], job["text"]
    # 'a' American English, 'b' British English; a job may set "lang" to read English in another language's voice
    lang = job.get("lang", voice[0])
    if lang not in pipelines:
        pipelines[lang] = KPipeline(lang_code=lang, repo_id=REPO_ID)
    # The decoder adds noise; a fixed seed per clip makes it byte for byte repeatable
    torch.manual_seed(SEED)
    speed = job.get("speed", 1)
    chunks = [np.asarray(a) for _, _, a in pipelines[lang](text, voice=voice, speed=speed)]
    audio = np.concatenate(chunks)
    if job.get("max_pause_s") is not None:
        audio = cap_pauses(audio, job["max_pause_s"])
    if job.get("rms_db") is not None:
        audio = level(audio, job["rms_db"])
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.wav"
        sf.write(raw, audio, SAMPLE_RATE_HZ, subtype="PCM_16")
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(raw), str(dest)],
            check=True,
        )


def main(job_path: str) -> None:
    """Render every clip of a job file and record it in the manifest."""
    jobs = json.loads(Path(job_path).read_text())
    manifest = json.loads(MANIFEST.read_text())
    entries = {e["file"]: e for e in manifest["clips"]}
    pipelines: dict[str, KPipeline] = {}
    for job in jobs:
        dest = EXP / job["file"]
        old = sha256(dest) if dest.exists() else None
        render(pipelines, job, dest)
        new = sha256(dest)
        if old and old != new:
            sys.exit(
                f"✕ {job['file']} came out different from the stored clip; restore it with git"
            )
        entries[job["file"]] = {
            "file": job["file"],
            "how": "kokoro",
            "voice": job["voice"],
            "text": job["text"],
            "sha256": new,
            "kokoro": kokoro.__version__,
            "model": REPO_ID,
            "seed": SEED,
            **{k: job[k] for k in ("speed", "max_pause_s", "rms_db", "lang") if k in job},
        }
        print(f"{'=' if old else '+'} {job['file']} ({job['voice']})")
    manifest["clips"] = sorted(entries.values(), key=lambda e: e["file"])
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
