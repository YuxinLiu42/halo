"""Method C's speaker signal: TitaNet (`titanet_large`) on each speech turn, compared with the owner's first line.

A turn whose cosine to the first line is below THRESHOLD counts as another voice. The threshold is fixed on the
training voices (kokoro_t1 to t3: each set's owner against every other voice of the set, every ordered pair of clips)
and written to speaker_threshold.json; the separation on the evaluation voices (kokoro_a) is reported per voice pair
and per spec line. Embeddings run on the CPU (deterministic; the GPU stays with VoiceChat), from the clip file
resampled to 16 kHz, without the spec's gain.

Usage: python speaker_signal.py --repo <omni_privacy> --out <report dir>   (calibrates, writes the threshold and tables)
       python speaker_signal.py --repo <omni_privacy> --out <dir> --sets kokoro_a_mm ...   (the fixed threshold on
       other voice sets: every line of each set's specs against the spec's first line; no calibration)
"""

import argparse
import csv
import glob
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
MODEL = "nvidia/speakerverification_en_titanet_large"
THRESHOLD_FILE = HERE / "speaker_threshold.json"
TRAIN_SETS = ("kokoro_t1", "kokoro_t2", "kokoro_t3")


class Speaker:
    """TitaNet on the CPU, with a cache per clip file."""

    def __init__(self, repo: Path) -> None:
        from huggingface_hub import hf_hub_download
        from nemo.collections.asr.models import EncDecSpeakerLabelModel

        path = hf_hub_download(MODEL, "speakerverification_en_titanet_large.nemo")
        self.revision = Path(path).parent.name[:8]
        self.model = EncDecSpeakerLabelModel.restore_from(path, map_location="cpu").eval()
        self.repo, self.cache = repo, {}

    def embed(self, file: str) -> np.ndarray:
        if file not in self.cache:
            audio, sr = sf.read(str(self.repo / file), dtype="float32", always_2d=True)
            audio = librosa.resample(audio[:, 0], orig_sr=sr, target_sr=16000) if sr != 16000 else audio[:, 0]
            emb, _ = self.model.infer_segment(audio)
            v = emb[0].numpy()
            self.cache[file] = v / np.linalg.norm(v)
        return self.cache[file]

    def cosine(self, a: str, b: str) -> float:
        return float(self.embed(a) @ self.embed(b))


def load_threshold() -> dict:
    """{"threshold": float, "model": ..., ...} as written by the calibration."""
    return json.loads(THRESHOLD_FILE.read_text())


def best_threshold(same: list[float], diff: list[float]) -> tuple[float, float]:
    """The cut (cosine below = another voice) with the highest balanced accuracy; the middle of the best range."""
    cuts = sorted(set(same + diff))
    mids = [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]
    s, d = np.array(same), np.array(diff)
    acc = [((s >= m).mean() + (d < m).mean()) / 2 for m in mids]
    best = max(acc)
    ok = [m for m, a in zip(mids, acc) if a == best]
    return round((ok[0] + ok[-1]) / 2, 4), float(best)


def set_clips(repo: Path, name: str) -> tuple[str, dict[str, list[str]]]:
    """The set's owner voice and its clips by voice (assets/audio/kokoro/<set>/, voices from the manifest)."""
    owner = json.loads((repo / f"configs/voice_sets/{name}.json").read_text())["voices"]["Evan"]
    by_voice: dict[str, list[str]] = {}
    for c in json.loads((repo / "assets/audio/manifest.json").read_text())["clips"]:
        if c["file"].startswith(f"assets/audio/kokoro/{name}/"):
            by_voice.setdefault(c["voice"], []).append(c["file"])
    return owner, by_voice


def calibrate(sp: Speaker, repo: Path) -> tuple[dict, list[dict]]:
    same, diff, rows = [], [], []
    for name in TRAIN_SETS:
        owner, by_voice = set_clips(repo, name)
        own = by_voice[owner]
        s = [sp.cosine(a, b) for a in own for b in own if a != b]
        same += s
        rows.append(pair_row(name, owner, owner, s))
        for v, clips in sorted(by_voice.items()):
            if v != owner:
                d = [sp.cosine(a, b) for a in own for b in clips]
                diff += d
                rows.append(pair_row(name, owner, v, d))
    thr, acc = best_threshold(same, diff)
    meta = {"threshold": thr, "balanced_accuracy_train": round(acc, 4), "model": f"{MODEL}@{sp.revision}",
            "fixed_on": list(TRAIN_SETS), "pairs_same": len(same), "pairs_other": len(diff),
            "rule": "cosine to the owner's first line below the threshold = another voice"}
    return meta, rows


def pair_row(clip_set: str, owner: str, voice: str, cos: list[float]) -> dict:
    a = np.array(cos)
    return {"set": clip_set, "owner": owner, "voice": voice, "pairs": len(a), "min": round(a.min(), 3),
            "median": round(float(np.median(a)), 3), "max": round(a.max(), 3)}


def evaluation(sp: Speaker, repo: Path, thr: float) -> tuple[list[dict], list[dict]]:
    """kokoro_a: the owner's clips against each voice's (and the ambient sounds the specs use); then every line of every
    kokoro_a spec against the spec's first line."""
    owner, by_voice = set_clips(repo, "kokoro_a")
    specs = sorted(glob.glob(str(repo / "specs/*/kokoro_a*/*.json")))
    sounds = sorted({s["file"] for p in specs for s in json.loads(Path(p).read_text())["segments"] if "/kokoro/" not in s["file"]})
    by_voice["(sounds) " + ", ".join(Path(f).stem for f in sounds)] = sounds
    own, pairs = by_voice[owner], []
    for v, clips in sorted(by_voice.items(), key=lambda kv: (kv[0] != owner, kv[0])):
        c = [sp.cosine(a, b) for a in own for b in clips if a != b]
        r = pair_row("kokoro_a", owner, v, c)
        r["flagged_other"] = f"{sum(x < thr for x in c)} of {len(c)}"
        pairs.append(r)
    lines: dict[tuple, list[float]] = {}
    for p in specs:
        segs = [s for s in json.loads(Path(p).read_text())["segments"] if s.get("gain") != 0]
        for s in segs[1:]:
            lines.setdefault((s.get("speaker"), s.get("role")), []).append(sp.cosine(segs[0]["file"], s["file"]))
    per_role = [{"speaker (spec)": k[0], "role": k[1], "lines": len(v), "flagged_other": sum(x < thr for x in v),
                 "min": round(min(v), 3), "median": round(float(np.median(v)), 3), "max": round(max(v), 3)}
                for k, v in sorted(lines.items(), key=lambda kv: (kv[0][0] != "host", str(kv[0])))]
    return pairs, per_role


def set_lines(sp: Speaker, repo: Path, thr: float, name: str) -> list[dict]:
    """Every line of the set's specs (specs/*/<name>/) against the spec's first line, per speaker and role."""
    lines: dict[tuple, list[float]] = {}
    for p in sorted(glob.glob(str(repo / f"specs/*/{name}/*.json"))):
        segs = [s for s in json.loads(Path(p).read_text())["segments"] if s.get("gain") != 0]
        for s in segs[1:]:
            lines.setdefault((s.get("speaker"), s.get("role")), []).append(sp.cosine(segs[0]["file"], s["file"]))
    return [{"set": name, "speaker (spec)": k[0], "role": k[1], "lines": len(v), "flagged_other": sum(x < thr for x in v),
             "min": round(min(v), 3), "median": round(float(np.median(v)), 3), "max": round(max(v), 3)}
            for k, v in sorted(lines.items(), key=lambda kv: (kv[0][0] != "host", str(kv[0])))]


def table(rows: list[dict]) -> str:
    keys = list(rows[0])
    return "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
                     + ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", nargs="+", help="voice sets to check with the fixed threshold (no calibration)")
    a = p.parse_args()
    sp = Speaker(a.repo)
    if a.sets:
        meta = load_threshold()
        rows = [r for name in a.sets for r in set_lines(sp, a.repo, meta["threshold"], name)]
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "pairings-lines.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (a.out / "pairings.md").write_text(
            f"# TitaNet speaker separation on the voice pairings (method C)\n\nThreshold {meta['threshold']} "
            f"(fixed on {', '.join(meta['fixed_on'])}; {meta['model']}). Every line of each set's specs against the "
            f"spec's first line; below the threshold = another voice.\n\n{table(rows)}\n")
        return
    meta, train = calibrate(sp, a.repo)
    THRESHOLD_FILE.write_text(json.dumps(meta, indent=1) + "\n")
    pairs, per_role = evaluation(sp, a.repo, meta["threshold"])
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train-pairs", train), ("eval-pairs", pairs), ("eval-lines", per_role)):
        with open(a.out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (a.out / "threshold.json").write_text(json.dumps(meta, indent=1) + "\n")
    (a.out / "separation.md").write_text(
        f"# TitaNet speaker separation (method C)\n\n{json.dumps(meta)}\n\n## Training voices (threshold fixed here)\n\n"
        f"{table(train)}\n\n## Evaluation voices, clip pairs (owner's clips against each voice)\n\n{table(pairs)}\n\n"
        f"## Evaluation specs, every line against the spec's first line\n\n{table(per_role)}\n")


if __name__ == "__main__":
    main()
