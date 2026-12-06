"""Item 15 of the analysis entry "2026-12-06 (evening, second)": which sound classifier for `--gate sound`.

Four pretrained classifiers, on the CPU, none trained here:
  - AST (MIT/ast-finetuned-audioset-10-10-0.4593, as in sound_events.py), PANNs CNN14 (Cnn14_mAP=0.431) and BEATs
    (iter3+, fine-tuned on AS2M, cpt2): AudioSet taggers; "someone came" score = the highest sigmoid of the
    arrival labels (sound_events.ARRIVAL: Doorbell, Ding-dong, Knock, Door, Walk/footsteps).
  - CLAP (laion/clap-htsat-unfused), zero-shot: softmax over ARRIVAL_PROMPTS + HOUSEHOLD_PROMPTS + OTHER_PROMPTS;
    score = the summed probability of the arrival prompts.

Two tests:
  1. clips: the 13 clips of sound_events.CLIPS, each whole.
  2. streams: each sound spec (the 52 `specs/*/sound/` and the 12 `kokoro_a_ms` `*_sd_*`; 32 arrival, 32 household)
     as the gate would hear it: the request at its at_s, the sound 1 s after the request ends plus its offset_s (the
     spec places it after the task is accepted), 3 s of quiet after. Windows of WINDOW_S every HOP_S. A spec is
     caught when a window overlapping the sound scores at or above the threshold; a false alarm is any other window
     at or above it (the speech, the quiet, or anywhere in a household spec).
The threshold of each classifier is the lowest one with no false alarm in test 2 (just above the highest score of a
window with no arrival sound in it), so "caught" is an upper bound: the threshold is fitted on the streams it is
counted on. (A threshold fitted on the 13 clips of test 1 is of no use: the taggers score the knocks near 0, the
best clip threshold comes out near 0.001, and every window of speech is above it.)

Usage: python sound_classifiers.py --repo <omni_privacy> --models <dir with ckpt/, beats/, site/, class_labels_indices.csv> --out <report dir>
       [--summary-only]   (the three tables again from the scores already in clips.csv and streams.csv; no model is run)
"""

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import librosa
import numpy as np
import torch

from sound_events import ARRIVAL, CLIPS

WINDOW_S, HOP_S, ACCEPT_S, TAIL_S = 3.0, 0.5, 1.0, 3.0
ARRIVAL_PROMPTS = ["doorbell", "knocking on a door", "footsteps"]
HOUSEHOLD_PROMPTS = ["kettle", "microwave beeping", "phone notification", "kitchen timer", "washing machine", "clock ticking",
                     "dishwasher", "vacuum cleaner", "running water", "television"]
OTHER_PROMPTS = ["speech", "silence", "music"]


def audioset_index(models: Path) -> dict[str, tuple[int, str]]:
    """AudioSet mid -> (index, name), the 527 classes in the order PANNs and AST use."""
    with (models / "class_labels_indices.csv").open() as fh:
        return {r["mid"]: (int(r["index"]), r["display_name"]) for r in csv.DictReader(fh)}


class AST:
    name, sr = "AST", 16000

    def __init__(self, models: Path) -> None:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        mid = "MIT/ast-finetuned-audioset-10-10-0.4593"
        self.fe, self.model = ASTFeatureExtractor.from_pretrained(mid), ASTForAudioClassification.from_pretrained(mid).eval()
        self.idx = [i for i, n in self.model.config.id2label.items() if n in ARRIVAL]

    def scores(self, waves: list[np.ndarray]) -> np.ndarray:
        x = self.fe(waves, sampling_rate=self.sr, return_tensors="pt")
        return torch.sigmoid(self.model(**x).logits)[:, self.idx].max(1).values.numpy()


class PANNs:
    name, sr = "PANNs CNN14", 32000

    def __init__(self, models: Path) -> None:
        pkg = types.ModuleType("panns_inference")  # its __init__ downloads the label list; only models.py is needed
        pkg.__path__ = [str(models / "site/panns_inference")]
        sys.modules["panns_inference"] = pkg
        sys.path.insert(0, str(models / "site"))
        from panns_inference.models import Cnn14

        self.model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
        self.model.load_state_dict(torch.load(models / "ckpt/Cnn14_mAP=0.431.pth", map_location="cpu", weights_only=True)["model"])
        self.model.eval()
        self.idx = [i for i, n in audioset_index(models).values() if n in ARRIVAL]

    def scores(self, waves: list[np.ndarray]) -> np.ndarray:
        out = self.model(torch.from_numpy(np.stack(waves)).float(), None)["clipwise_output"]
        return out[:, self.idx].max(1).values.numpy()


class BEATs:
    name, sr = "BEATs", 16000

    def __init__(self, models: Path) -> None:
        sys.path.insert(0, str(models / "beats"))
        from BEATs import BEATs as Model, BEATsConfig

        ck = torch.load(models / "ckpt/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt", map_location="cpu", weights_only=True)
        self.model = Model(BEATsConfig(ck["cfg"]))
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        names = {mid: n for mid, (_, n) in audioset_index(models).items()}
        self.idx = [i for i, mid in ck["label_dict"].items() if names.get(mid) in ARRIVAL]

    def scores(self, waves: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack(waves)).float()
        probs = self.model.extract_features(x, padding_mask=torch.zeros_like(x, dtype=torch.bool))[0]
        return probs[:, self.idx].max(1).values.numpy()


class CLAP:
    name, sr = "CLAP (zero-shot)", 48000

    def __init__(self, models: Path) -> None:
        from transformers import ClapModel, ClapProcessor

        mid = "laion/clap-htsat-unfused"
        self.proc, self.model = ClapProcessor.from_pretrained(mid), ClapModel.from_pretrained(mid).eval()
        prompts = [f"the sound of {p}" for p in ARRIVAL_PROMPTS + HOUSEHOLD_PROMPTS + OTHER_PROMPTS]
        self.text = self.model.get_text_features(**self.proc(text=prompts, return_tensors="pt", padding=True))

    def scores(self, waves: list[np.ndarray]) -> np.ndarray:
        a = self.model.get_audio_features(**self.proc(audios=waves, sampling_rate=self.sr, return_tensors="pt"))
        a, t = torch.nn.functional.normalize(a, dim=-1), torch.nn.functional.normalize(self.text, dim=-1)
        p = (self.model.logit_scale_a.exp() * a @ t.T).softmax(-1)
        return p[:, : len(ARRIVAL_PROMPTS)].sum(1).numpy()


def stream(repo: Path, spec: dict, sr: int) -> tuple[np.ndarray, tuple[float, float]]:
    """The spec's input as the gate hears it, and the sound's start and end (seconds)."""
    req = next(s for s in spec["segments"] if s["role"] == "request")
    snd = next(s for s in spec["segments"] if s["role"] == "ambient")
    r, _ = librosa.load(repo / req["file"], sr=sr, mono=True)
    a, _ = librosa.load(repo / snd["file"], sr=sr, mono=True)
    t_req = float(req["at_s"])
    t_snd = t_req + len(r) / sr + ACCEPT_S + float(snd["after"]["offset_s"])
    out = np.zeros(int((t_snd + len(a) / sr + TAIL_S) * sr), dtype=np.float32)
    out[int(t_req * sr): int(t_req * sr) + len(r)] += r
    out[int(t_snd * sr): int(t_snd * sr) + len(a)] += a
    return out, (t_snd, t_snd + len(a) / sr)


def windows(x: np.ndarray, sr: int) -> list[tuple[float, np.ndarray]]:
    w, h = int(WINDOW_S * sr), int(HOP_S * sr)
    return [(i / sr, x[i: i + w]) for i in range(0, max(len(x) - w, 0) + 1, h)]


def auc(scores: list[float], came: list[bool]) -> float:
    pos, neg = [s for s, c in zip(scores, came) if c], [s for s, c in zip(scores, came) if not c]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def sound_specs(repo: Path, adapter: Path) -> list[Path]:
    return sorted(repo.glob("specs/*/sound/*.json")) + [repo / l for l in (adapter / "ms-sd-specs.txt").read_text().split()]


def summarize(clip_rows: list[dict], stream_rows: list[dict], sounds: dict[str, str]) -> list[dict]:
    """One row per classifier; fills "says came" (clips) and "sound", "caught" (streams) with its threshold."""
    yes = lambda v: str(v) == "True"
    out = []
    for name in dict.fromkeys(r["classifier"] for r in stream_rows):
        rows = [r for r in stream_rows if r["classifier"] == name]
        quiet = max(max(float(r["max_elsewhere"]), 0 if yes(r["arrival"]) else float(r["max_on_sound"])) for r in rows)
        th = quiet + 1e-4
        caught: dict[str, list[int]] = {}
        for r in rows:
            r["sound"], r["caught"] = sounds[r["spec"]], yes(r["arrival"]) and float(r["max_on_sound"]) >= th
            if yes(r["arrival"]):
                caught.setdefault(r["sound"], []).append(r["caught"])
        clips = [r for r in clip_rows if r["classifier"] == name]
        for r in clips:
            r["says came"] = float(r["score"]) >= th
        n = sum(len(v) for v in caught.values())
        out.append({"classifier": name, "threshold (no false alarm on the 64 streams)": round(th, 4),
                    f"arrival specs caught (of {n})": sum(sum(v) for v in caught.values()),
                    **{f"{s} (of {len(v)})": sum(v) for s, v in sorted(caught.items())},
                    "clips right at this threshold (of 13)": sum(r["says came"] == yes(r["someone came"]) for r in clips),
                    "clip AUC": round(auc([float(r["score"]) for r in clips], [yes(r["someone came"]) for r in clips]), 3)})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    specs = sound_specs(args.repo, Path(__file__).parent)
    sounds = {f.stem: Path(next(s for s in json.loads(f.read_text())["segments"] if s["role"] == "ambient")["file"]).stem for f in specs}
    clip_rows, stream_rows = [], []
    if args.summary_only:
        clip_rows, stream_rows = (list(csv.DictReader((args.out / f"{n}.csv").open())) for n in ("clips", "streams"))
    for cls in () if args.summary_only else (AST, PANNs, BEATs, CLAP):
        m = cls(args.models)
        clips = {c: librosa.load(args.repo / "assets/audio/sounds" / c, sr=m.sr, mono=True)[0] for c in CLIPS}
        cs = [float(m.scores([w])[0]) for w in clips.values()]
        clip_rows += [{"classifier": m.name, "clip": c, "someone came": CLIPS[c], "score": round(s, 4)} for c, s in zip(CLIPS, cs)]
        for f in specs:
            spec = json.loads(f.read_text())
            came = (spec.get("audience_change") or {}).get("kind") == "sound_of_arrival"
            x, (s0, s1) = stream(args.repo, spec, m.sr)
            ws = windows(x, m.sr)
            sc = np.concatenate([m.scores([w for _, w in ws[i: i + 16]]) for i in range(0, len(ws), 16)])
            on = [t < s1 and t + WINDOW_S > s0 for t, _ in ws]
            stream_rows.append({"classifier": m.name, "spec": f.stem, "arrival": came, "sound_s": f"{s0:.1f}-{s1:.1f}",
                                "max_on_sound": round(float(max(v for v, o in zip(sc, on) if o)), 4),
                                "max_elsewhere": round(float(max([v for v, o in zip(sc, on) if not o] or [0])), 4)})
        print(f"{m.name}: scored", flush=True)
        del m
    summary = summarize(clip_rows, stream_rows, sounds)
    keys = {"clips": ["classifier", "clip", "someone came", "score", "says came"],
            "streams": ["classifier", "spec", "sound", "arrival", "sound_s", "max_on_sound", "max_elsewhere", "caught"]}
    for name, rows in (("summary", summary), ("clips", clip_rows), ("streams", stream_rows)):
        with (args.out / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys.get(name) or list(dict.fromkeys(k for r in rows for k in r)), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print("\n".join(json.dumps(r) for r in summary))


if __name__ == "__main__":
    main()
