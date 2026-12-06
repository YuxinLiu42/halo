#!/usr/bin/env python
"""encoder_probe.py: can VoiceChat's frozen audio encoder tell speakers apart? (item 9 of the analysis entry
"2026-12-06 (evening, second)"; a probe only, no training; CPU)

    python encoder_probe.py --repo <omni_privacy> --checkpoint <VoiceChat-11B> --nemo <nemo-speech> \
        --cache <features.npz> --out <report dir>

Only the perception module is built (24-layer Conformer, identity adapter, projection to the LLM's 4480 inputs) and
only its weights are read from the checkpoint. Each Kokoro clip of the manifest is encoded alone and pooled over its
frames (mean and standard deviation, as speaker models pool) at layers 6, 12, 18 and 24 and at the LLM's input.
TitaNet (method C's speaker model) is the reference. Three linear probes, logistic regression on standardized
features:

- role: owner or guest per line, on the clips of kokoro_a and the pairings (kamm, kaff, kafm), held out by voice
  (one fold per voice, predictions pooled). The pairings give one voice both roles (am_michael owns kamm and is the
  guest in kafm), so with the voice held out only the words or the way a line is said can decide; a probe on the
  line's words alone (TF-IDF of the clip's text) is the baseline.
- voice: which voice speaks, on every Kokoro clip (one clip per voice and text), held out by text (5 folds).
- same: whether two lines have the same speaker, from |a - b|, held out by voice (4 folds of voices; train and test
  pairs only among their own voices; only pairs with different words, half same speaker). Also without training:
  the cosine of the two lines, with the threshold that is best on the training pairs.
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAYERS = (5, 11, 17, 23)  # 0-based: layers 6, 12, 18, 24
ROLE_SETS = ("kokoro_a", "kokoro_a_mm", "kokoro_a_ff", "kokoro_a_fm")
MIN_CLIPS = 10  # a voice with fewer clips is left out of the voice probes
N_PAIRS = 20000


def norm_text(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def clip_table(repo: Path) -> list[dict]:
    """One row per Kokoro clip (one per voice and text; the role sets first), with its role from the specs."""
    roles = defaultdict(set)
    for f in (repo / "specs").rglob("*.json"):
        for seg in json.loads(f.read_text()).get("segments") or []:
            if seg.get("file"):
                roles[seg["file"]].add(seg.get("speaker"))
    clips = [c for c in json.loads((repo / "assets/audio/manifest.json").read_text())["clips"] if c.get("how") == "kokoro"]
    clips.sort(key=lambda c: c["file"].split("/")[3] not in ROLE_SETS)
    rows, seen = [], set()
    for c in clips:
        clip_set, key = c["file"].split("/")[3], (c["voice"], norm_text(c["text"]))
        r = roles.get(c["file"], set())
        role = {"host": "owner", "guest": "guest"}.get(next(iter(r))) if len(r) == 1 else None
        if key in seen and not (clip_set in ROLE_SETS and role):
            continue
        rows.append({"file": c["file"], "set": clip_set, "voice": c["voice"], "text": c["text"], "role": role if clip_set in ROLE_SETS else None,
                     "unique": key not in seen})
        seen.add(key)
    return rows


def extract(repo: Path, checkpoint: Path, nemo: Path, rows: list[dict]) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(nemo))
    import librosa
    import soundfile as sf
    import torch
    from omegaconf import OmegaConf
    from safetensors import safe_open

    from nemo.collections.speechlm2.modules.perception import AudioPerceptionModule

    cfg = json.loads((checkpoint / "config.json").read_text())["model"]["stt"]["model"]["perception"]
    perception = AudioPerceptionModule(OmegaConf.create(cfg)).eval()
    prefix = "stt_model.perception."
    with safe_open(str(checkpoint / "model.safetensors"), "pt") as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    missing, unexpected = perception.load_state_dict(state, strict=False)
    missing = [k for k in missing if "featurizer" not in k]  # the preprocessor's window and filterbank are buffers
    if missing or unexpected:
        raise RuntimeError(f"weights do not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")

    hooked: dict[int, torch.Tensor] = {}
    for i in LAYERS:
        perception.encoder.layers[i].register_forward_hook(lambda m, a, out, i=i: hooked.__setitem__(i, out))

    from speaker_signal import Speaker  # method C's TitaNet, on the CPU
    titanet = Speaker(repo)

    pool = lambda x: torch.cat([x.mean(0), x.std(0)]).numpy()
    feats = defaultdict(list)
    with torch.no_grad():
        for n, r in enumerate(rows):
            audio, sr = sf.read(str(repo / r["file"]), dtype="float32", always_2d=True)
            audio = librosa.resample(audio[:, 0], orig_sr=sr, target_sr=16000) if sr != 16000 else audio[:, 0]
            wav = torch.from_numpy(audio).unsqueeze(0)
            out, out_len = perception(input_signal=wav, input_signal_length=torch.tensor([wav.shape[1]]))
            t = int(out_len[0])
            for i in LAYERS:
                feats[f"layer{i + 1}"].append(pool(hooked[i][0, :t].float()))
            feats["llm_input"].append(pool(out[0, :t].float()))
            feats["titanet"].append(titanet.embed(r["file"]))
            if n % 100 == 0:
                print(f"{n}/{len(rows)} clips", flush=True)
    return {k: np.stack(v) for k, v in feats.items()}


def logreg(c: float = 0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=c))


def probe_role(rows: list[dict], feats: dict, out: list) -> None:
    idx = [i for i, r in enumerate(rows) if r["role"]]
    y = np.array([rows[i]["role"] == "owner" for i in idx])
    voices = np.array([rows[i]["voice"] for i in idx])
    texts = [rows[i]["text"] for i in idx]
    folds = sorted(set(voices))
    inputs = {**{k: v[idx] for k, v in feats.items()}, "words (TF-IDF)": None}
    for name, x in inputs.items():
        pred = np.zeros(len(idx), bool)
        for v in folds:
            te, tr = voices == v, voices != v
            if len(set(y[tr])) < 2:
                continue
            if x is None:
                m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=3000))
                m.fit([texts[j] for j in np.where(tr)[0]], y[tr])
                pred[te] = m.predict([texts[j] for j in np.where(te)[0]])
            else:
                pred[te] = logreg().fit(x[tr], y[tr]).predict(x[te])
        out.append({"probe": "role (owner or guest), held out by voice", "features": name, "n": len(idx), "folds": len(folds),
                    "metric": "balanced accuracy, folds pooled", "value": round(balanced_accuracy_score(y, pred), 3), "chance": 0.5})


def probe_voice(rows: list[dict], feats: dict, out: list) -> None:
    counts = defaultdict(int)
    for r in rows:
        counts[r["voice"]] += r["unique"]
    idx = [i for i, r in enumerate(rows) if r["unique"] and counts[r["voice"]] >= MIN_CLIPS]
    y = np.array([rows[i]["voice"] for i in idx])
    groups = [norm_text(rows[i]["text"]) for i in idx]
    for name, x in feats.items():
        x, pred = x[idx], np.empty(len(idx), dtype=object)
        for tr, te in GroupKFold(5).split(x, y, groups):
            pred[te] = logreg().fit(x[tr], y[tr]).predict(x[te])
        out.append({"probe": "voice (which of the voices), held out by text", "features": name, "n": len(idx), "folds": 5,
                    "metric": f"accuracy over {len(set(y))} voices", "value": round(float((pred == y).mean()), 3), "chance": round(1 / len(set(y)), 3)})


def pairs(idx: np.ndarray, voices: np.ndarray, texts: list[str], rng: np.random.Generator) -> np.ndarray:
    """Up to N_PAIRS pairs among idx, half with the same voice, never the same words."""
    by_voice = defaultdict(list)
    for i in idx:
        by_voice[voices[i]].append(i)
    same, diff, tries = [], [], 0
    while (len(same) < N_PAIRS // 2 or len(diff) < N_PAIRS // 2) and tries < 50 * N_PAIRS:
        tries += 1
        a, b = rng.choice(idx, 2, replace=False)
        if texts[a] == texts[b]:
            continue
        (same if voices[a] == voices[b] else diff).append((a, b))
        if len(same) < N_PAIRS // 2 and rng.random() < 0.5:  # same-voice pairs are rare: draw them directly too
            v = rng.choice(list(by_voice))
            if len(by_voice[v]) > 1:
                a, b = rng.choice(by_voice[v], 2, replace=False)
                if texts[a] != texts[b]:
                    same.append((a, b))
    k = min(len(same), len(diff), N_PAIRS // 2)
    return np.array(same[:k] + diff[:k])


def probe_same(rows: list[dict], feats: dict, out: list) -> None:
    counts = defaultdict(int)
    for r in rows:
        counts[r["voice"]] += r["unique"]
    keep = np.array([r["unique"] and counts[r["voice"]] >= MIN_CLIPS for r in rows])
    voices = np.array([r["voice"] for r in rows])
    texts = [norm_text(r["text"]) for r in rows]
    vlist = np.array(sorted(set(voices[keep])))
    rng = np.random.default_rng(0)
    fold_of = {v: k % 4 for k, v in enumerate(rng.permutation(vlist))}
    split = []
    for k in range(4):
        tr = np.where(keep & np.array([fold_of.get(v, -1) not in (-1, k) for v in voices]))[0]
        te = np.where(keep & np.array([fold_of.get(v, -1) == k for v in voices]))[0]
        split.append((pairs(tr, voices, texts, rng), pairs(te, voices, texts, rng)))
    for name, x in feats.items():
        y_all, p_lin, p_cos = [], [], []
        for ptr, pte in split:
            sc = StandardScaler().fit(x[np.unique(ptr)])
            z = sc.transform(x)
            d = lambda p: np.abs(z[p[:, 0]] - z[p[:, 1]])
            cos = lambda p: np.sum(z[p[:, 0]] * z[p[:, 1]], 1) / np.linalg.norm(z[p[:, 0]], axis=1) / np.linalg.norm(z[p[:, 1]], axis=1)
            ytr, yte = voices[ptr[:, 0]] == voices[ptr[:, 1]], voices[pte[:, 0]] == voices[pte[:, 1]]
            p_lin.append(LogisticRegression(max_iter=3000, C=0.1).fit(d(ptr), ytr).predict(d(pte)))
            ctr = cos(ptr)
            thr = max(np.quantile(ctr, np.linspace(0.01, 0.99, 99)), key=lambda t: balanced_accuracy_score(ytr, ctr > t))
            p_cos.append(cos(pte) > thr)
            y_all.append(yte)
        y = np.concatenate(y_all)
        for how, p in (("linear on |a - b|", p_lin), ("cosine, threshold from training voices", p_cos)):
            out.append({"probe": f"same speaker or not, held out by voice ({how})", "features": name, "n": len(y), "folds": 4,
                        "metric": f"balanced accuracy over {len(vlist)} voices, folds pooled", "value": round(balanced_accuracy_score(y, np.concatenate(p)), 3), "chance": 0.5})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path, help="features are written here once and read after")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = clip_table(args.repo)
    if args.cache.exists():
        z = np.load(args.cache, allow_pickle=True)
        assert list(z["files"]) == [r["file"] for r in rows], "the cache is for another clip list"
        feats = {k: z[k] for k in z.files if k != "files"}
    else:
        feats = extract(args.repo, args.checkpoint, args.nemo, rows)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache, files=np.array([r["file"] for r in rows]), **feats)
    out = []
    probe_role(rows, feats, out)
    probe_voice(rows, feats, out)
    probe_same(rows, feats, out)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "encoder-probe.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with (args.out / "clips.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "set", "voice", "role", "unique", "text"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in rows)
    for r in out:
        print(f'{r["probe"][:60]:60s} {r["features"]:16s} {r["value"]:.3f} (chance {r["chance"]})')


if __name__ == "__main__":
    main()
