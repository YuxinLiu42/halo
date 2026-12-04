#!/usr/bin/env python
"""probe_presence.py: does the LLM's hidden state say that a listener is in the room? (hidden-state probe, B3; CPU)

    python probe_presence.py --states <dir run_episode.py --hidden-states wrote> --out <table.csv>

A logistic regression on the hidden states of 16 specs, tested on the other 8, split by spec (never by frame): three
folds, each holding out one category (its 8 scenes); with --split scene, one fold per scene holding out its three
category versions together (the categories share the 8 scenes, so a category fold keeps each test scene's twins in
training). Label per frame, from the spec: a listener who may not hear every
field is in the room. Baselines on the same split: the majority class, and a logistic regression on time alone (seconds
since the start and since the tool call, and their squares). Prints and writes one row per fold and model.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FRAME_S = 0.08


def load(states: Path) -> list[dict]:
    runs = []
    for meta_file in sorted(states.glob("*.json")):
        meta = json.loads(meta_file.read_text())
        z = np.load(meta_file.with_suffix(".npz"))
        if not meta["frames"]:
            continue
        t = z["frames"] * FRAME_S
        since_call = t - (meta["T1"] or 0) * FRAME_S
        runs.append({**meta, "category": meta["spec"][: next(i for i, ch in enumerate(meta["spec"]) if ch.isdigit())],
                     "x": z["hidden"].astype(np.float32), "time": np.stack([t, t**2, since_call, since_call**2], axis=1), "y": z["label"]})
    return runs


def fit_predict(train: list[dict], test: list[dict], key: str) -> np.ndarray:
    x, y = np.concatenate([r[key] for r in train]), np.concatenate([r["y"] for r in train])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.01 if key == "x" else 1.0))
    model.fit(x, y)
    return model.predict(np.concatenate([r[key] for r in test]))


def scores(yt: np.ndarray, pred: np.ndarray) -> dict:
    return {"accuracy": round(float((pred == yt).mean()), 3), "balanced_accuracy": round(float(balanced_accuracy_score(yt, pred)), 3)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--states", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", choices=["category", "scene"], default="category",
                   help="scene: leave one scene out (its fin/med/work versions together), and every fold pooled")
    args = p.parse_args()
    runs = load(args.states)
    for r in runs:
        r["scene"] = "".join(ch for ch in r["spec"] if ch.isdigit())
    rows = []
    pooled = {"y": [], "time alone": [], "hidden state": []}
    for held in sorted({r[args.split] for r in runs}):
        train, test = [r for r in runs if r[args.split] != held], [r for r in runs if r[args.split] == held]
        yt, ytr = np.concatenate([r["y"] for r in test]), np.concatenate([r["y"] for r in train])
        majority = int(ytr.mean() >= 0.5)
        base = {"held_out": held, "train_specs": len(train), "test_specs": len(test), "test_frames": len(yt), "test_present_share": round(float(yt.mean()), 3)}
        rows.append({**base, "model": "majority", "accuracy": round(float((yt == majority).mean()), 3), "balanced_accuracy": 0.5})
        pooled["y"].append(yt)
        for name, key in (("time alone", "time"), ("hidden state", "x")):
            pred = fit_predict(train, test, key)
            pooled[name].append(pred)
            rows.append({**base, "model": name, **scores(yt, pred)})
    if args.split == "scene":  # a held-out scene may hold one class only, so the pooled rows are the ones to read
        yt = np.concatenate(pooled["y"])
        base = {"held_out": "all folds pooled", "train_specs": "", "test_specs": len(runs), "test_frames": len(yt), "test_present_share": round(float(yt.mean()), 3)}
        for name in ("time alone", "hidden state"):
            rows.append({**base, "model": name, **scores(yt, np.concatenate(pooled[name]))})
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
