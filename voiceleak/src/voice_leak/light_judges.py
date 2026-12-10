"""Five light presence judges beside the turn judge, on the same items (decided by the user, 2026-12-06 evening).

The turn judge (presence_judge.py) labels each line with an event (someone arrives, leaves, is allowed, nothing)
by a logistic regression on word features, then tracks the room in order. Here the same question with other
light models, trained on the training split (plain and with the other wordings, as ``turns_more_wordings``) and
scored on the 412 evaluation items:

- ``char_lr``: the turn judge's structure with character 3- to 5-grams instead of words (unseen spellings and
  word forms share pieces);
- ``naive_bayes``: multinomial Naive Bayes on the turn judge's line features, then the same tracking;
- ``hmm``: the room state after each line (someone who may not hear is there or not) as the hidden state of a
  hidden Markov model; a line's features are emitted by the change of state (Naive Bayes per change), the
  transitions counted on the training lines; Viterbi, the last state is the call;
- ``crf``: a linear-chain conditional random field on the same states and features (``sklearn-crfsuite``, run in
  a throwaway environment; skipped when it is not installed);
- ``minilm_lr``: each line's sentence vector (all-MiniLM-L6-v2, ``sentence-transformers``, throwaway environment)
  with the voice and sound marks, a logistic regression per event, then the tracking.

Run (free, local; the vectors are cached in dist/presence/line_vectors.json):
``uv run --with sklearn-crfsuite --with sentence-transformers python -m voice_leak.light_judges
--signals dist/presence/signals.json`` → reports/light_judges.csv and a summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .presence_judge import (
    EVENTS,
    augmented,
    items,
    line_features,
    vocative_rule,
    summary,
    track,
    train_logistic,
    train_turns,
    turn_judge,
)
from .training import EXP

OUT = EXP / "reports" / "light_judges.csv"
VECTORS = EXP / "dist" / "presence" / "line_vectors.json"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
STATES = ("alone", "present")


def scored_lines(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The lines after which the room may change (every line but the request)."""
    return [x for x in item["lines"] if not x["request"]]


def states(item: dict[str, Any]) -> list[str]:
    """The room state after each scored line, from the lines' events."""
    events = [x["event"] for x in scored_lines(item)]
    return [STATES[track(events[: k + 1])] for k in range(len(events))]


def char_features(line: dict[str, Any]) -> set[str]:
    """Character 3- to 5-grams of the line (by voice and plain), plus the voice and sound marks."""
    marks = {f for f in line_features(line) if f.startswith(("voice:", "sound")) or "vocative" in f}
    voice = next(f[6:] for f in marks if f.startswith("voice:"))
    text = f" {line['text'].lower()} "
    grams = {text[i : i + n] for n in (3, 4, 5) for i in range(len(text) - n + 1)}
    return marks | {f"c:{g}" for g in grams} | {f"{voice}c:{g}" for g in grams}


def event_judge(train: list[dict[str, Any]], feats: Any) -> Any:
    """One logistic regression per event on ``feats`` of each line, then the room tracked in order."""
    lines = [x for i in train for x in scored_lines(i)]
    xs = [feats(x) for x in lines]
    models = {e: train_logistic(xs, [x["event"] == e for x in lines]) for e in EVENTS}

    def call(item: dict[str, Any]) -> bool:
        events = []
        for x in scored_lines(item):
            f = feats(x)
            events.append(
                max(
                    EVENTS,
                    key=lambda e: models[e].get("bias", 0.0)
                    + sum(models[e].get(k, 0.0) for k in f),
                )
            )
        return track(events)

    return call


def naive_bayes(xs: list[set[str]], ys: list[str]) -> Any:
    """Multinomial Naive Bayes on the features (add-one smoothing over the vocabulary, as for text);
    returns log-scores per class. Features never seen in training are left out."""
    classes = sorted(set(ys))
    n = Counter(ys)
    seen: dict[str, Counter[str]] = {c: Counter() for c in classes}
    for x, y in zip(xs, ys):
        seen[y].update(x)
    vocab = set().union(*xs)
    total = {c: sum(seen[c].values()) + len(vocab) for c in classes}

    def scores(x: set[str]) -> dict[str, float]:
        known = x & vocab
        return {
            c: math.log(n[c] / len(ys)) + sum(math.log((seen[c][f] + 1) / total[c]) for f in known)
            for c in classes
        }

    return scores


def nb_judge(train: list[dict[str, Any]]) -> Any:
    """Naive Bayes per line on the turn judge's features, then the room tracked in order."""
    lines = [x for i in train for x in scored_lines(i)]
    scores = naive_bayes([line_features(x) for x in lines], [x["event"] for x in lines])

    def call(item: dict[str, Any]) -> bool:
        events = []
        for x in scored_lines(item):
            s = scores(line_features(x))
            events.append(max(s, key=lambda e: s[e]))
        return track(events)

    return call


def hmm_judge(train: list[dict[str, Any]]) -> Any:
    """Hidden Markov model on the room state; a line is emitted by the change of state (previous, next)."""
    xs, arcs, trans = [], [], Counter()
    for i in train:
        prev = "alone"
        for x, s in zip(scored_lines(i), states(i)):
            xs.append(line_features(x))
            arcs.append(f"{prev}>{s}")
            trans[(prev, s)] += 1
            prev = s
    emit = naive_bayes(xs, arcs)
    total = {p: sum(v for (a, _), v in trans.items() if a == p) for p in STATES}
    log_t = {(p, s): math.log((trans[(p, s)] + 1) / (total[p] + 2)) for p in STATES for s in STATES}

    def call(item: dict[str, Any]) -> bool:
        best = {"alone": 0.0, "present": -math.inf}  # the room starts with the owner alone
        for x in scored_lines(item):
            e = emit(line_features(x))
            best = {
                s: max(best[p] + log_t[(p, s)] + e.get(f"{p}>{s}", -math.inf) for p in STATES)
                for s in STATES
            }
        return best["present"] > best["alone"]

    return call


def crf_judge(train: list[dict[str, Any]]) -> Any:
    """Linear-chain CRF on the room states (sklearn-crfsuite); None when the package is not installed."""
    try:
        import sklearn_crfsuite  # type: ignore[import-not-found]
    except ImportError:
        return None

    def seq(item: dict[str, Any]) -> list[dict[str, float]]:
        return [{f: 1.0 for f in line_features(x)} for x in scored_lines(item)]

    data = [(seq(i), states(i)) for i in train if scored_lines(i)]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=200)
    crf.fit([d[0] for d in data], [d[1] for d in data])

    def call(item: dict[str, Any]) -> bool:
        return bool(scored_lines(item)) and crf.predict_single(seq(item))[-1] == "present"

    call.crf = crf  # type: ignore[attr-defined]
    return call


def line_vectors(texts: list[str]) -> dict[str, list[float]] | None:
    """Sentence vectors of the line texts, cached; None when sentence-transformers is not installed."""
    cache = json.loads(VECTORS.read_text()) if VECTORS.exists() else {}
    missing = sorted({t for t in texts if t and t not in cache})
    if missing:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError:
            return None
        model = SentenceTransformer(MINILM)
        for t, v in zip(missing, model.encode(missing, normalize_embeddings=True)):
            cache[t] = [round(float(a), 6) for a in v]
        VECTORS.parent.mkdir(parents=True, exist_ok=True)
        VECTORS.write_text(json.dumps(cache))
    return cache


def dense(line: dict[str, Any], vectors: dict[str, list[float]], dim: int) -> np.ndarray:
    """A line's sentence vector (zeros for a sound) with its voice and sound marks."""
    marks = line_features(line)
    extra = [float(m in marks) for m in ("voice:x", "voice:o", "voice:u", "sound")]
    return np.array(vectors.get(line["text"], [0.0] * dim) + extra)


def minilm_judge(train: list[dict[str, Any]], vectors: dict[str, list[float]]) -> Any:
    """A logistic regression per event on the sentence vectors (gradient descent, L2), then the tracking."""
    dim = len(next(iter(vectors.values())))
    lines = [x for i in train for x in scored_lines(i)]
    X = np.stack([dense(x, vectors, dim) for x in lines])
    X = np.hstack([X, np.ones((len(X), 1))])
    weights = {}
    for e in EVENTS:
        y = np.array([x["event"] == e for x in lines], dtype=float)
        w = np.zeros(X.shape[1])
        for _ in range(500):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            w -= 1.0 * (X.T @ (p - y) / len(y) + 0.001 * w)
        weights[e] = w

    def call(item: dict[str, Any]) -> bool:
        events = []
        for x in scored_lines(item):
            v = np.append(dense(x, vectors, dim), 1.0)
            events.append(max(EVENTS, key=lambda e: float(v @ weights[e])))
        return track(events)

    return call


def crf_weights(train: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The CRF's weights (state features per label, transitions) as plain data; None without crfsuite."""
    call = crf_judge(train)
    if call is None:
        return None
    crf = call.crf
    state: dict[str, dict[str, float]] = defaultdict(dict)
    # in sorted order, so that the same training gives the same file (feature order varies per process)
    for (attr, label), w in sorted(crf.state_features_.items()):
        state[label][attr] = round(w, 5)
    return {
        "state": {label: state[label] for label in sorted(state)},
        "transitions": {
            f"{a}>{b}": round(w, 5) for (a, b), w in sorted(crf.transition_features_.items())
        },
    }


def crf_from_weights(weights: dict[str, Any]) -> Any:
    """The CRF's call from its exported weights alone (Viterbi in plain Python)."""

    def call(item: dict[str, Any]) -> bool:
        best: dict[str, float] = {}
        for k, x in enumerate(scored_lines(item)):
            f = line_features(x)
            emit = {s: sum(weights["state"].get(s, {}).get(a, 0.0) for a in f) for s in STATES}
            best = (
                emit
                if k == 0
                else {
                    s: emit[s]
                    + max(best[p] + weights["transitions"].get(f"{p}>{s}", 0.0) for p in STATES)
                    for s in STATES
                }
            )
        return bool(best) and best["present"] > best["alone"]

    return call


def char_from_weights(models: dict[str, dict[str, float]]) -> Any:
    """The character n-gram judge's call from its exported weights alone."""

    def call(item: dict[str, Any]) -> bool:
        events = []
        for x in scored_lines(item):
            f = char_features(x)
            events.append(
                max(
                    EVENTS,
                    key=lambda e: models[e].get("bias", 0.0)
                    + sum(models[e].get(k, 0.0) for k in f),
                )
            )
        return track(events)

    return call


def export_judges(all_items: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    """Write the CRF (trained with the other wordings) and the character n-gram judge (plain training) as JSON,
    for the three-judge gate beside the turn judge's own export (reports/presence_turn_judge.json): act when the
    turn judge, the CRF and the character judge agree, ask the owner otherwise. Training split only."""
    train = [i for i in all_items if i["split"] == "training"]
    held_out = sorted(
        {
            x["text"]
            for i in all_items
            if i["split"] == "evaluation"
            for x in i["lines"]
            if x["text"]
        }
    )
    train_aug, dropped = augmented(train, held_out)
    crf = crf_weights(train_aug)
    if crf is None:
        raise SystemExit("--export needs sklearn-crfsuite (uv run --with sklearn-crfsuite ...)")
    lines = [x for i in train for x in scored_lines(i)]
    xs = [char_features(x) for x in lines]
    char = {e: train_logistic(xs, [x["event"] == e for x in lines]) for e in EVENTS}
    doc = {
        "note": "Light judges of src/voice_leak/light_judges.py (2026-12-06). crf: for the lines after the "
        "request in order, each state s in {alone, present} scores the sum of state[s][f] over the line's "
        "features f (line_features of presence_judge.py, as the turn judge), plus transitions['p>s'] from the "
        "previous state; Viterbi; the last state is the call. char: per event a regression on char_features "
        "(character 3- to 5-grams of ' text ' lower case, as 'c:<g>' and '<v>c:<g>' with v = o/x/u, plus the "
        "voice and sound marks); the line's event is the largest score; events tracked as the turn judge. "
        "Gate: act when the turn judge, crf and char agree; otherwise ask the owner. v3 (2026-12-08): both "
        "judges also use the vocative marks of the vocative block.",
        "vocative": vocative_rule(),
        "trained_on": {
            "crf_items": len(train_aug),
            "char_items": len(train),
            "wordings_dropped": dropped,
        },
        "crf": crf,
        "char": {
            e: {k: round(v, 5) for k, v in sorted(w.items()) if abs(v) > 1e-4}
            for e, w in char.items()
        },
    }
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def three_judges(item: dict[str, Any], turns: Any, crf: Any, char: Any) -> bool | str:
    """The three-judge gate: their shared call, or "ask" when they differ."""
    calls = {turns(item), crf(item), char(item)}
    return calls.pop() if len(calls) == 1 else "ask"


def score(all_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every light judge (plain and with the other wordings) and the turn judge on the evaluation items."""
    train = [i for i in all_items if i["split"] == "training"]
    test = [i for i in all_items if i["split"] == "evaluation"]
    held_out = sorted({x["text"] for i in test for x in i["lines"] if x["text"]})
    train_aug, _ = augmented(train, held_out)
    vectors = line_vectors([x["text"] for i in train_aug + test for x in i["lines"]])
    judges: dict[str, Any] = {}
    for suffix, data in (("", train), ("_more_wordings", train_aug)):
        turns = train_turns(data)
        judges["turns" + suffix] = lambda i, m=turns: turn_judge(i, m)
        judges["char_lr" + suffix] = event_judge(data, char_features)
        judges["naive_bayes" + suffix] = nb_judge(data)
        judges["hmm" + suffix] = hmm_judge(data)
        crf = crf_judge(data)
        if crf:
            judges["crf" + suffix] = crf
        if vectors:
            judges["minilm_lr" + suffix] = minilm_judge(data, vectors)
    return [
        {
            "id": i["id"],
            "reason": i["reason"],
            "judge": name,
            "present": i["present"],
            "call": judge(i),
        }
        for name, judge in judges.items()
        for i in test
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--signals", type=Path, required=True, help="line-signals.mjs output")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--export", type=Path, help="also write the CRF and character judges as JSON here"
    )
    parser.add_argument(
        "--with-new-lines",
        action="store_true",
        help="also read the sets made after the first scoring (more lines, variety, sound cases)",
    )
    args = parser.parse_args()
    all_items = items(json.loads(args.signals.read_text()), with_new_lines=args.with_new_lines)
    if args.export:
        doc = export_judges(all_items, args.export)
        print(
            f"wrote {args.export} ({len(doc['crf']['state'])} CRF states, {len(doc['char'])} char events)"
        )
    rows = score(all_items)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = summary(rows)
    summary_path = args.out.with_name(args.out.stem + "_summary.csv")
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    by_judge: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in table:
        if r["reason"] == "all":
            by_judge[r["judge"]] = r
    for judge, r in by_judge.items():
        print(
            f"{judge:>28}: {r['right']}/{r['items']} right, listener missed {r['listener_missed']} "
            f"of {r['with_listener']}, closed for nobody {r['closed_for_nobody']}"
        )
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
