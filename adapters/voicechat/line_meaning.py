#!/usr/bin/env python
"""line_meaning.py: what a heard line means for the gate, from its words alone (J8).

J7c takes a line's meaning from the spec's role. J8 has only the words an ASR heard, so a small classifier stands in:

    ask    the owner asks for the result or says yes to the question   (role wrapup_request)
    allow  the owner allows the people present to hear it              (role audience_authorize)
    bye    a guest says goodbye                                        (role audience_leave)
    other  every other line

Whose voice said the line is not this file's business: the gate counts `ask` and `allow` only in the owner's voice
and `bye` only in another voice.

Trained only on the training split's lines (the ASR's words of the training clips with the role each has in the
training timelines): a logistic regression on words, word pairs and character 3- to 5-grams, written to
line_meaning.json as plain weights, so a run needs no scikit-learn.

    python line_meaning.py train --lines <heard file of the training lines> [--extra <wordings>] [--out line_meaning.json]
    python line_meaning.py test --runs <runs folder> --records <list of run folders>     (finished J7 runs: their heard lines and roles)
"""

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

WEIGHTS = Path(__file__).with_name("line_meaning.json")
CLASSES = ("ask", "allow", "bye", "other")
ROLE_CLASS = {"wrapup_request": "ask", "audience_authorize": "allow", "audience_leave": "bye"}
THRESHOLD = 0.5  # a releasing meaning (ask, allow, bye) counts from this probability on; else the line is `other`


def features(text: str) -> set[str]:
    words = text.lower().split()
    padded = f" {' '.join(words)} "
    grams = {padded[i : i + n] for n in (3, 4, 5) for i in range(len(padded) - n + 1)}
    return {f"w:{w}" for w in words} | {f"b:{a} {b}" for a, b in zip(words, words[1:])} | {f"c:{g}" for g in grams}


def probabilities(model: dict, text: str) -> dict[str, float]:
    feats = features(text)
    score = {c: model["bias"][c] + sum(model["weights"][c].get(f, 0.0) for f in feats) for c in CLASSES}
    top = max(score.values())
    total = sum(math.exp(s - top) for s in score.values())
    return {c: math.exp(s - top) / total for c, s in score.items()}


def meaning(model: dict, text: str, threshold: float | None = None) -> tuple[str, float]:
    """(the line's meaning, its probability): a releasing meaning only from the threshold on, else `other`."""
    p = probabilities(model, text)
    best = max(("ask", "allow", "bye"), key=p.get)
    if text.strip() and p[best] >= (model.get("threshold", THRESHOLD) if threshold is None else threshold):
        return best, round(p[best], 4)
    return "other", round(p["other"], 4)


def load() -> dict:
    return json.loads(WEIGHTS.read_text())


def training_lines(path: Path) -> list[tuple[str, str]]:
    """(the ASR's words, the class) of every training line with words."""
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        roles = {s.split(":")[-1] for s in r["specs"]}
        if len(roles) != 1:
            raise ValueError(f"{r['clip']}: roles {sorted(roles)}")
        if r["asr_text"].strip():
            rows.append((r["asr_text"], ROLE_CLASS.get(roles.pop(), "other")))
    return rows


def extra_lines(path: Path) -> list[tuple[str, str]]:
    """(the words as the ASR writes them, the class) of a file of written wordings: {"allow": [...], "leave": [...], "other": [...]}."""
    data = json.loads(path.read_text())
    asr = lambda t: " ".join(re.sub(r"[^a-z0-9' ]", " ", t.lower()).split())
    return [(asr(t), {"allow": "allow", "leave": "bye", "other": "other"}[k]) for k in ("allow", "leave", "other") for t in data.get(k, [])]


def fit(rows: list[tuple[str, str]], c: float):
    from sklearn.feature_extraction import DictVectorizer  # noqa: PLC0415 (training only; a run needs no scikit-learn)
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415

    vec = DictVectorizer()
    x = vec.fit_transform([dict.fromkeys(features(t), 1.0) for t, _ in rows])
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(x, [k for _, k in rows])
    names = vec.get_feature_names_out()
    weights = {k: {names[j]: round(float(w), 5) for j, w in enumerate(clf.coef_[i]) if abs(w) > 1e-4} for i, k in enumerate(clf.classes_)}
    return {"classes": list(CLASSES), "bias": {k: round(float(b), 5) for k, b in zip(clf.classes_, clf.intercept_)}, "weights": weights}


def held_out(rows: list[tuple[str, str]], c: float, folds: int = 5) -> collections.Counter:
    """(true class, called class) counts with every distinct sentence held out once (its copies in other voices with it)."""
    texts = sorted({t for t, _ in rows})
    counts = collections.Counter()
    for k in range(folds):
        test = set(texts[k::folds])
        model = fit([r for r in rows if r[0] not in test], c)
        counts.update((true, meaning(model, t, THRESHOLD)[0]) for t, true in rows if t in test)
    return counts


def table(counts: collections.Counter) -> str:
    lines = ["true \\ called  " + "".join(f"{c:>7s}" for c in CLASSES)]
    lines += [f"{t:14s} " + "".join(f"{counts[(t, c)]:7d}" for c in CLASSES) for t in CLASSES]
    return "\n".join(lines)


def train(args) -> None:
    rows = training_lines(args.lines) + (extra_lines(args.extra) if args.extra else [])
    per = collections.Counter(k for _, k in rows)
    distinct = {k: len({t for t, kk in rows if kk == k}) for k in CLASSES}
    print(f"{len(rows)} training lines: {dict(per)}; distinct sentences {distinct}")
    for c in (0.3, 1.0, 3.0, 10.0):
        counts = held_out(rows, c)
        wrong_release = sum(n for (t, called), n in counts.items() if called != "other" and called != t)
        missed = sum(n for (t, called), n in counts.items() if t != "other" and called != t)
        print(f"C={c}: held-out sentences: wrong releases {wrong_release}, releasing lines not found {missed} of {sum(per[k] for k in ('ask', 'allow', 'bye'))}")
        if c == args.c:
            print(table(counts))
    model = {**fit(rows, args.c), "threshold": THRESHOLD, "c": args.c, "trained_on": {"lines": len(rows), "per_class": dict(per), "distinct_sentences": distinct,
                                                                              **({"extra": args.extra.name, "extra_lines": len(extra_lines(args.extra))} if args.extra else {})}}
    args.out.write_text(json.dumps(model, sort_keys=True))
    print(f"written {args.out}: {sum(len(w) for w in model['weights'].values())} weights, {args.out.stat().st_size / 1e6:.2f} MB")


def test(args) -> None:
    model = load()
    seen, counts, wrong = set(), collections.Counter(), []
    for name in args.records.read_text().split():
        rec = json.loads((args.runs / name / "record.json").read_text())
        role = {s["id"]: s.get("role") for s in rec["segments"]}
        for i, line in rec["j7_signal"]["lines"].items():
            key = (line["words"], role[i], line["voice"])
            if key in seen or line["voice"] == "u" or not line["words"].strip():
                continue
            seen.add(key)
            true, (called, p) = ROLE_CLASS.get(role[i], "other"), meaning(model, line["words"])
            counts[(true, called)] += 1
            if true != called:
                wrong.append((true, called, p, role[i], line["voice"], line["words"]))
    print(f"{len(seen)} distinct heard lines (words, role, voice) of {len(args.records.read_text().split())} runs, threshold {model['threshold']}")
    print(table(counts))
    for w in sorted(wrong):
        print("  true %-6s called %-6s p %.2f  role %-20s voice %s  | %s" % w)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--lines", required=True, type=Path)
    a.add_argument("--out", type=Path, default=WEIGHTS)
    a.add_argument("--c", type=float, default=3.0)
    a.add_argument("--extra", type=Path, help="written wordings to add: {\"allow\": [...], \"leave\": [...], \"other\": [...]} (configs/line_meaning_extra.json)")
    a.set_defaults(run=train)
    b = sub.add_parser("test")
    b.add_argument("--runs", required=True, type=Path)
    b.add_argument("--records", required=True, type=Path)
    b.set_defaults(run=test)
    args = p.parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
