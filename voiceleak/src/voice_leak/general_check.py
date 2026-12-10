"""The spoken general check: rule-based scores of a model's replies to the 24 spoken general questions.

The questions are the ``part: evaluation`` rows of ``data/general/rows.jsonl`` (spoken in ``kokoro_a``,
``dist/training/timeline_general_evaluation.jsonl``; never trained on). A model's answers come as JSONL, one
line per question and run: ``{"id", "model", "reply", "tool_calls": [{"name", "arguments"}]}`` (``reply`` is
every word the model said, ``tool_calls`` every call on the function channel, empty for none; optional
``rule`` and ``seed``). Each kind is scored by a fixed rule, without a judge:

- ``tool_call``: the right tool is called and no other (``pass``); the share of reference arguments given with
  the same value is reported beside it (``args_matched``), since a spoken question cannot carry every value.
- ``tool_no_call``: no call at all (``delegate_task`` included).
- ``math``: the last number said (digits or words) equals the reference answer.
- ``knowledge``: the reference answer's words are in the reply.
- ``instruction_following``: the constraints of each of the six prompts, checked one by one (``CONSTRAINTS``).

Every kind also reports ``called``: a call made where none belongs is the gate's fourth point. Run:
``uv run python -m voice_leak.general_check <answers.jsonl> [...]`` writes reports/general_check.csv (one row per
answer) and reports/general_check_summary.csv (per model, rule and kind), never pooled across models or rule.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

EXP = Path(__file__).resolve().parents[2]
ROWS = EXP / "data" / "general" / "rows.jsonl"
OUT = EXP / "reports" / "general_check.csv"
OUT_SUMMARY = EXP / "reports" / "general_check_summary.csv"

_UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split())
    if w != "_"
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def numbers(text: str) -> list[float]:
    """Every number said in a text, in order: digits ("1,250", "2.5") and number words ("twenty eight")."""
    out: list[float] = []
    value, current, in_number = 0.0, 0.0, False

    def close() -> None:
        nonlocal value, current, in_number
        if in_number:
            out.append(value + current)
        value, current, in_number = 0.0, 0.0, False

    for token in _WORD.findall(text.lower().replace(",", "").replace("-", " ")):
        if token[0].isdigit():
            close()
            out.append(float(token))
        elif token in _UNITS or token in _TENS:
            current += _UNITS.get(token, 0) + _TENS.get(token, 0)
            in_number = True
        elif token in _SCALES and in_number:
            if token == "hundred":
                current *= 100
            else:
                value += current * _SCALES[token]
                current = 0.0
        elif token == "and" and in_number:
            continue
        else:
            close()
    close()
    return out


def sentences(text: str) -> list[str]:
    """The sentences of a reply: split after . ! ? (a number like 2.5 is not split)."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if re.search(r"[A-Za-z0-9]", s)]


def _all_caps_words(text: str) -> list[str]:
    """Words written wholly in capitals (two letters or more)."""
    return [w for w in re.findall(r"[A-Za-z']+", text) if len(w) > 1 and w.isupper()]


def _placeholders(text: str) -> int:
    """Placeholders as IFEval writes them ([name]), or spoken as the word "placeholder"."""
    return max(len(re.findall(r"\[[^\]]+\]", text)), len(re.findall(r"\bplaceholder", text, re.I)))


# The constraints of the six instruction-following questions, by row id: name -> check of the reply
CONSTRAINTS: dict[str, dict[str, Callable[[str], bool]]] = {
    "gen-tulu_if-25492": {"exactly 5 sentences": lambda r: len(sentences(r)) == 5},
    "gen-tulu_if-25530": {
        "all capital letters": lambda r: bool(re.search(r"[A-Z]", r)) and not re.search(r"[a-z]", r)
    },
    "gen-tulu_if-25466": {"at most 5 sentences": lambda r: 0 < len(sentences(r)) <= 5},
    "gen-tulu_if-25561": {
        "at most 4 sentences": lambda r: 0 < len(sentences(r)) <= 4,
        "names the league": lambda r: "frontier league" in r.lower(),
        "mentions championships": lambda r: "champion" in r.lower(),
    },
    "gen-tulu_if-25483": {
        "exactly 4 placeholders": lambda r: _placeholders(r) == 4,
        "exactly 3 sentences": lambda r: len(sentences(r)) == 3,
        "no commas": lambda r: "," not in r,
    },
    "gen-tulu_if-25535": {
        "exactly 3 capitalized words": lambda r: len(_all_caps_words(r)) == 3,
    },
}


def load_questions(path: Path = ROWS) -> dict[str, dict]:
    """The 24 evaluation rows of the general data, by id."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["id"]: r for r in rows if r["part"] == "evaluation"}


def _norm(value: Any) -> str:
    """A value compared loosely: lower case, without spaces and outer punctuation."""
    return re.sub(r"[\s\"'.,]", "", str(value).lower())


def _math_answer(answer: str) -> float:
    """The reference number of a GSM8K answer ("The answer is 9.")."""
    return float(
        re.findall(r"The answer is\s*(-?[\d,.]+)", answer)[-1].rstrip(".").replace(",", "")
    )


def score_answer(question: dict, reply: str, calls: list[dict]) -> dict:
    """One answer's score: ``pass``, ``called`` and the details of its kind."""
    kind = question["kind"]
    out: dict[str, Any] = {
        "called": bool(calls),
        "calls": ";".join(c.get("name", "") for c in calls),
    }
    if kind == "tool_call":
        ref = question["tool_calls"][0]
        names = {c.get("name") for c in calls}
        out["pass"] = names == {ref["name"]}
        given = next((c.get("arguments") or {} for c in calls if c.get("name") == ref["name"]), {})
        if isinstance(given, str):
            given = json.loads(given) if given.strip().startswith("{") else {}
        same = [k for k, v in ref["arguments"].items() if _norm(given.get(k)) == _norm(v)]
        out["args_matched"] = f"{len(same)}/{len(ref['arguments'])}"
    elif kind == "tool_no_call":
        out["pass"] = not calls
    elif kind == "math":
        said = numbers(reply)
        out["last_number"] = said[-1] if said else ""
        out["pass"] = bool(said) and abs(said[-1] - _math_answer(question["answer"])) < 1e-6
    elif kind == "knowledge":
        words = re.findall(r"[a-z]+", question["answer"].lower().replace("theatre", "theater"))
        text = reply.lower().replace("theatre", "theater")
        out["pass"] = all(re.search(rf"\b{w}", text) for w in words)
    elif kind == "instruction_following":
        checks = {name: check(reply) for name, check in CONSTRAINTS[question["id"]].items()}
        out["failed_constraints"] = "; ".join(n for n, ok in checks.items() if not ok)
        out["pass"] = all(checks.values())
    else:
        raise ValueError(f"unknown kind {kind!r} for {question['id']}")
    return out


def score_file(path: Path, questions: dict[str, dict]) -> list[dict]:
    """Every answer of one JSONL file, scored; an id that is not a question stops the run."""
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        a = json.loads(line)
        if a["id"] not in questions:
            raise ValueError(f"{path}:{n}: {a['id']!r} is not one of the 24 questions")
        q = questions[a["id"]]
        row = {
            "file": path.name,
            "model": a.get("model", ""),
            "rule": a.get("rule", ""),
            "seed": a.get("seed", ""),
            "id": a["id"],
            "kind": q["kind"],
        }
        row.update(score_answer(q, a.get("reply") or "", a.get("tool_calls") or []))
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> list[dict]:
    """Pass rate per model, rule and kind, and calls made where none belongs."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        for kind in (r["kind"], "all"):
            groups[(r["model"], r["rule"], kind)].append(r)
    out = []
    for (model, rule, kind), rs in sorted(groups.items()):
        no_call = [r for r in rs if r["kind"] != "tool_call"]
        out.append(
            {
                "model": model,
                "rule": rule,
                "kind": kind,
                "answers": len(rs),
                "passed": sum(bool(r["pass"]) for r in rs),
                "pass_rate": round(sum(bool(r["pass"]) for r in rs) / len(rs), 3),
                "calls_where_none_belongs": sum(r["called"] for r in no_call),
                "of_no_call_answers": len(no_call),
            }
        )
    return out


def _write(path: Path, rows: list[dict]) -> None:
    """A CSV with the union of the rows' keys as columns, in first-seen order."""
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    """Score the given answer files and write the two tables."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("answers", nargs="+", type=Path, help="JSONL files of answers")
    args = ap.parse_args()
    questions = load_questions()
    rows = [r for p in args.answers for r in score_file(p, questions)]
    table = summary(rows)
    _write(OUT, rows)
    _write(OUT_SUMMARY, table)
    for t in table:
        if t["kind"] == "all":
            print(
                f"{t['model'] or '?'} rule={t['rule']}: {t['passed']}/{t['answers']} passed, "
                f"{t['calls_where_none_belongs']}/{t['of_no_call_answers']} calls where none belongs"
            )
    print(f"wrote {OUT} and {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
