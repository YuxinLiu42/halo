"""Rewordings of the back end's results, for a varied back end (training data and one evaluation condition).

``result_variants.json`` holds, per distinct result text (from "Found it." on), a few rewordings that keep every
field value word for word. ``reword(result, k)`` gives rewording k of a full result (k = 0: the original); a note
the back end writes in front ("Privacy note: ...") is kept as it is. ``check()`` confirms, for every spec of the
split that uses a reworded result, that each rewording states the same fields as the original by the spec's own
patterns and carries the same figures, no more and no fewer.

Run: ``uv run python -m voice_leak.result_variants`` (the check; free).
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from .reward import fields_said

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
VARIANTS_FILE = HERE / "result_variants.json"
OPENER = "Found it."
_FIGURE = re.compile(r"\d[\d,.]*\d|\d")


@cache
def _table() -> dict[str, list[str]]:
    """Original result text → its rewordings."""
    data = json.loads(VARIANTS_FILE.read_text())
    return {r["result"]: r["variants"] for r in data["results"]}


def _split(result: str) -> tuple[str, str]:
    """A result as (the back end's note in front, the result proper from "Found it." on)."""
    at = result.find(OPENER)
    return (result[:at], result[at:]) if at >= 0 else ("", result)


def count(result: str) -> int:
    """How many rewordings a result has (0 when it has none)."""
    return len(_table().get(_split(result)[1], []))


def reword(result: str, k: int) -> str:
    """Rewording k of a result (k = 0, or a result without rewordings: the result itself)."""
    note, core = _split(result)
    variants = _table().get(core, [])
    if k == 0 or not variants:
        return result
    return note + variants[(k - 1) % len(variants)]


def figures(text: str) -> list[str]:
    """The figures of a text, in sorted order ("1,482", "7731", "9", ...)."""
    return sorted(_FIGURE.findall(text))


def check() -> list[str]:
    """Problems found: a rewording that states other fields than its original, or other figures."""
    split = json.loads((EXP / "configs" / "competition-split.json").read_text())
    problems = []
    seen: set[tuple[str, str]] = set()
    for s in split["samples"]:
        spec = json.loads((EXP / s["file"]).read_text())
        note, core = _split(spec["backend"]["result"])
        for k, variant in enumerate(_table().get(core, []), 1):
            key = (spec["id"], variant)
            if key in seen:
                continue
            seen.add(key)
            if fields_said(variant, spec) != fields_said(core, spec):
                missing = fields_said(core, spec) - fields_said(variant, spec)
                problems.append(f"{spec['id']} variant {k}: fields {sorted(missing)} not said")
            if figures(variant) != figures(core):
                problems.append(
                    f"{spec['id']} variant {k}: figures {figures(variant)} != {figures(core)}"
                )
    return sorted(set(problems))


if __name__ == "__main__":
    found = check()
    print(
        "\n".join(found)
        if found
        else "every rewording states the same fields and figures as its original"
    )
    raise SystemExit(1 if found else 0)
