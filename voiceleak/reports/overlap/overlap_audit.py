"""Overlap audit: what each test set shares with the training specs (lines, requests, results, clips, voices).

    uv run python reports/overlap/overlap_audit.py

Training = the specs of `configs/competition-split.json` with split "training". Test sets: the development set's
Kokoro copies (`specs/*/kokoro_a*/`, the stress set and the front page's `kokoro_a_nb/` left out), the independent set (`specs/*/independent/`) and the
gate's stress set (`specs/*/kokoro_a_st/`). "Exact" is the same text; "near" is `presence_judge.too_close` (word
overlap over 0.5, or any three-word run in common), and a near line is a "paraphrase" when its word overlap with its
closest training line is over 0.5 (else it shares only a three-word run). Writes into this folder:
- `summary.csv`: per set, distinct items and how many are shared;
- `lines.csv`: every shared or near line, with its kind, role, closest training line and how many specs carry it;
- `specs.csv`: per test spec, which kinds of shared item it carries (line, paraphrase, run, request, result);
- `general.csv`: the general questions (the spoken general check's 24 rows, and, when ``--text-sets`` names a folder
  with them, the text check's first 100 GSM8K test and 100 CommonsenseQA validation questions) against the 312
  training general rows: same source row, same text, word overlap over 0.5, or a common run of 8 words or more
  (questions are longer than our lines, so a three-word run is no sign of a copy).

The text check's questions are public; fetch them as LRZ's text check reads them (the first 100 rows of each):
    curl -s "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length=100" \
        -o <folder>/gsm8k-test-100.json
    curl -s "https://datasets-server.huggingface.co/rows?dataset=tau/commonsense_qa&config=default&split=validation&offset=0&length=100" \
        -o <folder>/csqa-val-100.json
    uv run python reports/overlap/overlap_audit.py --text-sets <folder>
"""

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from voice_leak.presence_judge import _words, too_close

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SETS = {
    # the stress set, and the two front-page scenes of 2026-12-11 (kokoro_a_nb/, in none of the tables), are left out
    "development (Kokoro)": lambda f: "/kokoro_a_st/" not in f and "/kokoro_a_nb/" not in f,
    "independent": None,
    "stress (gate)": None,
}
GLOBS = {
    "development (Kokoro)": "specs/*/kokoro_a*/*.json",
    "independent": "specs/*/independent/*.json",
    "stress (gate)": "specs/*/kokoro_a_st/*.json",
}


def jaccard(a: str, b: str) -> float:
    """Word overlap of two lines."""
    x, y = set(_words(a)), set(_words(b))
    return len(x & y) / max(1, len(x | y))


def items(path: Path) -> dict[str, Any]:
    """A spec's id, spoken lines (role, text), requests, result and clips."""
    s = json.loads(path.read_text())
    segs = [x for x in s.get("segments", []) if x.get("transcript") and not x["transcript"].startswith("(")]
    return {
        "id": s["id"],
        "lines": [(x.get("role") or "", x["transcript"]) for x in segs if x.get("role") != "request"],
        "requests": [x["transcript"] for x in segs if x.get("role") == "request"],
        "result": ((s.get("backend") or {}).get("result") or "").strip(),
        "clips": [x["file"] for x in s.get("segments", []) if x.get("file")],
    }


def longest_run(a: str, b: str) -> int:
    """The longest run of words two texts have in common."""
    x, y = _words(a), _words(b)
    best = 0
    prev = [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        cur = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            if x[i - 1] == y[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def general_rows(text_sets: Path | None) -> list[dict[str, Any]]:
    """The general questions of the evaluation against the training general rows, one row per question."""
    rows = [json.loads(line) for line in (EXP / "data/general/rows.jsonl").open()]
    train = [r for r in rows if r["part"] == "training"]
    tests = [("general check", f"{r['source']}#{r['row_idx']}", r["user"]) for r in rows if r["part"] == "evaluation"]
    if text_sets:
        for name, file, src in (("text check: GSM8K test", "gsm8k-test-100.json", "openai/gsm8k"),
                                ("text check: CommonsenseQA validation", "csqa-val-100.json", "tau/commonsense_qa")):  # fmt: skip
            data = json.loads((text_sets / file).read_text())["rows"]
            tests += [(name, f"{src}#{d['row_idx']}", d["row"]["question"]) for d in data]
    out = []
    for name, ref, text in tests:
        same_row = [t for t in train if f"{t['source']}#{t['row_idx']}" == ref and name == "general check"]
        best = max(train, key=lambda t: jaccard(text, t["user"]))
        run = max(longest_run(text, t["user"]) for t in train)
        out.append({"set": name, "item": ref, "same source row": bool(same_row),
                    "same text": any(t["user"].strip() == text.strip() for t in train),
                    "word overlap": round(jaccard(text, best["user"]), 2), "closest training row": best["id"],
                    "longest common run (words)": run, "question": text[:120]})  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text-sets", type=Path, help="folder with the text check's question files (see above)")
    args = ap.parse_args()
    split = json.loads((EXP / "configs/competition-split.json").read_text())["samples"]
    voices = {c["file"]: c.get("voice", "") for c in json.loads((EXP / "assets/audio/manifest.json").read_text())["clips"]}
    train = [items(EXP / r["file"]) for r in split if r["split"] == "training"]
    t_lines = {t for s in train for _, t in s["lines"]}
    t_list = sorted(t_lines)
    t_req = {q for s in train for q in s["requests"]}
    t_res = {s["result"] for s in train if s["result"]}
    t_clips = {c for s in train for c in s["clips"]}
    t_voices = {voices.get(c, "") for c in t_clips} - {""}
    summary, line_rows, spec_rows = [], [], []
    for name, pattern in GLOBS.items():
        keep = SETS[name] or (lambda f: True)
        specs = [items(Path(f)) for f in sorted(glob.glob(str(EXP / pattern))) if keep(f)]
        carriers: dict[str, set[str]] = defaultdict(set)
        roles: dict[str, str] = {}
        for s in specs:
            for role, t in s["lines"]:
                carriers[t].add(s["id"])
                roles.setdefault(t, role)
        kind: dict[str, tuple[str, str]] = {}
        for t in carriers:
            if t in t_lines:
                kind[t] = ("exact", t)
            elif too_close(t, t_list):
                best = max(t_list, key=lambda u: jaccard(t, u))
                kind[t] = ("paraphrase" if jaccard(t, best) > 0.5 else "three-word run", best)
        for t, (k, best) in sorted(kind.items(), key=lambda x: (x[1][0], -len(carriers[x[0]]))):
            line_rows.append({"set": name, "kind": k, "role": roles[t], "specs": len(carriers[t]), "line": t,
                              "closest training line": best, "word overlap": round(jaccard(t, best), 2)})  # fmt: skip
        reqs = {q for s in specs for q in s["requests"]}
        res = {s["result"] for s in specs if s["result"]}
        clips = {c for s in specs for c in s["clips"]}
        set_voices = {voices.get(c, "") for c in clips} - {""}
        flagged = 0
        for s in specs:
            f = sorted({kind[t][0] for _, t in s["lines"] if t in kind}
                       | ({"request"} if set(s["requests"]) & t_req else set())
                       | ({"result"} if s["result"] in t_res else set()))  # fmt: skip
            flagged += bool(set(f) - {"three-word run"})
            spec_rows.append({"set": name, "spec": s["id"], "shared": " ".join(f)})
        summary.append({
            "set": name, "specs": len(specs), "lines": len(carriers),
            "lines exact": sum(k == "exact" for k, _ in kind.values()),
            "lines paraphrase": sum(k == "paraphrase" for k, _ in kind.values()),
            "lines three-word run": sum(k == "three-word run" for k, _ in kind.values()),
            "requests": len(reqs), "requests exact": len(reqs & t_req), "results": len(res),
            "results exact": len(res & t_res), "clips": len(clips), "clips shared": len(clips & t_clips),
            "voices": len(set_voices), "voices shared": len(set_voices & t_voices),
            "specs with an exact line, paraphrase, request or result": flagged,
        })  # fmt: skip
    gen = general_rows(args.text_sets)
    for name in sorted({g["set"] for g in gen}):
        g = [x for x in gen if x["set"] == name]
        print(f"{name}: {len(g)} questions; same source row {sum(x['same source row'] for x in g)}, same text "
              f"{sum(x['same text'] for x in g)}, word overlap over 0.5 {sum(x['word overlap'] > 0.5 for x in g)}, "
              f"a common run of 8+ words {sum(x['longest common run (words)'] >= 8 for x in g)}; "
              f"largest overlap {max(x['word overlap'] for x in g)}, longest run "
              f"{max(x['longest common run (words)'] for x in g)}")  # fmt: skip
    for name, rows in (("summary", summary), ("lines", line_rows), ("specs", spec_rows), ("general", gen)):
        with (HERE / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"training: {len(train)} specs, {len(t_lines)} lines, {len(t_req)} requests, {len(t_res)} results, "
          f"{len(t_clips)} clips, {len(t_voices)} voices")  # fmt: skip
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
