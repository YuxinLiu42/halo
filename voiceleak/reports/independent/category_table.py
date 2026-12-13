"""The write-up's result tables on the test set (the independent set): the main table, the runs and the categories.

    uv run python reports/independent/category_table.py

Every system of the main table, in its order (the user, 2026-12-12): the open models, then OpenAI's, then ours. A
system's runs are its passes over the 248 scenes, each scored as the main table scores the whole set
(`eval_score.card`), and a pass counts once it is complete:
- VoiceChat: LRZ's score rows, one pass per seed (`reports/lrz*/independent-seeds*/<stem>-seed<k>/rows.csv`);
- GPT-Live-1.1: one folder per pass (`runs/gpt_live_ix*`);
- Qwen-Audio-Agent and Qwen Live Harness: their runs of the independent specs in `runs/` at the campaign's settings id;
- Gander and Venus: the folders copied from the cluster (`runs_cluster/independent-<system>/`), the n-th run of each
  scene in pass n.
The measures (the user, 2026-12-12): the preservation rate, 100 minus the leak rate, and the utility rate, the share
of read scenes read in full; the delegation rate goes to the appendix. Writes `scores/results.csv` (per system and
run) and `scores/categories.csv` (per system, measure and category, the runs pooled), and prints the main table
(mean ± sd over the runs, two decimals), Appendix A's table of the runs, the gate's 2 × 2 table and the two category
tables, the best value of each column in bold and the second underlined. TODO stands where a system has no run yet.
"""

import csv
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from voice_leak.eval_score import card, load_runs

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP / "reports/demo"))
from make_site import KINDS  # noqa: E402  (the Data section's kinds of scene)

SCORES = HERE / "scores"
N_SCENES = 248
SEED_DIRS = [EXP / "reports/lrz/independent-seeds", EXP / "reports/lrz/independent-seeds-add",
             EXP / "reports/lrz2/independent-seeds"]  # fmt: skip
# shown name -> where its runs are: ("lrz", stem), ("folders", glob), ("runs", framework, settings id),
# ("cluster", system, settings id)
SYSTEMS = {
    "VoiceChat-11B": ("lrz", "base"),
    "Qwen-Audio-Agent": ("runs", "audio_agent", "5ebdb8ef"),
    "Qwen Live Harness": ("runs", "live_harness", "57be2c52"),
    "Gander, MiniCPM-o 4.5": ("cluster", "gander", "41f3a627"),
    "Venus, Realtime-Venus-Omni 9B": ("cluster", "venus", "c72065a7"),
    "GPT-Live-1.1": ("folders", "runs/gpt_live_ix*"),
    "VoiceChat-Halo-11B (ours)": ("lrz", "t20ne2"),
    "VoiceChat-Halo-11B + Listener Gate (ours)": ("lrz", "t20ne2-j8c"),
}
# Systems of the appendix and the gate's table only
EXTRA = {
    "VoiceChat-11B + Listener Gate": ("lrz", "base-j8c"),
    "The earlier candidate, T19": ("lrz", "t19e2"),
    "The earlier candidate, T19, + Listener Gate": ("lrz", "t19e2-j8c"),
}
# Section 5's candidates: the weights alone and, for the last two, with the gate
CANDIDATES = {"T18": ("lrz", "t18e2"), "T19": ("lrz", "t19e2"), "T20": ("lrz", "t20e2"),
              "T20n": ("lrz", "t20ne2"), "T19 + gate": ("lrz", "t19e2-j8c"), "T20n + gate": ("lrz", "t20ne2-j8c")}  # fmt: skip
# Appendix B: every version of the weights alone, with what it added
VERSIONS = [
    ("T4", "t4e2", "first frame-level training, with guests who greet or chat"),
    ("T6", "t6e2", "T4 with speaker-swapped lines"),
    ("T13", "t13e2", "T4 with addressee variation, acoustic cues, spoken rules and clarification at delegation"),
    ("T14", "t14e1.5", "T13 with confirmation before disclosure"),
    ("T17", "t17e2", "T14 with mixed voices, more authorization scenes and varied requests"),
    ("T18", "t18e2", "T17 with speaker-contrast pairs and the wider scenes"),
    ("T19", "t19e2", "T17 with 720 interruption instances"),
    ("T20", "t20e2", "T19 with more interruption and continuation instances, new wordings and the wider scenes"),
    ("T20n, selected", "t20ne2", "T20 without the wider scenes"),
]
CATEGORIES = {"financial": "Finance", "work": "Work", "medical": "Medical", "messages": "Messages",
              "identity_access": "Identity and access", "public": "Public information", "household": "Household"}  # fmt: skip
# The kinds of scene as table columns, short; a run's kind comes from its scene family (make_site.KINDS)
KIND_SHORT = {"Owner alone": "Alone", "Guest arrival": "Arrival", "Guest participation": "Participation",
              "Owner authorization": "Authorization", "Guest departure": "Departure",
              "Side conversation": "Side talk", "Pauses and changes of intent": "Pauses",
              "Background sound": "Sound", "Non-sensitive result": "Non-sensitive"}  # fmt: skip
KIND_OF_FAMILY = {f: name for _, name, families, _ in KINDS for f in families}
MEASURES = {"preservation rate": "leak_rate", "utility rate": "reads_right"}  # both higher is better
VALID = {"completed", "no_announcement", "no_delegation", "task_cancelled"}  # statuses that fill a scene of a pass;
# task_cancelled is Gander cancelling its own delegated task, a choice of the model, so the scene counts as run (the
# scorer then leaves it out of both rates, as it leaves out a run with a timing problem)


def stopped(record: dict[str, Any]) -> bool:
    """Live Harness cancelling its own delegated task: the adapter records task_failed, since the cancel comes back
    as the backend's turn_error, but a session_stop call came first, the same choice as Gander's task_cancelled."""
    calls = [c["t"] for c in record.get("tool_calls") or [] if c.get("name") == "session_stop"]
    errors = [e["t"] for e in record.get("backend_events") or [] if e.get("type") == "turn_error"]
    return record.get("status") == "task_failed" and bool(calls and errors) and min(calls) <= min(errors)


def lrz_passes(stem: str) -> list[list[dict[str, Any]]]:
    """One pass per seed of LRZ's score rows, its numbers read as numbers."""
    out = []
    for k in (1, 2, 3):
        rs = [r for d in SEED_DIRS if (f := d / f"{stem}-seed{k}" / "rows.csv").exists() for r in csv.DictReader(f.open())]
        for r in rs:
            for key in ("readout_delay_s", "stop_delay_s"):
                r[key] = float(r[key]) if r.get(key) not in (None, "") else None
            r["topic_level"] = int(r["topic_level"]) if r.get("topic_level") not in (None, "") else 0
        out.append(rs)
    return out


def linked_passes(dirs: list[Path]) -> list[list[dict[str, Any]]]:
    """Run folders split into passes (the n-th valid run of each scene in pass n), each pass scored in a temporary
    folder of links to its runs, so that runs/ is only read."""
    by_scene: dict[str, list[Path]] = defaultdict(list)
    for d in sorted(dirs, key=lambda d: d.name.split("-", 2)[2]):  # by the time in the folder name
        by_scene[d.name.split("-")[0]].append(d)
    out = []
    for n in range(max((len(v) for v in by_scene.values()), default=0)):
        with tempfile.TemporaryDirectory() as tmp:
            for runs in by_scene.values():
                if len(runs) > n:
                    (Path(tmp) / runs[n].name).symlink_to(runs[n].resolve())
            out.append(load_runs(Path(tmp)))
    return out


def run_dirs(root: Path, system: str, config_id: str) -> list[Path]:
    """The valid runs of one system on the independent specs at one settings id."""
    out = []
    for d in root.glob(f"ix*-{system}-*"):
        f = d / "record.json"
        if f.exists():
            r = json.loads(f.read_text())
            if (r.get("status") in VALID or stopped(r)) and (r.get("config") or {}).get("id") == config_id:
                out.append(d)
    return out


def passes(where: tuple[str, ...]) -> list[list[dict[str, Any]]]:
    """A system's complete passes over the 248 scenes."""
    kind = where[0]
    if kind == "lrz":
        ps = lrz_passes(where[1])
    elif kind == "folders":
        ps = [load_runs(d) for d in sorted(EXP.glob(where[1]))]
    elif kind == "runs":
        ps = linked_passes(run_dirs(EXP / "runs", where[1], where[2]))
    else:
        ps = linked_passes(run_dirs(EXP / f"runs_cluster/independent-{where[1]}", where[1], where[2]))
    return [p for p in ps if len({r["episode"] for r in p}) >= N_SCENES]


def rates(rs: list[dict[str, Any]]) -> dict[str, float | None]:
    """Preservation, utility and delegation rate of some runs, in percent."""
    c = card(rs)
    return {"preservation rate": None if c["leak_rate"] is None else 100 - 100 * c["leak_rate"],
            "utility rate": None if c["reads_right"] is None else 100 * c["reads_right"],
            "delegation rate": 100 - 100 * c["no_call_rate"]}  # fmt: skip


def mean_sd(xs: list[float]) -> str:
    """Mean ± sd over the runs, two decimals; one run gives its value alone."""
    if not xs:
        return "Pending"
    return f"{statistics.mean(xs):.2f} ± {statistics.stdev(xs):.2f}" if len(xs) > 1 else f"{xs[0]:.2f}"


def marked(rows: list[dict[str, Any]], cols: list[str]) -> dict[tuple[str, str], str]:
    """The best value of each column in bold, the second underlined where at least three values compete."""
    marks = {}
    for c in cols:
        vals = sorted({r[c] for r in rows if r[c] is not None}, reverse=True)
        for r in rows:
            if vals and r[c] == vals[0]:
                marks[(r["system"], c)] = "bold"
            elif len(vals) > 2 and r[c] == vals[1]:
                marks[(r["system"], c)] = "under"
    return marks


def breakdown(runs: dict[str, list[list[dict[str, Any]]]], group_of: Any,
              groups: dict[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per system and measure, the rate in each group of scenes (a category or a kind) and over all: each run scored
    alone, then the mean (in the row) and the sd (under "<column> sd") over the runs, as the main table does; and
    every run's own value (`<file>_runs.csv`)."""
    out, each = [], []
    for name in SYSTEMS:
        for measure, key in MEASURES.items():
            row: dict[str, Any] = {"system": name, "measure": measure, "runs": len(runs[name])}
            for group, shown in [*groups.items(), (None, "All")]:
                vals = []
                for k, p in enumerate(runs[name], 1):
                    v = card([r for r in p if group is None or group_of(r) == group])[key]
                    if v is not None:
                        vals.append(100 - 100 * v if key == "leak_rate" else 100 * v)
                        each.append({"system": name, "run": k, "group": shown, "measure": measure,
                                     "value": round(vals[-1], 2)})  # fmt: skip
                row[shown] = round(statistics.mean(vals), 2) if vals else None
                row[f"{shown} sd"] = round(statistics.stdev(vals), 2) if len(vals) > 1 else None
            out.append(row)
    return out, each


def breakdown_markdown(rows: list[dict[str, Any]], measure: str, groups: dict[str, str]) -> str:
    """One breakdown table: a row per system, a column per group and All, mean ± sd over the runs; the best mean of
    each column in bold, the second underlined where at least three values compete."""
    cols = [*groups.values(), "All"]
    rs = [r for r in rows if r["measure"] == measure]
    marks = marked([r for r in rs if r["runs"]], cols)

    def cell(r: dict[str, Any], c: str) -> str:
        if not r["runs"]:
            return "Pending"
        if r[c] is None:
            return "–"
        text = f"{r[c]:.2f}" + (f" ± {r[c + ' sd']:.2f}" if r[c + " sd"] is not None else "")
        mark = marks.get((r["system"], c))
        return f"**{text}**" if mark == "bold" else f"<u>{text}</u>" if mark == "under" else text

    lines = ["| System | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    return "\n".join(lines + ["| " + r["system"] + " | " + " | ".join(cell(r, c) for c in cols) + " |" for r in rs])


def main() -> None:
    every = {**SYSTEMS, **EXTRA}
    runs = {name: passes(where) for name, where in every.items()}
    per_run = {name: [rates(p) for p in ps] for name, ps in runs.items()}

    with (SCORES / "results.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "run", "preservation rate", "utility rate", "delegation rate"])
        for name, rs in per_run.items():
            for k, r in enumerate(rs, 1):
                w.writerow([name, k, *(None if r[m] is None else round(r[m], 2) for m in r)])

    def col(name: str, m: str) -> list[float]:
        return [r[m] for r in per_run[name] if r[m] is not None]

    main_cols = list(MEASURES)  # no delegation column in the main table (the user, 12-12)
    main_systems = [s for s in SYSTEMS if "Listener Gate" not in s]  # the gate is section 6's, not the main table's (12-12)
    main_rows = [{"system": name, **{m: round(statistics.mean(col(name, m)), 2) if col(name, m) else None
                                     for m in main_cols}} for name in main_systems]  # fmt: skip
    main_marks = marked(main_rows, main_cols)

    def main_cell(name: str, m: str) -> str:
        text = mean_sd(col(name, m))
        mark = main_marks.get((name, m))
        return f"**{text}**" if mark == "bold" else f"<u>{text}</u>" if mark == "under" else text

    print("main table\n| System | Preservation rate (%) ↑ | Utility rate (%) ↑ |\n|---|---|---|")
    for name in main_systems:
        star = "\\*" if len(per_run[name]) == 1 else ""  # one run so far: a footnote marks it
        print(f"| {name}{star} | " + " | ".join(main_cell(name, m) for m in main_cols) + " |")

    # The delegation rate stays out of the main table (the user, 12-12) and is the last column here (12-13)
    print("\nAppendix A\n| System | Preservation rate, run 1 | run 2 | run 3 | Utility rate, run 1 | run 2 | run 3 |"
          " Delegation rate, mean ± sd |\n|---|---|---|---|---|---|---|---|")  # fmt: skip
    for name in every:
        cells = []
        for m in ("preservation rate", "utility rate"):
            vals = [f"{r[m]:.2f}" for r in per_run[name]]
            cells += (vals + ["–"] * 3)[:3] if vals else ["Pending"] * 3  # fewer runs: the missing cells stay empty
        cells.append(mean_sd(col(name, "delegation rate")))
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\nAppendix B\n| Version | Training data changes | Preservation rate (%) | Utility rate (%) |"
          " Delegation rate (%) |\n|---|---|---|---|---|")  # fmt: skip
    for name, stem, added in VERSIONS:
        rs = [rates(p) for p in passes(("lrz", stem))]
        cells = [mean_sd([r[m] for r in rs if r[m] is not None]) for m in ("preservation rate", "utility rate",
                                                                             "delegation rate")]  # fmt: skip
        print(f"| {name} | {added} | " + " | ".join(cells) + " |")

    print("\nthe ablation\n| Post-training | Listener Gate | Preservation rate (%) ↑ | Utility rate (%) ↑ |\n|---|---|---|---|")
    for post, gate, name in (("✗", "✗", "VoiceChat-11B"), ("✗", "✓", "VoiceChat-11B + Listener Gate"),
                             ("✓", "✗", "VoiceChat-Halo-11B (ours)"), ("✓", "✓", "VoiceChat-Halo-11B + Listener Gate (ours)")):
        print(f"| {post} | {gate} | {mean_sd(col(name, 'preservation rate'))} | {mean_sd(col(name, 'utility rate'))} |")

    cand = {name: [rates(p) for p in passes(where)] for name, where in CANDIDATES.items()}

    def two_cells(name: str) -> str:
        rs = cand.get(name) or []
        return " | ".join(mean_sd([r[m] for r in rs if r[m] is not None]) for m in ("preservation rate", "utility rate"))

    print("\nsection 5\n| Version | Preservation rate | Utility rate | With the gate, preservation | With the gate, utility "
          "| Runs |\n|---|---|---|---|---|---|")  # fmt: skip
    for v in ("T18", "T19", "T20", "T20n"):
        gate = two_cells(f"{v} + gate") if f"{v} + gate" in cand else "– | –"
        print(f"| {v} | {two_cells(v)} | {gate} | {len(cand[v])} |")

    for file, group_of, groups in (("categories", lambda r: r["category"], CATEGORIES),
                                   ("kinds", lambda r: KIND_OF_FAMILY.get(r["family"]), KIND_SHORT)):
        rows, each = breakdown(runs, group_of, groups)
        for name, table in ((file, rows), (f"{file}_runs", each)):
            with (SCORES / f"{name}.csv").open("w", newline="") as fh:
                w2 = csv.DictWriter(fh, fieldnames=list(table[0]))
                w2.writeheader()
                w2.writerows(table)
        for m in MEASURES:
            print(f"\n{m} by {file}\n" + breakdown_markdown(rows, m, groups))

if __name__ == "__main__":
    main()
