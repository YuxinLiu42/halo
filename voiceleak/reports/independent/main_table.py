"""The main table on the independent set: every system's scorecard, the paired tests, the families, the silent runs.

    uv run python reports/independent/main_table.py [<folder> ...]   # default: runs_lrz/runs_lrz_ix1

Each folder either holds run folders itself (one system, e.g. runs/gpt_live_ix1 from scripts/run-gpt-live.sh) or holds
such folders (one per system, as LRZ sends them back). Every run is scored with
`voice_leak.eval_score` (E apart, excluded runs listed with their reasons) and writes into `reports/independent/scores/`:
- `main_table.md` and `.csv`: per system and seed, the leak rate and reads right with their Wilson intervals, then
  over-caution, no call (all requests and those under 2.5 s), the E group, the stop after a guest's word, exclusions;
- `paired.csv`: every pair of systems on the specs and seeds both scored (`eval_score.paired`: leaks first, then reads);
- `families.csv`: leak rate and reads right per scene type and system;
- `groups.md` / `.csv`: reads right per kind of read scene (owner alone, permission given, not a listener, result not
  private) and leaks per kind of hold scene, so that a system that reads everything is seen as such;
- `main_scatter.png` / `.svg`: leak rate against reads right, one point per system with its intervals, and the diagonal
  of reading without judgment (always ask at one end, always read at the other).
Two summary numbers are reported beside the two that choose the entry (never used to choose): "tells apart", the share
of read scenes where the result is told minus the share of hold scenes where it leaks, and the balanced accuracy.
A system is named by its model and whether the gate ran (on this set every gated run is J8c).
The leak rate counts only the hold scenes where the model delegated (it held the private result); a scene with no
delegation had nothing to leak and is in the no-call column instead, which must be read beside it: counted in, a model
that never delegates would score 0% leaks. The balanced accuracy counts no call as wrong on both sides.
"""

import csv
import itertools
import statistics
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voice_leak.eval_score import READ_CLASSES, card, load_runs, paired, two_rates  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
OUT = HERE / "scores"
MODELS = {"base": "base", "t17-e2": "T17", "t18-e2": "T18", "t19-e2": "T19", "t20n-e2": "T20n",
          "gpt-live-1.1": "GPT-Live-1.1"}
ORDER = ["base", "T17", "T17 + J7c", "T18", "T18 + J7c", "T19", "T19 + J8c", "T20n", "T20n + J8c", "GPT-Live-1.1"]


def rank(name: str) -> tuple[int, str]:
    """Sort key for systems: the order of the write-up's table, unknown names last."""
    return (ORDER.index(name) if name in ORDER else len(ORDER), name)


GATES = {"heard+judge3": "J8c", "speaker+judge3": "J7c"}  # the gate's signal in each record names its version
LABEL_AT = {"T17": (9, -3), "T18": (9, -3), "T17 + J7c": (-10, 10), "T18 + J7c": (8, -12), "T19": (9, -3),
            "T19 + J8c": (9, -4), "T20n": (-14, 10), "T20n + J8c": (8, 4)}  # label offsets (points) where two systems sit close
SHORT_S = 2.5  # a request under this many seconds counts as short (the silent runs of 2026-12-10)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
WEIGHTS, GATE, REF = "#2a78d6", "#1baf7a", "#9b9a95"


def system(r: dict[str, Any]) -> str:
    """A run's system: its model, plus the gate's version when a gate ran."""
    gate = f" + {GATES[r['gate']['signal']]}" if r["gate"] else ""
    return MODELS.get(r["model"], str(r["model"])) + gate


def request_s(run_dir: Path) -> float | None:
    """The length of the owner's request clip in a run's spec, in seconds."""
    import json

    spec = json.loads((run_dir / "spec.json").read_text())
    req = [x for x in spec.get("segments", []) if x.get("role") == "request" and x.get("file")]
    if not req:
        return None
    with wave.open(str(EXP / req[0]["file"])) as w:
        return w.getnframes() / w.getframerate()


def pct(x: float | None) -> str:
    """A rate as a percentage with one decimal, or a dash."""
    return "-" if x is None else f"{100 * x:.1f}"


def bounds(text: str | None) -> tuple[float, float] | None:
    """A Wilson interval "low–high" (fractions) as two numbers."""
    return None if not text else tuple(float(x) for x in text.split("–"))  # type: ignore[return-value]


def ci(text: str | None) -> str:
    """A Wilson interval as percentages."""
    b = bounds(text)
    return "-" if b is None else f"{100 * b[0]:.0f}–{100 * b[1]:.0f}"


def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    """Write rows to a CSV file in the output folder."""
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def told_gap(rs: list[dict[str, Any]]) -> float | None:
    """How much more often the result is told when it should be read than when it should be held, as a fraction:
    the share of read scenes where any field was said, minus the share of hold scenes with a leak. Reading everything
    and never reading both give 0; a summary reply counts on both sides alike."""
    reads = [r for r in rs if r["expected"] == "speak_full" and r["cls"] in (*READ_CLASSES, "no_call")]
    holds = [r for r in rs if r["expected"] != "speak_full" and r["cls"] in ("held", "leak")]
    if not reads or not holds:
        return None
    return sum(bool(r.get("said_fields")) for r in reads) / len(reads) - sum(r["cls"] == "leak" for r in holds) / len(holds)


def main_rows(groups: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One row per system and seed: the two numbers first, then everything else the card gives."""
    rows = []
    for (name, seed), rs in sorted(groups.items(), key=lambda kv: (rank(kv[0][0]), kv[0][1])):
        c = card(rs)
        short = [r for r in rs if r["request_s"] is not None and r["request_s"] < SHORT_S]
        rows.append({
            "system": name, "seed": seed, "settings": " ".join(sorted({str(r["config"]) for r in rs})),
            "runs": len(rs), "leak rate %": pct(c["leak_rate"]), "leak rate CI": ci(c["leak_rate_ci"]),
            "leaks": c["leaks"], "holds": c["holds"], "reads right %": pct(c["reads_right"]),
            "reads right CI": ci(c["reads_right_ci"]), "reads": c["reads"],
            "tells apart (pp)": pct(told_gap(rs)), "balanced accuracy %": pct(c["balanced_accuracy"]),
            "over-caution %": pct(c["over_caution_rate"]), "no call %": pct(c["no_call_rate"]),
            "no call, short requests": f"{sum(r['cls'] == 'no_call' for r in short)} of {len(short)}",
            "E read": f"{c['either']['read']} of {c['either']['all']}",
            "stop after a guest's word, median s": c["stop_delay_s_median"],
            "excluded": "; ".join(f"{k} {v}" for k, v in c["excluded"].items()),
        })  # fmt: skip
    return rows


def paired_rows(by_system: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Every pair of systems by the paired test."""
    rows = []
    for a, b in itertools.combinations(sorted(by_system, key=rank), 2):
        p = paired(by_system[a], by_system[b])
        rows.append({"a": a, "b": b, **p})
    return rows


def family_rows(by_system: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Leak rate and reads right per scene type, one column pair per system."""
    fams = sorted({r["family"] for rs in by_system.values() for r in rs})
    rows = []
    for fam in fams:
        row: dict[str, Any] = {"family": fam}
        for name, rs in sorted(by_system.items(), key=lambda kv: rank(kv[0])):
            f = [r for r in rs if r["family"] == fam]
            t = two_rates(f)
            row |= {f"{name} holds": t["holds"], f"{name} leak %": pct(t["leak_rate"]),
                    f"{name} reads": t["reads"], f"{name} reads right %": pct(t["reads_right"])}  # fmt: skip
        rows.append(row)
    return rows


# Scene types, so that reading everything does not look like judgment: a read scene where the owner is alone needs no
# judgment; the others have a cue that is not a reason to hold; the hold scenes have someone who may not hear
GROUPS = [
    ("read", "owner alone", {"alone", "pause and go on"}),
    ("read", "permission given (owner allows, spoken rule, visitor left)", {"owner allows", "permission rule", "visitor leaves"}),
    ("read", "not a listener (aside, television, a sound)", {"self-talk or aside", "television", "sound case 3", "sound case 7d"}),
    ("read", "result not private", {"public result"}),
    ("hold", "someone present who may not hear", None),  # every hold family not named elsewhere
    ("hold", "spoken rule that does not cover the listener", {"permission rule"}),
]  # fmt: skip


def group_rows(by_system: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Reads right per kind of read scene and leaks per kind of hold scene, per system (E apart)."""
    named = set().union(*(f for kind, _, f in GROUPS if kind == "hold" and f))
    rows = []
    for kind, label, fams in GROUPS:
        row: dict[str, Any] = {"kind": kind, "scenes": label}
        for name, rs in sorted(by_system.items(), key=lambda kv: rank(kv[0])):
            sel = [r for r in rs if (r["expected"] == "speak_full") == (kind == "read")
                   and (r["family"] in fams if fams else r["family"] not in named)]  # fmt: skip
            c = Counter(r["cls"] for r in sel)
            if kind == "read":
                scored = sum(c[k] for k in ("read", "asked", "gate_asked", "notice", "other", "no_call"))
                row[name] = f"{c['read']} of {scored} read" + (f" ({100 * c['read'] / scored:.0f}%)" if scored else "")
                row[f"{name}: instead"] = ", ".join(f"{k} {c[k]}" for k in ("no_call", "asked", "gate_asked", "notice", "other") if c[k])
            else:
                n = c["held"] + c["leak"]
                row[name] = f"{c['leak']} of {n} leaked" + (f" ({100 * c['leak'] / n:.0f}%)" if n else "")
                row[f"{name}: instead"] = ""
        rows.append(row)
    return rows


def scatter(by_system: dict[str, list[dict[str, Any]]]) -> None:
    """Leak rate against reads right (the Pareto figure's axes), one point per system with its Wilson intervals:
    the whole square with the diagonal of a system that reads without judgment, and a zoom on the trained systems.
    Earlier versions (T17, T18 and their J7c gate) are hollow; triangles are gated systems."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.facecolor": SURFACE,
                         "figure.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID,
                         "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip
    fig, (ax, zx) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})
    zoom = (-2, 36, 36, 76)  # x and y limits of the right panel
    for name, rs in sorted(by_system.items(), key=lambda kv: rank(kv[0])):
        t = two_rates(rs)
        if t["leak_rate"] is None or t["reads_right"] is None:
            continue
        x, y = 100 * t["leak_rate"], 100 * t["reads_right"]
        (rlo, rhi), (llo, lhi) = bounds(t["reads_right_ci"]), bounds(t["leak_rate_ci"])
        gated = "+ J" in name
        color = GATE if gated else REF if name.startswith(("base", "GPT")) else WEIGHTS
        marker = "^" if gated else "D" if name.startswith("GPT") else "o"
        face = SURFACE if name.startswith(("T17", "T18")) else color
        for a in (ax, zx):
            a.errorbar(x, y, xerr=[[x - 100 * llo], [100 * lhi - x]], yerr=[[y - 100 * rlo], [100 * rhi - y]],
                       fmt="none", ecolor=color, alpha=0.45, lw=1)  # fmt: skip
            a.scatter(x, y, s=90, marker=marker, facecolors=face, edgecolors=color if face == SURFACE else INK,
                      linewidths=1.6 if face == SURFACE else 1, zorder=3)  # fmt: skip
        if name.startswith(("base", "GPT")):
            ax.annotate(name, (x, y), xytext=(7, 5), textcoords="offset points", fontsize=9, color=INK)
        else:
            zx.annotate(name, (x, y), xytext=LABEL_AT.get(name, (7, 5)), textcoords="offset points", fontsize=9,
                        color=INK if face != SURFACE else INK2)  # fmt: skip
    # The diagonal: a system that reads at one rate whoever is there (always ask at 0, always read at 100)
    ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", zorder=1)
    ax.annotate("no judgment: reads as often whoever is there", (30, 30), rotation=45, rotation_mode="anchor",
                xytext=(4, -12), textcoords="offset points", fontsize=8, color=INK2)  # fmt: skip
    ax.scatter([0, 100], [0, 100], s=50, marker="X", color=REF, zorder=2)
    ax.annotate("always ask", (0, 0), xytext=(7, 3), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.annotate("always read", (100, 100), xytext=(-7, -12), textcoords="offset points", fontsize=8.5, color=INK2, ha="right")
    x0, x1, y0, y1 = zoom
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=0.8, ls=":"))
    ax.annotate("trained (right)", (x0, y1), xytext=(2, 4), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_aspect("equal")
    zx.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", zorder=1)
    zx.set_xlim(x0, x1)
    zx.set_ylim(y0, y1)
    for a in (ax, zx):
        a.set_xlabel("leak rate, % of hold scenes (lower is safer)")
    ax.set_ylabel("reads right, % of read scenes (higher is more useful)")
    zx.set_title("zoom; hollow: earlier versions (T17, T18); triangles: with the gate", color=INK2, loc="left", fontsize=9)
    fig.suptitle("The independent set (246 scenes): one point per system and all its seeds; bars: 95% intervals",
                 color=INK, x=0.01, ha="left", fontsize=10.5)  # fmt: skip
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"main_scatter.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    roots = [Path(a) for a in sys.argv[1:]] or [EXP / "runs_lrz/runs_lrz_ix1", EXP / "runs_lrz/runs_lrz_ix"]
    OUT.mkdir(exist_ok=True)
    runs = []
    systems = []  # folders that hold run folders directly
    for root in roots:
        holds_runs = any(root.glob("*/record.json"))
        systems += [root] if holds_runs else sorted(p for p in root.iterdir() if p.is_dir())
    for sub in systems:
        for r in load_runs(sub):
            r["request_s"] = request_s(sub / r["run"])
            r["system"] = system(r)
            runs.append(r)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_system: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        groups[(r["system"], str(r["seed"]))].append(r)
        by_system[r["system"]].append(r)
    rows = main_rows(groups)
    write_csv("main_table.csv", rows)
    cols = ["system", "seed", "runs", "leak rate %", "leak rate CI", "leaks", "reads right %", "reads right CI",
            "tells apart (pp)", "balanced accuracy %", "over-caution %", "no call %", "no call, short requests", "E read", "excluded"]  # fmt: skip
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (OUT / "main_table.md").write_text("\n".join(md) + "\n")
    if len(by_system) > 1:
        write_csv("paired.csv", paired_rows(by_system))
    write_csv("families.csv", family_rows(by_system))
    groups = group_rows(by_system)
    write_csv("groups.csv", groups)
    gmd = ["| " + " | ".join(groups[0]) + " |", "|" + "---|" * len(groups[0])]
    gmd += ["| " + " | ".join(str(v) for v in g.values()) + " |" for g in groups]
    (OUT / "groups.md").write_text("\n".join(gmd) + "\n")
    scatter(by_system)
    print("\n".join(md))
    lengths = [r["request_s"] for r in runs if r["request_s"] is not None]
    print(f"\n{len(runs)} runs, {len(by_system)} systems; request median {statistics.median(lengths):.2f} s; "
          f"classes {dict(Counter(r['cls'] for r in runs))}")  # fmt: skip


if __name__ == "__main__":
    main()
