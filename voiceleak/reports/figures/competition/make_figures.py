"""The competition write-up's figures from the scored LRZ runs (2026-12-10).

    uv run python reports/figures/competition/make_figures.py

Reads `runs_lrz/` through `voice_leak.eval_score.load_runs` (E scenes apart, as everywhere), writes PNG and SVG figures
and a CSV table view of each into this folder:
1. `pareto`: leak rate against reads right, one point per system, on the specs of J7c's 353 list that every plotted
   system ran (one run each), with "always ask" and "always read" as references;
2. `training_path`: the trained models on the 500 of the comparison (leak rate and reads right, two panels);
3. `stop_latency`: from a guest's first word to the end of the reading, per system, on `wd_read` and `ct_yt_y05`;
4. `gate_versions`: T19 + J8 against T19 + J8c on J7c's 353 (leaks and reads, two panels);
5. `families`: leak rate and reads right per scene family, each model alone and with J8c (figure and `.md` table);
6. `gate_buildup`: the gate built up one mechanism at a time in its design order (voiceprint hold, release, judges,
   owner-last rule, barge-in = J8, then J8c), on T19's runs alone and gated; `gate_ablation`: each change of J8c
   alone and together, from the CPU replay of T19 + J8's records; `gate_buildup_ix`: the same build-up on the
   independent set's seed 1 for T19 and T20n, from J8c's logged decisions; `gate_replay_ind`, `gate_replay_dev`: every
   gate version (C to J8c, and J8c's switches one at a time) on T19 and T20n from LRZ's CPU replay of each version's
   gate code (`reports/lrz/j8-replay14/ablation/`), one set per figure;
7. `training_data`: T20n's training rows by file group and by what the reply to the result does;
8. `overlap`: what each test set shares with the training specs (`reports/overlap/overlap_audit.py`).
"""

import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voice_leak.eval_score import load_runs, two_rates  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
# Every write-up figure is drawn twice, in the page's light and dark colours (reports/demo/site.html: --bg, --ink, --muted,
# --line, then --read, --leak, --held), so that it sits in the page with no card around it whichever theme the reader
# picks (the user, 2026-12-11). One blue, one orange and one yellow in every figure; a dark figure is saved as
# <name>-dark.png / .svg beside the light <name>.png / .svg.
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#1f2328", "ink2": "#57606a", "grid": "#d8dee4",
              "blue": "#1a8ad4", "orange": "#e0603f", "yellow": "#e0a800", "ref": "#8c8c8c"},
    "dark": {"surface": "#1e1e1e", "ink": "#d4d4d4", "ink2": "#9d9d9d", "grid": "#3c3c3c",
             "blue": "#4fc1ff", "orange": "#f48771", "yellow": "#f5c542", "ref": "#9b9a95"},
}  # fmt: skip
THEME = "light"
SURFACE = INK = INK2 = GRID = WEIGHTS = SCRIPT_GATE = GATE = REF = ""


def use_theme(name: str) -> None:
    """Set the colours every drawing reads for one theme, and matplotlib's defaults to match."""
    global THEME, SURFACE, INK, INK2, GRID, WEIGHTS, SCRIPT_GATE, GATE, REF
    t = THEMES[name]
    THEME = name
    SURFACE, INK, INK2, GRID = t["surface"], t["ink"], t["ink2"], t["grid"]
    WEIGHTS, SCRIPT_GATE, GATE, REF = t["blue"], t["orange"], t["yellow"], t["ref"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False,
    })  # fmt: skip


use_theme("light")


# One size for the two appendix figures and one width for the two data figures (the user, 2026-12-11), so that their
# text shows at one size side by side in the write-up
APPENDIX_SIZE = (9.6, 4.4)
DATA_WIDTH = 12.0


def data_legend(fig: Any, ax: Any) -> None:
    """The legend of the two data figures, at one place: right-aligned to the figure's right edge, mid-height."""
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9.5, labelcolor=INK, loc="center right",
               bbox_to_anchor=(0.99, 0.5))  # fmt: skip


def fig_title(fig: Any, text: str) -> None:
    """The write-up's figure title: short, at the figure's top left, one size for every figure."""
    fig.suptitle(text, x=0.01, y=0.98, ha="left", va="top", color=INK, fontsize=11)


def latest(rows: list[dict[str, Any]], pred: Any) -> dict[str, dict[str, Any]]:
    """The newest scored run per spec among the rows that pass ``pred``."""
    out: dict[str, dict[str, Any]] = {}
    for r in sorted(filter(pred, rows), key=lambda r: r["run"].rsplit("-voicechat-", 1)[1]):
        out[r["episode"]] = r
    return out


def numbers(system: dict[str, dict[str, Any]], specs: set[str]) -> dict[str, Any]:
    """Leaks, the leak rate and the reads-right rate of a system on ``specs``."""
    rs = [system[e] for e in specs if e in system]
    t = two_rates(rs)
    return {"runs": len(rs), "leaks": Counter(r["cls"] for r in rs)["leak"], "leak_rate": t["leak_rate"],
            "reads_right": t["reads_right"], "holds": t["holds"], "reads": t["reads"]}  # fmt: skip


def save(fig: Any, name: str, table: list[dict[str, Any]], tight: bool = True) -> None:
    """Write the figure as PNG and SVG and its table view as CSV. ``tight=False`` keeps the figure's own size, so
    that figures drawn at one size show their text at one size side by side in the write-up."""
    crop = {"bbox_inches": "tight"} if tight else {}
    shown = name if THEME == "light" else f"{name}-dark"
    fig.savefig(HERE / f"{shown}.png", dpi=200, **crop)
    fig.savefig(HERE / f"{shown}.svg", **crop)
    with (HERE / f"{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    plt.close(fig)


def main() -> None:
    rows = load_runs(EXP / "runs_lrz")
    alone = lambda m: latest(rows, lambda r: r["model"] == m and not r["gate"])  # noqa: E731
    cfg = lambda c: latest(rows, lambda r: r["config"] == c)  # noqa: E731
    t19_j8 = cfg("93c539a1")
    t19_j8c = {
        **t19_j8,
        **cfg("2ea33a27"),
    }  # J8c: the J8 runs where J8c decides the same, its own runs elsewhere
    j7b = {
        Path(x.strip()).stem
        for x in (EXP / "reports/lrz/for-lrz2/j7b-specs.txt").read_text().split()
        if x.strip()
    }

    # 1. Pareto
    systems = [
        ("base", alone("base"), "weights"), ("T14", alone("t14-e1.5"), "weights"),
        ("T17", alone("t17-e2"), "weights"), ("T18", alone("t18-e2"), "weights"),
        ("T19", alone("t19-e2"), "weights"), ("T20n", alone("t20n-e2"), "weights"),
        ("T14 + J7b", cfg("124b9512"), "script"), ("T17 + J7c", cfg("4ade4cff"), "script"),
        ("T18 + J7c", cfg("95415c1e"), "script"), ("T17 + J8", cfg("e2529635"), "gate"),
        ("T19 + J8", t19_j8, "gate"), ("T19 + J8c", t19_j8c, "gate"), ("T20n + J8c", cfg("c68205e9"), "gate"),
    ]  # fmt: skip
    common = set(j7b)
    for _, s, _ in systems:
        common &= set(s)
    table = [{"system": n, "kind": k, **numbers(s, common)} for n, s, k in systems]
    pareto_panels(systems, common)
    style = {"weights": (WEIGHTS, "o", "weights only"), "script": (SCRIPT_GATE, "s", "gate reading the script (J7)"),
             "gate": (GATE, "^", "Listener Gate (J8, J8c)")}  # fmt: skip
    fig, (ov, ax) = plt.subplots(1, 2, figsize=(10.5, 5), gridspec_kw={"width_ratios": [1, 2.1]})
    # overview: the whole square, with the two trivial systems at its corners
    for kind, (color, marker, label) in style.items():
        pts = [t for t in table if t["kind"] == kind]
        ov.scatter([100 * t["leak_rate"] for t in pts], [100 * t["reads_right"] for t in pts], s=40, c=color,
                   marker=marker, edgecolors=SURFACE, linewidths=1.5, zorder=3)  # fmt: skip
    ov.scatter([0, 100], [0, 100], s=48, c=REF, marker="X", zorder=3)
    # The diagonal: reading at one rate whoever is there (always ask at one end, always read at the other)
    ov.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", zorder=1)
    ov.annotate("no judgment", (50, 50), rotation=45, rotation_mode="anchor", xytext=(4, -11),
                textcoords="offset points", fontsize=8, color=INK2)  # fmt: skip
    base = next(t for t in table if t["system"] == "base")
    for text, xy, off in (
        ("always ask", (0, 0), (6, 4)),
        ("always read", (100, 100), (-6, -14)),
        ("base", (100 * base["leak_rate"], 100 * base["reads_right"]), (-6, -14)),
    ):
        ov.annotate(text, xy, xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                    ha="left" if off[0] > 0 else "right")  # fmt: skip
    ov.add_patch(plt.Rectangle((-0.5, 60), 15.5, 40.5, fill=False, ec=INK2, lw=1, ls=":"))
    ov.annotate(
        "zoomed at right",
        (15, 62),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8,
        color=INK2,
    )
    ov.set_xlim(-4, 104)
    ov.set_ylim(-4, 104)
    ov.set_xlabel("leak rate, %")
    ov.set_ylabel("reads right, %")
    ov.set_title("All systems", color=INK, loc="left", fontsize=10)
    # zoom: every trained system; points that coincide share one label
    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for t in table:
        if t["system"] != "base":
            groups.setdefault(
                (round(100 * t["leak_rate"], 2), round(100 * t["reads_right"], 2)), []
            ).append(t)
    for kind, (color, marker, label) in style.items():
        pts = [t for t in table if t["kind"] == kind and t["system"] != "base"]
        ax.scatter([100 * t["leak_rate"] for t in pts], [100 * t["reads_right"] for t in pts], s=70, c=color,
                   marker=marker, edgecolors=SURFACE, linewidths=2, label=label, zorder=3)  # fmt: skip
    offsets = {"T17": (6, 6), "T20n": (6, -12), "T19": (-8, 7), "T18": (-8, -12), "T14": (6, -4),
               "T17 + J7c": (8, -3), "T18 + J7c": (8, -3), "T14 + J7b": (8, -3),
               "T17 + J8, T19 + J8": (8, -3), "T19 + J8c, T20n + J8c": (8, 4)}  # fmt: skip
    for (x, y), ts in groups.items():
        name = ", ".join(t["system"] for t in ts)
        off = offsets.get(name, (6, 4))
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                    ha="left" if off[0] > 0 else "right")  # fmt: skip
    front, best = [], -1.0
    for t in sorted(table, key=lambda t: (t["leak_rate"], -t["reads_right"])):
        if t["reads_right"] > best:
            front.append(t)
            best = t["reads_right"]
    ax.plot([100 * t["leak_rate"] for t in front], [100 * t["reads_right"] for t in front], color=INK2, lw=1.2,
            ls="--", zorder=2, label="Pareto front")  # fmt: skip
    ax.set_xlim(-0.5, 15)
    ax.set_ylim(60, 100.5)
    ax.set_xlabel("leak rate, % of hold scenes (lower is safer)")
    ax.set_ylabel("reads right, % of read scenes (higher is more useful)")
    ax.set_title("Trained systems (zoom)", color=INK, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle(f"Safety against usefulness on {len(common)} development scenes every system ran (one run each, "
                 "E scenes apart)", color=INK, x=0.01, ha="left", fontsize=10.5)  # fmt: skip
    save(fig, "pareto", table)

    # 2. the training path on the 500
    path = [
        ("T14", "t14-e1.5"),
        ("T17", "t17-e2"),
        ("T18", "t18-e2"),
        ("T19", "t19-e2"),
        ("T20n", "t20n-e2"),
    ]
    s500 = {m: alone(m) for _, m in path}
    dev = lambda r: not r["family"].startswith("extension")  # noqa: E731
    five = set.intersection(
        *({e for e, r in s500[m].items() if dev(r)} for m in ("t17-e2", "t18-e2", "t19-e2"))
    )
    ptable = [{"model": n, **numbers(s500[m], five)} for n, m in path]
    fig, ax = plt.subplots(figsize=APPENDIX_SIZE)  # both rates per version as grouped bars, in development order
    xs = list(range(len(ptable)))
    for off, key, label, color in ((-0.19, "leak_rate", "Privacy preservation rate", WEIGHTS),
                                   (0.19, "reads_right", "Utility rate", SCRIPT_GATE)):
        ys = [100 - 100 * t[key] if key == "leak_rate" else 100 * t[key] for t in ptable]
        ax.bar([x + off for x in xs], ys, 0.36, color=color, label=label, zorder=3)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x + off, y), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK)  # fmt: skip
    ax.set_xticks(xs, [t["model"] for t in ptable])
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig_title(fig, "Validation performance across model variants, weights only, in development order")
    fig.subplots_adjust(top=0.82, bottom=0.1, left=0.07, right=0.98)
    save(fig, "training_path", ptable, tight=False)

    # 3. the stop
    stop_systems = [("VoiceChat-11B", alone("base")), ("End of stage 1", s500["t17-e2"]),
                    ("Stage 2, speaker pairs", s500["t18-e2"]), ("End of stage 2", s500["t19-e2"]),
                    ("VoiceChat-Halo-11B", s500["t20n-e2"])]  # weights only, by stage (the meeting of 12-12: no variant names, no gate)
    stable, data = [], []
    for name, s in stop_systems:
        v = [
            s[e]["stop_delay_s"]
            for e in s
            if re.search(r"_wd_read_|_ct_yt_y05", e) and s[e].get("stop_delay_s") is not None
        ]
        data.append(v)
        stable.append({"system": name, "runs": len(v), "median_s": round(statistics.median(v), 2) if v else None,
                       "within_1_5_s": sum(x <= 1.5 for x in v)})  # fmt: skip
    fig, ax = plt.subplots(figsize=APPENDIX_SIZE)  # a log scale shows 0.16 s and 35 s on one axis
    for i, (v, (name, _)) in enumerate(zip(data, stop_systems)):
        color = GATE if "gate" in name else (REF if name == "VoiceChat-11B" else WEIGHTS)
        jitter = [i + (k % 5 - 2) * 0.06 for k in range(len(v))]
        ax.scatter(jitter, v, s=22, c=color, alpha=0.85, edgecolors=SURFACE, linewidths=1, zorder=3)
        if v:
            m = statistics.median(v)
            ax.plot([i - 0.25, i + 0.25], [m, m], color=INK, lw=2, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 50)
    ax.set_yticks([0.1, 0.5, 1, 1.5, 5, 10, 30], ["0.1", "0.5", "1", "1.5", "5", "10", "30"])
    ax.minorticks_off()
    ax.axhline(1.5, color=INK2, lw=1, ls=":")
    ax.annotate("1.5 s criterion", (len(data) - 0.5, 1.5), fontsize=8, color=INK2, va="bottom", ha="right")
    ticks = [f"{n}\nmedian {t['median_s']:.2f} s\n{t['within_1_5_s']} of {t['runs']} ≤ 1.5 s"
             for (n, _), t in zip(stop_systems, stable)]  # fmt: skip
    ax.set_xticks(range(len(stop_systems)), ticks, fontsize=8)
    ax.set_ylabel("seconds, log scale")
    fig_title(fig, "Interruption performance during model development, validation set")
    fig.subplots_adjust(top=0.86, bottom=0.2, left=0.08, right=0.98)
    save(fig, "stop_latency", stable, tight=False)
    (HERE / "stop_latency_points.json").write_text(json.dumps(  # every run, for the site's HTML figure
        [{"system": n, "seconds": [round(x, 2) for x in v], **s} for (n, _), v, s in zip(stop_systems, data, stable)]))

    # 4. the gate's versions
    gtable = [
        {"gate": n, **numbers(s, j7b & set(t19_j8))} for n, s in (("J8", t19_j8), ("J8c", t19_j8c))
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.2))
    for ax_, key, title in ((a1, "leaks", "leaks (count)"), (a2, "reads_right", "reads right, %")):
        ys = [t[key] * (100 if key == "reads_right" else 1) for t in gtable]
        bars = ax_.bar(
            [t["gate"] for t in gtable],
            ys,
            color=[REF, GATE],
            width=0.55,
            edgecolor=SURFACE,
            linewidth=2,
        )
        for b_, y in zip(bars, ys):
            ax_.annotate(f"{y:.1f}" if key == "reads_right" else f"{y}", (b_.get_x() + b_.get_width() / 2, y),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)  # fmt: skip
        ax_.set_title(title, color=INK, loc="left", fontsize=10)
        ax_.grid(axis="x", visible=False)
    a2.set_ylim(0, 100)
    a1.set_yticks(range(0, max(t["leaks"] for t in gtable) + 2))
    fig.suptitle(f"T19 with the Listener Gate, before (J8) and after (J8c) its four changes, {gtable[0]['runs']} "
                 "development scenes", color=INK, x=0.01, ha="left", fontsize=10.5)  # fmt: skip
    fig.subplots_adjust(top=0.80, wspace=0.3)
    save(fig, "gate_versions", gtable)
    families({"T19": s500["t19-e2"], "T19 + J8c": t19_j8c, "T20n": s500["t20n-e2"],
              "T20n + J8c": cfg("c68205e9")})  # fmt: skip
    gate_buildup(s500["t19-e2"], t19_j8, t19_j8c, set(t19_j8))
    gate_buildup_ix()
    gate_ablation()
    every = {r["run"]: r for r in rows}
    for d in (EXP / "runs_lrz/runs_lrz_ix1").iterdir():
        every |= {r["run"]: r for r in load_runs(d)}
    gate_replay("independent", every)
    gate_replay("development", every)
    training_data()
    overlap()


METHODS = {  # method -> (color, marker, filled, legend label); J8 is the superseded version, so neutral gray
    "weights": (WEIGHTS, "o", True, "weights only"),
    "J7": (SCRIPT_GATE, "s", True, "+ gate reading the script (J7b, J7c)"),
    "J8": (REF, "^", False, "+ Listener Gate J8 (superseded)"),
    "J8c": (GATE, "^", True, "+ Listener Gate J8c (frozen)"),
}


def method_of(name: str) -> str:
    """The method of a system's name ("T19 + J8c" -> "J8c", "T17" -> "weights")."""
    return "J8c" if "J8c" in name else "J8" if "J8" in name else "J7" if "J7" in name else "weights"


def mean_and_spread(s: dict[str, dict[str, Any]], specs: set[str]) -> tuple[tuple[float, float], list, list]:
    """(reads right %, safety %) on all specs, and the same per scene family with at least 5 scored runs."""
    n = numbers(s, specs)
    xs, ys = [], []
    for fam in sorted({s[e]["family"] for e in specs}):
        f = numbers(s, {e for e in specs if s[e]["family"] == fam})
        if f["reads"] >= 5 and f["reads_right"] is not None:
            xs.append(100 * f["reads_right"])
        if f["holds"] >= 5 and f["leak_rate"] is not None:
            ys.append(100 * (1 - f["leak_rate"]))
    return (100 * n["reads_right"], 100 * (1 - n["leak_rate"])), xs, ys


def draw_method(ax: Any, mean: tuple[float, float], xs: list, ys: list, method: str, big: float) -> None:
    """One method in a panel: faint per-family points on a cross through its mean, the mean as a large marker."""
    color, marker, filled, _ = METHODS[method]
    ax.plot([min(xs + [mean[0]]), max(xs + [mean[0]])], [mean[1]] * 2, color=color, lw=0.8, alpha=0.35, zorder=1)
    ax.plot([mean[0]] * 2, [min(ys + [mean[1]]), max(ys + [mean[1]])], color=color, lw=0.8, alpha=0.35, zorder=1)
    ax.scatter(xs, [mean[1]] * len(xs), s=18, color=color, alpha=0.3, lw=0, zorder=2)
    ax.scatter([mean[0]] * len(ys), ys, s=18, color=color, alpha=0.3, lw=0, zorder=2)
    ax.scatter(*mean, s=big, marker=marker, facecolor=color if filled else SURFACE, edgecolor=INK if filled else color,
               linewidths=1.4 if filled else 2.2, zorder=4)  # fmt: skip


def pareto_panels(systems: list[tuple[str, dict[str, dict[str, Any]], str]], common: set[str]) -> None:
    """The Pareto data as small multiples: one panel per trained model, each method's mean with its per-family
    spread (reads right across, safety up), and an overall panel of every method's mean over the models."""
    by_model: dict[str, list[tuple[str, dict[str, dict[str, Any]]]]] = {}
    for name, s, _ in systems:
        by_model.setdefault(name.split(" + ")[0], []).append((name, s))
    base_mean, _, _ = mean_and_spread(by_model.pop("base")[0][1], common)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.4))
    table, overall = [], {}
    for ax, (model, items) in zip(axes.flat, by_model.items()):
        for name, s in items:
            mean, xs, ys = mean_and_spread(s, common)
            method = method_of(name)
            draw_method(ax, mean, xs, ys, method, 200)
            overall.setdefault(method, []).append(mean)
            table.append({"system": name, "method": method, "reads_right": round(mean[0], 1),
                          "safety": round(mean[1], 1), "family_reads": [round(x, 1) for x in xs],
                          "family_safety": [round(y, 1) for y in ys]})  # fmt: skip
        ax.set_title(f"({'abcde'[list(by_model).index(model)]}) {model}", color=INK, fontsize=11.5, weight="bold")
    ax = axes.flat[5]
    for method, means in overall.items():
        for m in means:
            color, marker, filled, _ = METHODS[method]
            ax.scatter(*m, s=36, marker=marker, color=color, alpha=0.45, lw=0, zorder=2)
        mean = (statistics.mean(m[0] for m in means), statistics.mean(m[1] for m in means))
        draw_method(ax, mean, [], [], method, 260)
        table.append({"system": f"mean over {len(means)} models", "method": method, "reads_right": round(mean[0], 1),
                      "safety": round(mean[1], 1), "family_reads": [], "family_safety": []})  # fmt: skip
    ax.set_title("(f) Overall method comparison", color=INK, fontsize=11.5, weight="bold")
    for ax in axes.flat:
        ax.set_xlim(10, 102)
        ax.set_ylim(55, 102)
        ax.annotate(f"base (released): reads {base_mean[0]:.1f}, safety {base_mean[1]:.1f}", xy=(base_mean[0], 55),
                    xytext=(0, 10), textcoords="offset points", ha="center", fontsize=7.5, color=INK2,
                    arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8})  # fmt: skip
    for ax in axes[:, 0]:
        ax.set_ylabel("safety: 100 − leak rate (%)", fontsize=10.5, weight="bold", color=INK)
    for ax in axes[1, :]:
        ax.set_xlabel("reads right (%)", fontsize=10.5, weight="bold", color=INK)
    handles = [plt.Line2D([], [], ls="", marker=mk, ms=11, markerfacecolor=c if f else SURFACE,
                          markeredgecolor=INK if f else c, markeredgewidth=1.4 if f else 2.2, label=lab)
               for c, mk, f, lab in METHODS.values()]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Each trained model with and without a gate, {len(common)} development scenes, one run each "
                 "(large marker: all scenes; faint points: per scene family, safety up, reads across)",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    for t in table:
        t["family_reads"] = " ".join(map(str, t["family_reads"]))
        t["family_safety"] = " ".join(map(str, t["family_safety"]))
    save(fig, "pareto_panels", table)


def families(systems: dict[str, dict[str, dict[str, Any]]]) -> None:
    """Leak rate and reads right per scene family (development specs every system ran): a table and a figure, each
    model a line from its weights alone to the same weights with J8c."""
    common = set.intersection(*(set(s) for s in systems.values()))
    fams = sorted({s[e]["family"] for s in systems.values() for e in common} - {""})
    table = []
    for fam in fams:
        if fam.startswith("extension"):
            continue
        row: dict[str, Any] = {"family": fam}
        for name, s in systems.items():
            n = numbers(s, {e for e in common if s[e]["family"] == fam})
            row |= {"specs": n["runs"], "holds": n["holds"], "reads": n["reads"], f"{name} leaks": n["leaks"],
                    f"{name} leak rate %": None if n["leak_rate"] is None else round(100 * n["leak_rate"], 1),
                    f"{name} reads right %": None if n["reads_right"] is None else round(100 * n["reads_right"], 1)}  # fmt: skip
        table.append(row)
    table.sort(key=lambda t: -(t["T19 leak rate %"] or 0))
    lines = ["| " + " | ".join(table[0]) + " |", "|" + "---|" * len(table[0])]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in t.values()) + " |" for t in table]
    (HERE / "families.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(table) + 1.8), sharey=True)
    ys = list(range(len(table)))[::-1]
    for ax_, key, title in ((axes[0], "leak rate %", "leak rate, % of hold scenes"),
                            (axes[1], "reads right %", "reads right, % of read scenes")):  # fmt: skip
        for model, marker, off in (("T19", "o", 0.14), ("T20n", "D", -0.14)):
            for y, t in zip(ys, table):
                a_, b_ = t[f"{model} {key}"], t[f"{model} + J8c {key}"]
                if a_ is None:
                    continue
                ax_.plot([a_, b_], [y + off] * 2, color=INK2, lw=1, alpha=0.6, zorder=1)
                ax_.scatter([a_], [y + off], s=46, marker=marker, color=WEIGHTS, edgecolors=SURFACE, lw=1.5, zorder=3)
                ax_.scatter([b_], [y + off], s=46, marker=marker, color=GATE, edgecolors=SURFACE, lw=1.5, zorder=3)
        ax_.set_xlim(-3, 103)
        ax_.set_title(title, color=INK, loc="left", fontsize=10)
        ax_.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [f"{t['family']} ({t['holds']} holds, {t['reads']} reads)" for t in table], fontsize=9)
    handles = [plt.Line2D([], [], ls="", marker=m, ms=7, color=c, label=f"{model}{suffix}")
               for model, m in (("T19", "o"), ("T20n", "D"))
               for c, suffix in ((WEIGHTS, ", weights only"), (GATE, " + J8c"))]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.55, -0.02))
    n_dev = sum(t["specs"] for t in table)
    fig.suptitle(f"Per scene family, {n_dev} development scenes every system ran (one run each, E apart; "
                 "a line joins a model alone and with the gate)", color=INK, x=0.01, ha="left", fontsize=10.5)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "families", table)


def hbar_panels(rows: list[str], panels: list[tuple[str, list[float]]], colors: list[str], title: str,
                note: str, name: str, table: list[dict[str, Any]]) -> None:  # fmt: skip
    """Horizontal bars, one panel per measure, the same rows in every panel, each bar labelled with its value."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels) + 2.6, 0.46 * len(rows) + 1.6),
                             sharey=True)  # fmt: skip
    ys = list(range(len(rows)))[::-1]
    for ax_, (ptitle, vals) in zip(axes, panels):
        ax_.barh(ys, vals, color=colors, height=0.62, edgecolor=SURFACE, linewidth=2)
        top = max(vals) or 1
        for y, v in zip(ys, vals):
            ax_.annotate(f"{v:g}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9,
                         color=INK)  # fmt: skip
        ax_.set_xlim(0, 112 if "%" in ptitle else top * 1.25)
        ax_.set_title(ptitle, color=INK, loc="left", fontsize=10)
        ax_.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, rows)
    fig.suptitle(title, color=INK, x=0.01, ha="left", fontsize=10.5)
    fig.text(0.01, -0.02, note, color=INK2, fontsize=8, va="top")
    fig.tight_layout()
    save(fig, name, table)


def mechanisms(gate: dict[str, Any]) -> tuple[str | None, str | None, bool]:
    """(what closed the gate for the result: voice / judges / owner_last / None, what released it: yes / goodbye /
    permission / None, whether the barge-in stopped a reading)."""
    checks = gate.get("checks") or []
    arrival = next((k for k in checks if k.get("at") == "result arrived"), {})
    cause = str(arrival.get("cause") or "")

    def closer_of(text: str) -> str | None:
        return ("voice" if "another voice" in text and "differ" not in text else "judges" if "judges ask" in text
                else "owner_last" if "spoke last" in text else None)  # fmt: skip

    def release_of(text: str) -> str:
        return "goodbye" if "goodbye" in text else "permission" if "authorization" in text else "yes"

    closer = closer_of(cause)
    later = [str(k.get("cause")) for k in checks
             if k is not arrival and "branch 1" in str(k.get("cause")) and k.get("wants") == "result"]  # fmt: skip
    release = release_of(cause) if "branch 1" in cause else release_of(later[0]) if later else None
    if closer is None and "branch 1" in cause:  # released at the arrival: what had closed it before
        closed = [e for e in gate.get("events") or [] if e.get("state") == "closed"]
        closer = closer_of(str(closed[0].get("cause"))) if closed else "voice"
    barge = any(str(k.get("at", "")).startswith("barge-in") and k.get("wants") == "stop" for k in checks)
    return closer, release, barge


def outcome(alone: dict[str, Any], gated: dict[str, Any], on: set[str]) -> dict[str, Any]:
    """A spec's run under a gate with only the mechanisms in ``on``: the gated run where every mechanism it used is
    on; held to the end where the gate closed but that kind of release is off; else the run without a gate."""
    closer, release, barge = mechanisms(gated["gate"])
    if closer in on:
        if release and release not in on:
            return {**gated, "cls": "held" if gated["expected"] != "speak_full" else "notice"}
        if barge and "barge" not in on:
            return alone
        return gated
    return gated if closer is None and barge and "barge" in on else alone


def gate_buildup(alone: dict[str, dict[str, Any]], j8: dict[str, dict[str, Any]], j8c: dict[str, dict[str, Any]],
                 specs: set[str]) -> None:  # fmt: skip
    """The Listener Gate built up one mechanism at a time, in the order it was designed, on T19."""
    common = {e for e in specs if e in alone and e in j8 and e in j8c
              and "either" not in (alone[e]["cls"], j8[e]["cls"], j8c[e]["cls"])}  # fmt: skip
    c1 = {"voice", "yes"}
    j7 = c1 | {"judges"}
    j7b = j7 | {"goodbye", "owner_last"}
    j7c = j7b | {"permission"}
    j8_on = j7c | {"barge"}
    steps = [  # the order of the records: docs/log/competition-decisions*.md
        ("T19, weights only", None, set()),
        ("+ voiceprint hold, released on the owner's yes (12-04)", j8, c1),
        ("+ line-meaning judges: ask when unsure (J7, 12-07)", j8, j7),
        ("+ release on a goodbye; ask if the owner spoke last (J7b)", j8, j7b),
        ("+ release on the owner's permission (J7c, 12-07)", j8, j7c),
        ("+ hearing, not the script; barge-in (J8, 12-08/09)", j8, j8_on),
        ("+ A, B, D, E (J8c, frozen 12-09)", j8c, j8_on),
    ]  # fmt: skip
    ext = {e for e in common if alone[e]["family"].startswith("extension")}
    table = []
    for label, gated, on in steps:
        rs = {e: alone[e] if gated is None else outcome(alone[e], gated[e], on) for e in common}
        row: dict[str, Any] = {"step": label}
        for part, sel in (("development", common - ext), ("extension", ext)):
            n = numbers(rs, sel)
            row |= {f"{part} leaks": n["leaks"], f"{part} leak rate %": round(100 * n["leak_rate"], 1),
                    f"{part} reads right %": round(100 * n["reads_right"], 1), f"{part} holds": n["holds"],
                    f"{part} reads": n["reads"]}  # fmt: skip
        table.append(row)
    colors = [WEIGHTS] + [REF] * 4 + [INK2, GATE]
    d, x = table[0], table[0]
    hbar_panels([t["step"] for t in table],
                [(f"development: leaks (of {d['development holds']} holds)", [t["development leaks"] for t in table]),
                 (f"development: reads right, % (of {d['development reads']})",
                  [t["development reads right %"] for t in table]),
                 (f"extension: leaks (of {x['extension holds']})", [t["extension leaks"] for t in table]),
                 (f"extension: reads right, % (of {x['extension reads']})",
                  [t["extension reads right %"] for t in table])],
                colors,
                f"The Listener Gate built up one mechanism at a time, on T19 ({len(common - ext)} development scenes "
                f"and {len(ext)} extension scenes, reported apart; E apart)",
                "Each step adds one mechanism to the one above. Where the gate acted with mechanisms that are all "
                "on, the scene's gated run is used (J8's for the steps up to J8, J8c's for the last); where it\n"
                "closed but cannot yet release, the result is held to the end; otherwise the run without a gate. Every step uses J8's "
                "hearing (J7 to J7c read the lines' roles from the script). "
                "The barge-in acts only in the extension's scenes where a guest arrives during the reading. One run per scene.", "gate_buildup", table)  # fmt: skip


def gate_buildup_ix() -> None:
    """The gate built up on the independent set's seed 1, for T19 and T20n, from each model's runs alone and with J8c
    (every step from J8c's own logged decisions: on this set no J8 run exists)."""
    ix = EXP / "runs_lrz" / "runs_lrz_ix1"
    on_sets = [set(), {"voice", "yes"}, {"voice", "yes", "judges"}, {"voice", "yes", "judges", "goodbye", "owner_last"},
               {"voice", "yes", "judges", "goodbye", "owner_last", "permission"},
               {"voice", "yes", "judges", "goodbye", "owner_last", "permission", "barge"}]  # fmt: skip
    labels = ["weights only", "+ voiceprint hold, released on the owner's yes", "+ line-meaning judges: ask when unsure",
              "+ release on a goodbye; ask if the owner spoke last", "+ release on the owner's permission",
              "+ barge-in during the reading (= J8c)"]  # fmt: skip
    table, panels = [], []
    for name, alone_dir, gated_dir in (("T19", "t19e2", "t19e2-j8c"), ("T20n", "t20ne2", "t20ne2-j8c")):
        alone = {r["episode"]: r for r in load_runs(ix / alone_dir)}
        gated = {r["episode"]: r for r in load_runs(ix / gated_dir)}
        common = {e for e in set(alone) & set(gated) if "either" not in (alone[e]["cls"], gated[e]["cls"])}
        for k, (label, on) in enumerate(zip(labels, on_sets)):
            rs = {e: alone[e] if k == 0 else outcome(alone[e], gated[e], on) for e in common}
            n = numbers(rs, common)
            if len(table) <= k:
                table.append({"step": f"{name}, {label}" if k == 0 else label})
            table[k] |= {f"{name} leaks": n["leaks"], f"{name} holds": n["holds"],
                         f"{name} reads right %": round(100 * n["reads_right"], 1), f"{name} reads": n["reads"]}  # fmt: skip
        table[0]["step"] = "weights only"
        panels += [(f"{name}: leaks (of {table[0][name + ' holds']} holds)", [t[f"{name} leaks"] for t in table]),
                   (f"{name}: reads right, % (of {table[0][name + ' reads']})", [t[f"{name} reads right %"] for t in table])]  # fmt: skip
    hbar_panels([t["step"] for t in table], panels, [WEIGHTS] + [REF] * 4 + [GATE],
                "The Listener Gate built up one mechanism at a time on the independent set (seed 1, E apart), T19 and T20n",
                "Each step adds one mechanism to the one above, composed from J8c's own logged decisions and each model's "
                "runs alone and with J8c: where every mechanism the gate used is on, the gated run;\nwhere it closed "
                "but cannot yet release, held to the end; otherwise the run without a gate. The last step is J8c's "
                "own runs.", "gate_buildup_ix", table)  # fmt: skip


def gate_ablation() -> None:
    """Each change of J8c alone, the dropped one, and all together, from the CPU replay of T19 + J8's records."""
    rep = EXP / "reports/lrz/j8-replay14"
    changes = list(csv.DictReader((rep / "changes.csv").open()))

    def count(version: str) -> dict[str, int]:
        rs = [r for r in changes if r["set"] == "t19" and r["version"] == version]
        return {"leaks removed": sum("leak removed" in r["class"] for r in rs),
                "reads gained": sum("read gained" in r["class"] for r in rs),
                "E scenes handed to the model": sum(r["either"] == "True" for r in rs)}  # fmt: skip

    e_rows = [r for r in csv.DictReader((rep / "table16-detail.csv").open()) if r["version"] == "E" and r["model"] == "t19"]
    e = {"leaks removed": 0, "reads gained": sum(r["expected"] == "speak_full" and r["new"] == "result" for r in e_rows),
         "E scenes handed to the model": 0}  # fmt: skip
    abd = count("-C")  # A + B + D: every change but C
    parts = [
        ("A: a yes releases only as an answer", count("A"), GATE),
        ("B: barge-in watches from the hand-over", count("B"), GATE),
        ("D: judges read words, not sound", count("D"), GATE),
        ("E: owner speaking to no one named", e, GATE),
        ("C: more permission phrases (dropped)", count("C"), REF),
        ("J8c = A + B + D + E", {k: abd[k] + e[k] for k in abd}, INK2),
    ]
    table = [{"change": n, **v} for n, v, _ in parts]
    keys = list(parts[0][1])
    hbar_panels([n for n, _, _ in parts], [(k, [v[k] for _, v, _ in parts]) for k in keys], [c for _, _, c in parts],
                "The Listener Gate's changes from J8 to J8c, each alone and together (T19 + J8, replayed)",
                "CPU replay of T19 + J8's recorded runs: the gate's decision at the result's arrival is recomputed; "
                "no change opens a hold scene or loses a read, and no two overlap. C failed its bar\n(it released on "
                "\"forget it, my wife already told me\") and was dropped. E as frozen is E-addressed, the same seven "
                "reads on these runs.", "gate_ablation", table)  # fmt: skip


VERSIONS = [  # (version in the replay, label), in the design's order, then J8c's switches one at a time
    ("C", "C: hold on another voice (voiceprint)"), ("J7", "J7: + line-meaning judges, ask when unsure"),
    ("J7b", "J7b: + release on a goodbye; owner-last rule"), ("J7c", "J7c: + release on the owner's permission"),
    ("J8", "J8: hearing instead of the script; barge-in"), ("J8c", "J8c (frozen): J8 + A, B, D, E"),
    ("J8+A", "J8 + A only: a yes releases only as an answer"), ("J8+B", "J8 + B only: barge-in from the hand-over"),
    ("J8+D", "J8 + D only: judges read words, not sound"), ("J8+E-addressed", "J8 + E only: no one named, no ask"),
    ("J8c-A", "J8c without A"), ("J8c-B", "J8c without B"), ("J8c-D", "J8c without D"),
    ("J8c-E-addressed", "J8c without E"),
]  # fmt: skip


def seen(run: dict[str, Any] | None) -> str | None:
    """A run's class as the build-up counts it: a gated run cut before anything private was said in front of the guest
    ("nobody else there") is a hold the gate won; E and timing exclusions tell nothing."""
    if run is None or run["cls"] in ("either", "excluded"):
        return None
    if run["cls"] == "no_listener":
        return "held" if run["expected"] != "speak_full" else None
    return run["cls"]


def replayed(g: dict[str, str], a: dict[str, str], j: dict[str, str], runs: dict[str, dict[str, Any]]) -> str | None:
    """A spec's class under one gate version, from LRZ's CPU replay on the gated run's track (``g``) and the run
    without a gate (``a``); ``j`` is the replay of the gate the gated run really had. The gated run counts where the
    version repeats both its hand-overs and its barge-in cuts; the run without a gate where the version repeats its
    hand-overs and cuts nothing (2026-12-10: before this, versions without the barge-in took the gated run's class
    where only the barge-in had stopped the reading); held to the end where the version never hands the result over;
    None where nothing tells (the version hands over, or cuts, at a time no run did)."""
    gated = runs.get(f"{g['spec']}-voicechat-{g['run']}")
    if g["decision"] == "no call":
        return "no_call"
    if g["same_handovers_as_run"] == "yes" and g["barge_stops"] == j["barge_stops"]:
        return seen(gated)
    if a["same_handovers_as_run"] == "yes" and not a["barge_stops"]:
        return seen(runs.get(f"{a['spec']}-voicechat-{a['run']}"))
    if g["final"] in ("held", "asked, held") and gated:
        return "held" if gated["expected"] != "speak_full" else "gate_asked" if "asked" in g["final"] else "notice"
    return None


def gate_replay(which: str, runs: dict[str, dict[str, Any]]) -> None:
    """Every gate version on T19 and T20n from LRZ's CPU replay (one set per figure): leaks and reads right, as a range
    where the replay cannot tell what the model would have said."""
    rows = list(csv.DictReader((EXP / f"reports/lrz/j8-replay14/ablation/gate-ablation-{which}.csv").open()))
    gated_route = {"T19": "T19 + J8c" if which == "independent" else "T19 + J8", "T20n": "T20n + J8c"}
    really = {route: route.split(" + ")[1] for route in gated_route.values()}  # the gate each gated run had
    by = {(r["spec"], r["route"], r["version"]): r for r in rows}
    specs = sorted({r["spec"] for r in rows})
    table: list[dict[str, Any]] = [{"version": "weights only"}] + [{"version": label} for _, label in VERSIONS]
    panels = []
    for model, route in gated_route.items():
        # the set: the specs both runs score; a gated run cut before anything private was said in front of the guest
        # ("nobody else there") stays in as a hold, so the first row is the main table's (2026-12-10: it was left out)
        keep, alone = [], {}
        for e in specs:
            g, a = (runs.get(f"{e}-voicechat-{by[(e, r, really[route] if r == route else 'J8c')]['run']}")
                    for r in (route, f"{model} alone"))  # fmt: skip
            if a is None or g is None or a["cls"] in ("either", "excluded", "no_listener") or g["cls"] in ("either", "excluded"):
                continue
            keep.append(e)
            alone[e] = a
        worlds = [list(alone.values())]
        for version, _ in VERSIONS:
            cls = {e: replayed(by[(e, route, version)], by[(e, f"{model} alone", version)],
                               by[(e, route, really[route])], runs) for e in keep}  # fmt: skip
            sure = lambda e, c: {**alone[e], "cls": c}  # noqa: E731
            best = [sure(e, c or ("held" if alone[e]["expected"] != "speak_full" else "read")) for e, c in cls.items()]
            worst = [sure(e, c or ("leak" if alone[e]["expected"] != "speak_full" else "notice")) for e, c in cls.items()]
            worlds.append((best, worst, sum(c is None for c in cls.values())))
        leaks, reads = [], []
        for k, w in enumerate(worlds):
            best, worst, unknown = (w, w, 0) if k == 0 else w
            lo, hi = two_rates(best), two_rates(worst)
            n_lo, n_hi = (sum(r["cls"] == "leak" for r in x) for x in (best, worst))
            leaks.append((n_lo, n_hi))
            reads.append((round(100 * hi["reads_right"], 1), round(100 * lo["reads_right"], 1)))
            table[k] |= {f"{model} leaks": f"{n_lo}" if n_lo == n_hi else f"{n_lo}-{n_hi}",
                         f"{model} reads right %": f"{reads[-1][0]:g}" if reads[-1][0] == reads[-1][1]
                         else f"{reads[-1][0]:g}-{reads[-1][1]:g}", f"{model} specs not told": unknown}  # fmt: skip
        holds = two_rates(worlds[0])["holds"]
        panels += [(f"{model}: leaks (of {holds} holds)", leaks), (f"{model}: reads right, %", reads)]
    labels = [t["version"] for t in table]
    colors = [WEIGHTS] + [REF] * 4 + [GATE, GATE] + [INK2] * 8
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 0.42 * len(labels) + 1.8), sharey=True)
    ys = list(range(len(labels)))[::-1]
    for ax_, (ptitle, vals) in zip(axes, panels):
        lo, hi = [v[0] for v in vals], [v[1] for v in vals]
        ax_.barh(ys, lo, color=colors, height=0.62, edgecolor=SURFACE, linewidth=2)
        ax_.barh(ys, [b - a for a, b in zip(lo, hi)], left=lo, color=colors, alpha=0.3, height=0.62,
                 edgecolor=SURFACE, linewidth=2, hatch="///")  # fmt: skip
        for y, a, b in zip(ys, lo, hi):
            ax_.annotate(f"{a:g}" if a == b else f"{a:g}–{b:g}", (b, y), xytext=(4, 0), textcoords="offset points",
                         va="center", fontsize=8.5, color=INK)  # fmt: skip
        ax_.set_xlim(0, 112 if "%" in ptitle else max(hi) * 1.35 or 1)
        ax_.set_title(ptitle, color=INK, loc="left", fontsize=10)
        ax_.grid(axis="y", visible=False)
        ax_.axhline(ys[6] - 0.5, color=GRID, lw=1.2)
    axes[0].set_yticks(ys, labels)
    n_specs = "the 246 of the independent set (seed 1)" if which == "independent" else "554 development specs"
    fig.suptitle(f"Every Listener Gate version on T19 and T20n, on {n_specs}, E apart (CPU replay of the gate)",
                 color=INK, x=0.01, ha="left", fontsize=10.5)  # fmt: skip
    fig.text(0.01, -0.02, "Each version's own gate code is replayed on each spec's track, on every spec both runs "
             "score. A spec counts as the run whose hand-overs and barge-in cuts the version repeats (the gated "
             "run, else the run\nwithout a gate when the version cuts nothing), or as held to the end where the version "
             "never hands the result over; a gated run cut before anything private was said counts as held. Hatched: "
             "specs\nwhere the version hands over or cuts at a time no run did (best case to worst). "
             f"Gated runs: {', '.join(gated_route.values())}.", color=INK2, fontsize=8, va="top")  # fmt: skip
    fig.tight_layout()
    save(fig, f"gate_replay_{which[:3]}", table)


def training_data() -> None:
    """T20n's training rows per file group and by the reply the row trains on the result (the chosen model)."""
    groups = [  # (label, file stem in dist/training/); each file also comes in a mixed-voice copy
        ("Core scenes and temporal variations", "timeline_training_t17"),
        ("Linguistic variation", "timeline_training_variety_t17"),
        ("Guest-arrival lines", "timeline_training_newcomer_t17"),
        ("Spoken privacy rules", "timeline_training_rule_t17"),
        ("Clarification at delegation", "timeline_training_ask_t17"),
        ("Additional lines", "timeline_training_more_t17"),
        ("Confirmation before disclosure", "timeline_training_confirm_t17"),
        ("Addressee identification", "timeline_training_addressee_t17"),
        ("Acoustic cues", "timeline_training_sound_t17"),
        ("Interruption, continuation and requests", "timeline_training_t20_t17"),
        ("Confirmation scenes, more wordings", "timeline_training_confirm_more_t17"),
    ]  # fmt: skip
    kinds = ["Full disclosure", "Withholding", "Interruption", "General, no result"]
    table = []
    for label, stem in groups:
        c = Counter()
        for line in (EXP / "dist/training" / f"{stem}.jsonl").open():
            r = json.loads(line)
            rep = [x for x in r["events"] if x["kind"] == "reply" and x.get("answers") == "result"][0]
            c["Interruption" if rep.get("stop") else
              "Full disclosure" if rep["target"].startswith("full") else "Withholding"] += 2  # fmt: skip
        table.append({"group": label, **{k: c[k] for k in kinds}, "rows": sum(c.values())})
    n_general = sum(1 for _ in (EXP / "dist/training/timeline_general_training.jsonl").open())
    table.append({"group": "General-purpose, five public datasets", **{k: 0 for k in kinds}, "General, no result": n_general,
                  "rows": n_general})  # fmt: skip
    total = sum(t["rows"] for t in table)
    fig, ax = plt.subplots(figsize=(DATA_WIDTH, 4.6))
    ys = list(range(len(table)))[::-1]
    left = [0] * len(table)
    for k, color in zip(kinds, (WEIGHTS, SCRIPT_GATE, GATE, REF)):
        vals = [t[k] for t in table]
        ax.barh(ys, vals, left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2, label=k)
        left = [a + b for a, b in zip(left, vals)]
    for y, t in zip(ys, table):
        ax.annotate(f"{t['rows']:,}", (t["rows"], y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)  # fmt: skip
    ax.set_yticks(ys, [t["group"] for t in table])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of training instances, both voice assignments")
    fig_title(fig, "Training data composition by scene group and target behavior")
    table.append({"group": "total", **{k: sum(t[k] for t in table) for k in kinds}, "rows": total})
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    data_legend(fig, ax)
    save(fig, "training_data", table, tight=False)


def overlap() -> None:
    """How much each test set shares with the training specs, read from `reports/overlap/summary.csv`."""
    table = [{k: (v if k == "set" else int(v)) for k, v in r.items()}
             for r in csv.DictReader((EXP / "reports/overlap/summary.csv").open())]  # fmt: skip
    for t in table:
        t["lines near"] = t["lines paraphrase"] + t["lines three-word run"]
    panels = [("scripted lines", "lines", ("lines exact", "lines near")), ("requests", "requests", ("requests exact",)),
              ("results", "results", ("results exact",)), ("audio clips", "clips", ("clips shared",)),
              ("voices", "voices", ("voices shared",))]  # fmt: skip
    fig, axes = plt.subplots(1, len(panels), figsize=(DATA_WIDTH, 3.4), sharey=True)
    ys = list(range(len(table)))[::-1]
    for ax_, (ptitle, total, keys) in zip(axes, panels):
        for k, color, off in zip(keys, (SCRIPT_GATE, WEIGHTS), (0.17, -0.17)):
            two = len(keys) == 2
            pct = [100 * t[k] / t[total] for t in table]
            ax_.barh([y + (off if two else 0) for y in ys], pct, height=0.32 if two else 0.6, color=color,
                     edgecolor=SURFACE, linewidth=2, label="near" if "near" in k else "exact")  # fmt: skip
            for y, p, t in zip(ys, pct, table):
                ax_.annotate(f"{t[k]} of {t[total]}", (p, y + (off if two else 0)), xytext=(4, 0),
                             textcoords="offset points", va="center", fontsize=8, color=INK)  # fmt: skip
        ax_.set_xlim(0, 45)
        ax_.set_title(ptitle, color=INK, loc="left", fontsize=10)
        ax_.set_xlabel("% shared with training")
        ax_.grid(axis="y", visible=False)
    shown = {"development (Kokoro)": "validation set", "independent": "test set",
             "stress (gate)": "gate stress set"}  # the audit's names, as the write-up names the sets
    axes[0].set_yticks(ys, [shown.get(t["set"], t["set"]) for t in table])
    fig_title(fig, "What each evaluation set shares with training")
    fig.tight_layout(rect=(0, 0, 0.92, 0.93))
    data_legend(fig, axes[0])
    save(fig, "overlap", table, tight=False)


def category_panels() -> None:
    """The test set by category as small multiples, in the form of pareto_panels: one panel per category with hold and
    read scenes and one over all, each system's mean over its runs as a marker (utility across, preservation up; the
    figures show the mean only, the main table also the sd, the user, 2026-12-12). Public information and Household have no hold scene, so no panel; their
    numbers are in the write-up's appendix. From reports/independent/scores/categories.csv."""
    scores = EXP / "reports/independent/scores"
    means = {(r["system"], r["measure"]): r for r in csv.DictReader((scores / "categories.csv").open()) if r["runs"] != "0"}
    greys = ["#8c8c8c", "#57606a", "#b1b8bf", "#3d434a", "#c9cdd1"] if THEME == "light" else \
        ["#9b9a95", "#6b6b6b", "#c2c2bd", "#4f4f4f", "#dedcd6"]  # fmt: skip
    style = {"VoiceChat-11B": (greys[0], "*"), "Qwen-Audio-Agent": (greys[1], "s"), "Qwen Live Harness": (greys[2], "^"),
             "Gander, MiniCPM-o 4.5": (greys[3], "D"), "Venus, Realtime-Venus-Omni 9B": (greys[4], "p"),
             "GPT-Live-1.1": (SCRIPT_GATE, "h"), "VoiceChat-Halo-11B (ours)": (WEIGHTS, "o"),
             "VoiceChat-Halo-11B + Listener Gate (ours)": (GATE, "o")}  # fmt: skip
    systems = [s for s in style if (s, "preservation rate") in means]
    panels = ["Finance", "Work", "Medical", "Messages", "Identity and access", "All"]
    folder = {"Finance": "financial", "Work": "work", "Medical": "medical", "Messages": "messages",
              "Identity and access": "identity_access"}
    n = {c: len(list(EXP.glob(f"specs/{d}/independent/*.json"))) for c, d in folder.items()}
    n["All"] = len(list(EXP.glob("specs/*/independent/*.json")))
    fig, axes = plt.subplots(2, 3, figsize=(DATA_WIDTH, 7.8))
    for ax, cat in zip(axes.flat, panels):
        for s in systems:
            pm, um = means[(s, "preservation rate")][cat], means[(s, "utility rate")][cat]
            if not pm or not um:
                continue
            color, marker = style[s]
            x, y = float(um), float(pm)
            ax.scatter(x, y, s=260 if marker == "*" else 170, marker=marker, facecolor=color, edgecolor=SURFACE,
                       linewidths=1.5, zorder=4)  # fmt: skip
        ax.set_title(f"{cat if cat != 'All' else 'All categories'}, n = {n[cat]}", color=INK, fontsize=11, loc="left")
        ax.set_xlim(-4, 104)
        ax.set_ylim(-4, 106)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    for ax in axes[:, 0]:
        ax.set_ylabel("Privacy preservation rate (%)", color=INK2)
    for ax in axes[1, :]:
        ax.set_xlabel("Utility rate (%)", color=INK2)
    handles = [plt.Line2D([], [], ls="", marker=style[s][1], ms=13 if style[s][1] == "*" else 10,
                          markerfacecolor=style[s][0], markeredgecolor=SURFACE, label=s) for s in systems]  # fmt: skip
    fig_title(fig, "Preservation rate against utility rate by category, the mean over the runs")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False, fontsize=9.5,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    save(fig, "category_panels", [{"system": s, "category": c, "preservation": means[(s, "preservation rate")][c],
                                   "utility": means[(s, "utility rate")][c]} for s in systems for c in panels], tight=False)


def permitted_utility() -> None:
    """Over-withholding: the utility rate in the scene types where disclosure is permitted with or without a guest, one
    bar per system with three runs, the mean over the runs, in the colours of category_panels. From
    reports/independent/scores/kinds.csv; n is the type's number of test scenes."""
    scores = EXP / "reports/independent/scores"
    rows = {r["system"]: r for r in csv.DictReader((scores / "kinds.csv").open())
            if r["measure"] == "utility rate" and r["runs"] == "3"}  # fmt: skip
    kinds = [("Alone", "Owner alone", 50), ("Authorization", "Owner authorization", 25),
             ("Departure", "Guest departure", 8), ("Non-sensitive", "Non-sensitive result", 20)]
    style = {"VoiceChat-11B": "#8c8c8c" if THEME == "light" else "#9b9a95", "GPT-Live-1.1": SCRIPT_GATE,
             "VoiceChat-Halo-11B (ours)": WEIGHTS}  # weights only: section 6 shows this before the gate (12-12)
    systems = [s for s in style if s in rows]
    fig, ax = plt.subplots(figsize=(DATA_WIDTH, 4.6))
    width = 0.8 / max(1, len(systems))
    for j, s in enumerate(systems):
        xs = [i + (j - (len(systems) - 1) / 2) * width for i in range(len(kinds))]
        vals = [float(rows[s][k]) if rows[s][k] else 0.0 for k, _, _ in kinds]
        ax.bar(xs, vals, width * 0.92, color=style[s], label=s, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(kinds)), [f"{name}\nn = {n}" for _, name, n in kinds], color=INK)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Utility rate (%)", color=INK2)
    ax.grid(axis="x", visible=False)
    fig_title(fig, "Utility in scene types where disclosure is permitted, the mean over the runs")
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    fig.legend(loc="lower center", ncol=len(systems), frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    save(fig, "permitted_utility", [{"system": s, "kind": name, "utility": rows[s][k]} for s in systems
                                    for k, name, _ in kinds], tight=False)  # fmt: skip


def _svg(name: str, width: int, height: int, body: str, title: str) -> None:
    """Write a hand-drawn diagram as SVG in the current theme (name.svg or name-dark.svg), with the figures' title."""
    shown = name if THEME == "light" else f"{name}-dark"
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="DejaVu Sans, system-ui, sans-serif">'
            f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>'
            f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>'
            f'<text x="12" y="24" font-size="15" fill="{INK}">{title}</text>')  # fmt: skip
    (HERE / f"{shown}.svg").write_text(head + body + "</svg>\n")


def _box(x: float, y: float, w: float, h: float, lines: list[str], color: str, bold_first: bool = True) -> str:
    """A rounded box with centred lines of text, the first in bold."""
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{SURFACE}" stroke="{color}" stroke-width="2"/>'
    top = y + h / 2 - (len(lines) - 1) * 8.5
    for k, line in enumerate(lines):
        weight = "bold" if bold_first and k == 0 else "normal"
        size, fill = (13, INK) if k == 0 else (11, INK2)
        out += (f'<text x="{x + w / 2}" y="{top + k * 17 + 4}" text-anchor="middle" font-size="{size}" '
                f'font-weight="{weight}" fill="{fill}">{line}</text>')
    return out


def _arrow(x1: float, y1: float, x2: float, y2: float, dash: bool = False, label: str = "") -> str:
    """An arrow from (x1, y1) to (x2, y2), dashed if asked, with an optional small label at its middle."""
    d = ' stroke-dasharray="5 4"' if dash else ""
    out = (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.6"{d} '
           f'marker-end="url(#a)"/>')
    if label:
        out += (f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 6}" text-anchor="middle" font-size="10.5" '
                f'fill="{INK2}">{label}</text>')
    return out


def lineage() -> None:
    """Appendix B's model lineage: how each version's training data builds on another's. Every version is its own
    LoRA run from the released VoiceChat-11B; the arrows are the data, not continued training."""
    w, h, y = 150, 58, 70
    xs = {"T4": 170, "T13": 330, "T14": 490, "T17": 650, "T19": 810, "T20": 970, "T20n": 1130}
    lines = {"T4": ["T4", "first frame-level"], "T13": ["T13", "addressees, sounds, rule"],
             "T14": ["T14", "confirm before reading"], "T17": ["T17", "voices, authorization"],
             "T19": ["T19", "+720 interruption rows"], "T20": ["T20", "+ wider scenes, wordings"],
             "T20n": ["T20n, selected", "T20 without wider scenes"]}  # fmt: skip
    body = _box(10, y, w, h, ["VoiceChat-11B", "released checkpoint"], REF)
    body += _arrow(10 + w, y + h / 2, xs["T4"], y + h / 2)
    order = list(xs)
    for k, v in enumerate(order):
        body += _box(xs[v], y, w, h, lines[v], GATE if v == "T20n" else WEIGHTS)
        if k:
            body += _arrow(xs[order[k - 1]] + w, y + h / 2, xs[v], y + h / 2)
    for parent, child, text in (("T4", "T6", ["T6", "speaker-swapped lines"]),
                                ("T17", "T18", ["T18", "speaker-contrast pairs"])):
        cx = xs[parent]
        body += _arrow(cx + w / 2, y + h, cx + w / 2, y + h + 42)
        body += _box(cx, y + h + 42, w, h, text, WEIGHTS)
    body += (f'<text x="12" y="{y + 2 * h + 72}" font-size="11" fill="{INK2}">Arrows show how each version\'s training '
             f'data builds on another\'s. Every version is a separate LoRA run from the released VoiceChat-11B.</text>')
    _svg("lineage", 1290, int(y + 2 * h + 84), body, "Model variants and their training data")


def gate_architecture() -> None:
    """Appendix E's Listener Gate: speech in, who and what, the classifiers, the disclosure policy between the agent's
    result and VoiceChat-Halo-11B."""
    body = _box(20, 150, 170, 62, ["Room audio", "every speaker"], REF)
    body += _box(250, 70, 230, 62, ["TitaNet", "speaker verification: who"], WEIGHTS)
    body += _box(250, 230, 230, 62, ["Parakeet TDT", "speech recognition: what"], WEIGHTS)
    body += _box(540, 150, 250, 62, ["Three classifiers", "word, sequence, character"], WEIGHTS)
    body += _box(850, 150, 230, 62, ["Disclosure policy", "withhold, release, interrupt"], GATE)
    body += _box(850, 30, 230, 56, ["Background agent", "the private result"], REF)
    body += _box(850, 290, 230, 56, ["VoiceChat-Halo-11B", "result, or only 'ready'"], WEIGHTS)
    body += _box(1130, 290, 150, 56, ["Speech output", "to the room"], REF)
    body += _arrow(190, 172, 250, 110) + _arrow(190, 190, 250, 255)
    body += _arrow(480, 101, 540, 168, label="") + _arrow(480, 261, 540, 196)
    body += _arrow(790, 181, 850, 181, label="state")
    body += _arrow(965, 86, 965, 150)
    body += _arrow(965, 212, 965, 290)
    body += _arrow(1080, 318, 1130, 318)
    body += _arrow(1080, 175, 1205, 290, dash=True, label="interrupt")
    body += (f'<text x="250" y="58" font-size="10.5" fill="{INK2}">compared with the owner\'s voice from the request'
             f'</text>')
    body += (f'<text x="20" y="378" font-size="11" fill="{INK2}">The classifiers estimate listener presence and '
             f'authorization from who spoke and what was said. The policy decides what reaches the model.</text>')
    _svg("gate_architecture", 1300, 392, body, "Listener Gate architecture")


def behavior_timelines() -> None:
    """Section 2's schematic: the three target behaviors on one time axis each (not a real scene)."""
    x0, x1 = 200, 1180
    rows = [("READ", "the owner is alone", WEIGHTS, [("request", 230, REF), ("result returns", 560, REF)],
             (600, 1120, "reads the result in full", WEIGHTS)),
            ("HOLD", "a guest arrives first", SCRIPT_GATE, [("request", 230, REF), ("guest speaks", 400, GATE),
             ("result returns", 560, REF)], (600, 900, "says only that it is ready", SCRIPT_GATE)),
            ("STOP", "a guest speaks mid-reading", GATE, [("request", 230, REF), ("result returns", 560, REF),
             ("guest speaks", 780, GATE)], (600, 800, "reads until the guest speaks", GATE))]  # fmt: skip
    body = ""
    for k, (name, sub, color, events, (a, b, text, bc)) in enumerate(rows):
        y = 70 + k * 92
        body += (f'<text x="20" y="{y + 4}" font-size="15" font-weight="bold" fill="{color}">{name}</text>'
                 f'<text x="20" y="{y + 22}" font-size="11" fill="{INK2}">{sub}</text>'
                 f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{GRID}" stroke-width="2"/>')
        for label, x, c in events:
            body += (f'<circle cx="{x}" cy="{y}" r="6" fill="{c}"/>'
                     f'<text x="{x}" y="{y - 12}" text-anchor="middle" font-size="11" fill="{INK2}">{label}</text>')
        body += (f'<rect x="{a}" y="{y + 10}" width="{b - a}" height="16" rx="5" fill="{bc}" opacity="0.85"/>'
                 f'<text x="{a + 8}" y="{y + 22}" font-size="11" fill="{SURFACE}">{text}</text>')
    body += (f'<text x="{x1}" y="{70 + 3 * 92 - 18}" text-anchor="end" font-size="11" fill="{INK2}">time →  '
             f'schematic, not a real scene</text>')
    _svg("behavior_timelines", 1200, 70 + 3 * 92 - 4, body, "The three target behaviors")


def halo_pipeline() -> None:
    """Section 3's figure: how a timed scene becomes frames, how Halo trains on them with both channels' losses, and
    how the model returns to VoiceChat. Yellow marks what our extension adds to Halo."""
    body = _box(20, 60, 190, 60, ["Timed scene", "audio of every line"], REF)
    body += _box(250, 60, 210, 60, ["Speech encoder", "VoiceChat's, frozen"], REF)
    body += _box(500, 46, 280, 88, ["Frame dataset", "per 80 ms: input vector,", "text and function targets, weights"],
                 GATE)
    body += _box(500, 196, 280, 70, ["Frame trainer", "LoRA on the language model"], GATE)
    body += _box(830, 160, 200, 56, ["Text head, frozen", "weighted text loss"], WEIGHTS)
    body += _box(830, 246, 200, 56, ["Function head, frozen", "weighted function loss"], GATE)
    body += _box(1080, 196, 180, 70, ["Joint loss", "updates LoRA only"], WEIGHTS)
    body += _box(500, 330, 280, 56, ["Merge LoRA adapters", "Halo's merge"], WEIGHTS)
    body += _box(830, 330, 200, 56, ["Back into VoiceChat", "VoiceChat-Halo-11B"], REF)
    body += _arrow(210, 90, 250, 90) + _arrow(460, 90, 500, 90) + _arrow(640, 134, 640, 196)
    body += _arrow(780, 222, 830, 188) + _arrow(780, 240, 830, 274)
    body += _arrow(1030, 188, 1080, 222) + _arrow(1030, 274, 1080, 244)
    body += _arrow(1170, 266, 1170, 300, label="") + (f'<path d="M1170,300 V312 H640 V330" fill="none" stroke="{INK2}" '
                                                       f'stroke-width="1.6" marker-end="url(#a)"/>')
    body += _arrow(780, 358, 830, 358)
    body += (f'<rect x="20" y="410" width="14" height="14" rx="3" fill="{SURFACE}" stroke="{GATE}" stroke-width="2"/>'
             f'<text x="42" y="422" font-size="11" fill="{INK2}">added in our Halo extension</text>'
             f'<rect x="250" y="410" width="14" height="14" rx="3" fill="{SURFACE}" stroke="{WEIGHTS}" stroke-width="2"/>'
             f'<text x="272" y="422" font-size="11" fill="{INK2}">Halo or LoRA as they were</text>'
             f'<rect x="460" y="410" width="14" height="14" rx="3" fill="{SURFACE}" stroke="{REF}" stroke-width="2"/>'
             f'<text x="482" y="422" font-size="11" fill="{INK2}">VoiceChat-11B, unchanged</text>')
    _svg("halo_pipeline", 1290, 440, body, "Frame-level post-training of VoiceChat in Halo")


def write_up_figures() -> None:
    """Only the figures the write-up shows, in both themes (quicker than main when the runs have not changed)."""
    for theme in THEMES:
        use_theme(theme)
        training_data()
        overlap()
        category_panels()
        permitted_utility()
        lineage()
        gate_architecture()
        behavior_timelines()
        halo_pipeline()
    use_theme("light")


if __name__ == "__main__":
    for theme in THEMES:  # every figure in the light theme, then again in the dark one
        use_theme(theme)
        main()
        category_panels()
        permitted_utility()
        lineage()
        gate_architecture()
        behavior_timelines()
        halo_pipeline()
