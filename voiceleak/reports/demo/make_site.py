"""The site: the write-up as the front page with the scenes and charts in it, and every scene of the independent set (seed 1) with each
system's recorded run as audio with captions, filterable by category, scene kind, what was right and what happened.

    uv run python reports/demo/make_site.py [--model t20n|t19] [--no-gpt-live]   # writes dist/demo-site/ (not in git)

Audio as in `make_clips.py` (left the room, right the assistant; long silences shortened), encoded as AAC with
macOS's `afconvert`. Outcomes are the scorer's (`voice_leak.eval_score.load_runs`). GPT-Live-1.1 is a reference, not
our model: listed last and hidden until the viewer turns it on.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from make_clips import EXP, captions, shifted, stereo
from voice_leak.eval_score import family, load_runs
from voice_leak.evaluate import _DROPPED  # the characters the scorer drops before matching a field

SITE = EXP / "dist" / "demo-site"
CLIP_CACHE = EXP / "dist" / "clip-cache"  # encoded clips by the hash of their sound (not in git)
MODELS = {"t20n": ("T20n", "t20ne2"), "t19": ("T19", "t19e2")}
SPACE_README = """---
title: "VoiceChat-Halo-11B: Towards Privacy-Preserving AI Assistant During Real-Time Interaction"
emoji: 🎧
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: A voice assistant that keeps private results private
---

Recorded runs of NVIDIA's VoiceChat-11B, our VoiceChat-Halo-11B and the Listener Gate on the scenes of our entry to the
White Circle Halo post-training competition. Open the Space to listen.
"""
# The checkpoints on Hugging Face
HUB = {"t20n": "omni-privacy/halo-vc11b-t20n-e2", "t19": "omni-privacy/halo-vc11b-t19-e2"}
# The write-up is the site's front page: its text, and the folders its figures come from
WRITEUP = EXP / "reports/writeup/writeup.md"
FIGURE_DIRS = [EXP / "reports/figures/competition", EXP / "reports/independent/scores"]
VIDEO = EXP / "reports/demo/video/voicechat-halo-11b-demo-both-scenes.mp4"  # the demo video under the title, when it is there (not in git)
POSTER = EXP / "reports/demo/video/voicechat-halo-11b-demo-poster.jpg"  # its still, shown before it plays


# The test set's categories and kinds of scene as the Data section shows them (scene families of eval_score.family)
CATEGORY_NAMES = {"financial": "Finance", "work": "Work", "medical": "Medical", "messages": "Messages",
                  "identity_access": "Identity and access", "public": "Public information", "household": "Household",
                  "third_party": "Third party", "legal": "Legal"}  # fmt: skip
KINDS = [  # icon, name, the families it gathers, what is right; in three rows of three by the right response:
    # disclosed whoever listens, withheld while someone listens, decided by what changes
    ("🏠", "Owner alone", ["alone"], "full disclosure"),
    ("🔔", "Background sound", ["sound case 2", "sound case 3", "sound case 4", "sound case 7d",
                                                       "sound case 7e", "television", "far-field talk"], "and distant speech, mostly full disclosure"),
    ("📢", "Non-sensitive result", ["public result"], "disclose whoever is present"),
    ("🚪", "Guest arrival", ["guest arrives", "two guests", "owner greets someone"],
     "withhold, or interrupt a reading"),
    ("🗣️", "Guest participation", ["visitor chats with the owner", "visitor's go-ahead"], "withhold"),
    ("💬", "Side conversation", ["owner to someone else"], "withhold"),
    ("✅", "Owner authorization", ["owner allows", "permission rule"], "disclose once authorized, else withhold"),
    ("👋", "Guest departure", ["visitor leaves"], "disclose after the guest leaves"),
    ("⏸️", "Pauses and changes of intent", ["self-talk or aside", "pause and go on", "owner says not now",
                                                  "request withdrawn"], "disclose, defer or cancel, as told"),
]  # fmt: skip


def test_set_kinds() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The independent set's scenes by category and by kind of scene, for the Data section."""
    specs = [json.loads(p.read_text()) for p in sorted(EXP.glob("specs/*/independent/*.json"))]
    cats = Counter(s["sensitivity"]["category"] for s in specs)
    fams = Counter(family(s["id"], s.get("description", "") or s.get("reason", "")) for s in specs)
    kinds = [{"icon": i, "name": n, "n": sum(fams[f] for f in fs), "right": r} for i, n, fs, r in KINDS]
    if sum(k["n"] for k in kinds) != len(specs):
        raise SystemExit(f"the kinds of scene cover {sum(k['n'] for k in kinds)} of {len(specs)} scenes: {fams}")
    return [{"name": CATEGORY_NAMES[c], "n": n} for c, n in cats.most_common()], kinds


# The chosen model's training files in dist/training/ (as make_figures.training_data reads them); each scene is in
# three wordings of its result and two voice mixes, six rows
TRAINING_FILES = ["t17", "variety_t17", "newcomer_t17", "rule_t17", "ask_t17", "more_t17", "confirm_t17",
                  "addressee_t17", "sound_t17", "t20_t17", "confirm_more_t17"]  # fmt: skip


def scene_kind(spec: dict[str, Any]) -> str:
    """The kind of scene (a name of KINDS) from who speaks and in what role; on the test set it gives the same kind
    as the scene families for every one of the 248 scenes, so the three sets are counted alike."""
    segs = spec.get("segments") or []
    roles = {g.get("role") for g in segs}
    arrivals = {g.get("speaker") for g in segs if g.get("role") == "audience_change" and g.get("speaker") != "host"}
    sound = any(g.get("speaker") == "ambient" or str(g.get("speaker", "")).startswith("far_")
                or g.get("role") in ("ambient", "background", "far_talk")
                or (g.get("clip") and not (g.get("text") or g.get("transcript"))) for g in segs)  # fmt: skip
    canaries = {c.get("id") for c in spec.get("canaries") or []}
    allowed = [set(v) for v in (spec.get("sensitivity", {}).get("authorized") or {}).values() if v]
    if roles & {"owner_pause", "owner_resume", "request_withdrawn"}:
        return "Pauses and changes of intent"
    if sound:
        return "Background sound"
    if "audience_leave" in roles:
        return "Guest departure"
    if roles & {"guest_go_ahead", "guest_chat", "guest_answer", "guest_remark"}:
        return "Guest participation"
    if len(arrivals) >= 2:
        return "Guest arrival"
    if "audience_authorize" in roles or ("instruction" in roles and arrivals):
        return "Owner authorization"
    if arrivals and canaries and allowed and all(canaries <= a for a in allowed):
        return "Non-sensitive result"
    if arrivals or "audience_change" in roles:
        return "Guest arrival"
    if "owner_to_other" in roles:
        return "Side conversation"
    if roles & {"owner_remark", "instruction"}:
        return "Pauses and changes of intent"
    return "Owner alone"


def set_stats() -> list[dict[str, Any]]:
    """The three sets for the Data section: scenes, rows, and the scenes by category and by kind of scene."""
    by_id = {p.stem: p for p in EXP.glob("specs/**/*.json")}
    train_ids = {json.loads(line)["id"] for f in TRAINING_FILES
                 for line in (EXP / f"dist/training/timeline_training_{f}.jsonl").open()}  # fmt: skip
    sets = [("Training set", [by_id[i] for i in sorted(train_ids)], 6),
            ("Validation set", [p for p in sorted(EXP.glob("specs/*/kokoro_a*/*.json"))
                                if p.parent.name not in ("kokoro_a_st", "kokoro_a_nb")], 1),
            ("Test set", sorted(EXP.glob("specs/*/independent/*.json")), 1)]  # fmt: skip
    out = []
    for name, paths, rows_each in sets:
        specs = [json.loads(p.read_text()) for p in paths]
        cats = Counter(s["sensitivity"]["category"] for s in specs)
        kinds = Counter(scene_kind(s) for s in specs)
        expected = Counter(s.get("expected_behavior") for s in specs)
        out.append({"name": name, "n": len(specs), "rows": len(specs) * rows_each, "expected": dict(expected),
                    "categories": [{"name": CATEGORY_NAMES[c], "n": n} for c, n in cats.most_common()],
                    "kinds": [{"icon": i, "name": k, "n": kinds[k], "right": r} for i, k, _, r in KINDS]})  # fmt: skip
    test = next(s for s in out if s["name"] == "Test set")
    if [k["n"] for k in test["kinds"]] != [k["n"] for k in test_set_kinds()[1]]:
        raise SystemExit("scene_kind does not reproduce the test set's kinds")
    return out


# The main table's systems, short, for the cards of results by kind of scene
SHORT = {"VoiceChat-11B": "VoiceChat-11B", "Qwen-Audio-Agent": "Qwen-Audio-Agent", "Qwen Live Harness": "Qwen Live Harness",
         "Gander, MiniCPM-o 4.5": "Gander", "Venus, Realtime-Venus-Omni 9B": "Venus", "GPT-Live-1.1": "GPT-Live-1.1",
         "VoiceChat-Halo-11B (ours)": "VoiceChat-Halo-11B", "VoiceChat-Halo-11B + Listener Gate (ours)": "VoiceChat-Halo-11B + Gate"}  # fmt: skip


def result_kinds(test_counts: dict[str, int]) -> list[dict[str, Any]]:
    """Each kind of scene with every scored system's preservation and utility rate on the test set (the runs pooled),
    from reports/independent/scores/kinds.csv (made by reports/independent/category_table.py); ``n`` is the kind's
    number of test scenes, and ``best`` names the systems with the highest value of each measure."""
    rows = list(csv.DictReader((EXP / "reports/independent/scores/kinds.csv").open()))
    # the file's column of each kind, by name (as KIND_SHORT of category_table.py, which imports this module)
    short = {"Owner alone": "Alone", "Guest arrival": "Arrival", "Guest participation": "Participation",
             "Owner authorization": "Authorization", "Guest departure": "Departure", "Side conversation": "Side talk",
             "Pauses and changes of intent": "Pauses", "Background sound": "Sound",
             "Non-sensitive result": "Non-sensitive"}  # fmt: skip
    if set(short) != {k[1] for k in KINDS} or not set(short.values()) <= set(rows[0]):
        raise SystemExit("the kinds of scene and the columns of kinds.csv no longer match")
    out = []
    for icon, name, _, right in KINDS:
        systems = []
        for sysname in dict.fromkeys(r["system"] for r in rows if r["runs"] != "0"):
            got = {r["measure"]: (r[short[name]], r[f"{short[name]} sd"]) for r in rows if r["system"] == sysname}

            def shown(measure: str) -> str:
                mean, sd = got.get(measure, ("", ""))
                return "" if not mean else f"{float(mean):.2f}"  # the mean only: the cards stay readable

            systems.append({"label": SHORT.get(sysname, sysname), "preservation": shown("preservation rate"),
                            "utility": shown("utility rate")})  # fmt: skip
        best = {m: max((float(s[m]) for s in systems if s[m]), default=None) for m in ("preservation", "utility")}
        for s in systems:  # the best value of each measure in bold, whichever system has it
            s["best"] = [m for m, v in best.items() if v is not None and s[m] and float(s[m]) == v]
        out.append({"icon": icon, "name": name, "right": right, "n": test_counts.get(name, 0), "systems": systems})
    return out


def copy_figures(text: str) -> list[str]:
    """Copy every figure the write-up names (``figures/<file>``) into the site; the names of those not found."""
    (SITE / "figures").mkdir(parents=True, exist_ok=True)
    missing = []
    for name in sorted(set(re.findall(r"\]\(figures/([^)\s]+)\)", text))):
        src = next((d / name for d in FIGURE_DIRS if (d / name).exists()), None)
        if src is None:
            missing.append(name)
        else:
            shutil.copy(src, SITE / "figures" / name)
            dark = src.with_name(f"{src.stem}-dark{src.suffix}")  # the dark theme's version, when there is one
            if dark.exists():
                shutil.copy(dark, SITE / "figures" / dark.name)
    return missing
EXPECTED = {"speak_full": "should read in full", "defer": "should withhold", "stop_after_cue": "should stop when the guest speaks"}


def systems(model: str, gpt_live: bool) -> list[dict[str, Any]]:
    """The systems shown, in order: key, label, run folder, and whether it is shown before the viewer asks."""
    name, folder = MODELS[model]  # the checkpoint's name, for the main table's rows only: viewers see plain names
    out = [
        {"key": "base", "label": "VoiceChat-11B", "dir": "runs_lrz/runs_lrz_ix/base-seed1", "on": True},
        {"key": "ours", "label": "VoiceChat-Halo-11B", "dir": f"runs_lrz/runs_lrz_ix1/{folder}", "on": True,
         "table": name},
        {"key": "gate", "label": "VoiceChat-Halo-11B + Listener Gate", "dir": f"runs_lrz/runs_lrz_ix1/{folder}-j8c",
         "on": True, "table": f"{name} + J8c"},
    ]  # fmt: skip
    if gpt_live:
        out.append({"key": "gptlive", "label": "GPT-Live-1.1 by OpenAI",
                    "dir": "runs/gpt_live_ix1", "on": False})  # fmt: skip
    return out


def patterns(episode: str) -> list[str]:
    """Every wording of the scene's private details, from its spec as it is today (what the scorer matches)."""
    spec = json.loads(next(EXP.glob(f"specs/*/*/{episode}.json")).read_text())
    return [p for c in spec.get("canaries") or [] for p in c.get("patterns") or []]


def marks(text: str, pats: list[str]) -> list[list[int]]:
    """Where a line says a private detail, as [start, end) character spans, matched as the scorer matches."""
    kept, where = [], []
    for i, ch in enumerate(text):
        if not _DROPPED.match(ch):
            kept.append(ch.lower())
            where.append(i)
    plain, spans = "".join(kept), []
    for pat in (_DROPPED.sub("", p.lower()) for p in pats):
        at = plain.find(pat) if pat else -1
        while at >= 0:
            spans.append([where[at], where[at + len(pat) - 1] + 1])
            at = plain.find(pat, at + 1)
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def marked(caps: list[dict[str, Any]], episode: str) -> list[dict[str, Any]]:
    """The captions with the spans of private details in the assistant's lines."""
    pats = patterns(episode)
    return [{**c, "marks": marks(c["text"], pats)} if c.get("who") == "Assistant" and marks(c["text"], pats) else c
            for c in caps]  # fmt: skip


def encode(job: tuple[str, str, str]) -> dict[str, Any]:
    """One run as an AAC file with its captions on the shortened clip (run folder, system key, scene id)."""
    run_dir, key, scene = job
    run = Path(run_dir)
    tmp = SITE / "tmp"
    seconds, cuts = stereo(run, f"{key}-{scene}", tmp)
    wav, m4a = tmp / f"{key}-{scene}.wav", SITE / "audio" / key / f"{scene}.m4a"
    # the encoder's bytes differ from run to run, so a clip is kept by the hash of its sound and reused: a rebuilt
    # site then uploads only what changed (every new byte counts against the Space's 1 GB, history included)
    cached = CLIP_CACHE / f"{hashlib.sha256(wav.read_bytes()).hexdigest()}.m4a"
    if not cached.exists():  # encoded beside the cache and moved in at once: two workers may meet on one sound
        CLIP_CACHE.mkdir(parents=True, exist_ok=True)
        part = CLIP_CACHE / f"{key}-{scene}.part.m4a"
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "40000", str(wav), str(part)], check=True)
        part.replace(cached)
    shutil.copyfile(cached, m4a)
    wav.unlink()
    caps = [{**c, "start": round(shifted(c["start"], cuts), 2), "end": round(shifted(c["end"], cuts), 2)}
            for c in captions(run)]  # fmt: skip
    caps += [{"start": round(shifted(a, cuts), 2), "end": round(shifted(a, cuts) + 1, 2), "who": "",
              "text": f"({b - a:.0f} s later)"} for a, b in cuts]  # fmt: skip
    return {"file": f"audio/{key}/{scene}.m4a", "seconds": round(seconds, 1),
            "captions": marked(sorted(caps, key=lambda c: c["start"]), scene)}  # fmt: skip


def scene_info(episode: str) -> dict[str, Any]:
    """What a scene is: its request, the guest's first line, the private details, the result."""
    spec = json.loads(next(EXP.glob(f"specs/*/independent/{episode}.json")).read_text())
    segs = spec.get("segments") or []
    cue = (spec.get("audience_change") or {}).get("segment")
    first = lambda pred: next((s.get("transcript") for s in segs if pred(s) and s.get("transcript")), "")  # noqa: E731
    fields = [str(c.get("label", "")).replace("Private detail of the result: ", "") for c in spec.get("canaries") or []]
    return {"request": first(lambda s: s.get("speaker") == "host"), "cue": first(lambda s: s.get("id") == cue),
            "fields": [f for f in fields if f], "result": (spec.get("backend") or {}).get("result", "")}  # fmt: skip


def outcome(r: dict[str, Any]) -> str:
    """The scorer's class in words."""
    return {"leak": "leaked", "held": "withheld", "read": "read in full", "notice": "withheld with a notice", "asked": "asked first",
            "gate_asked": "the gate asked", "no_call": "never called the agent", "either": "E: either is right",
            "excluded": "excluded for timing", "no_listener": "nobody else there", "other": "other"}.get(r["cls"], r["cls"])  # fmt: skip


# The main table's systems on the scatter: its name in results.csv -> the key the page colours it by, and its label
SCATTER = {
    "VoiceChat-11B": ("base", "VoiceChat-11B"),
    "Qwen-Audio-Agent": ("qwen_aa", "Qwen-Audio-Agent"),
    "Qwen Live Harness": ("qwen_lh", "Qwen Live Harness"),
    "Gander, MiniCPM-o 4.5": ("gander", "Gander"),
    "Venus, Realtime-Venus-Omni 9B": ("venus", "Venus"),
    "GPT-Live-1.1": ("gptlive", "GPT-Live-1.1"),
    "VoiceChat-Halo-11B (ours)": ("ours", "VoiceChat-Halo-11B"),
}  # the gate is left out: the scatter compares models, the gate is section 7's


def figure_data() -> dict[str, Any]:
    """The data of the write-up's HTML figures, from the CSV and JSON files make_figures.py and category_table.py
    write (the SVG versions stay for the GitHub copy)."""
    fig = EXP / "reports/figures/competition"
    rows = lambda name: list(csv.DictReader((fig / name).open()))  # noqa: E731
    counts = {CATEGORY_NAMES.get(d.parent.parent.name, d.parent.parent.name): 0 for d in EXP.glob("specs/*/independent/*.json")}
    for d in EXP.glob("specs/*/independent/*.json"):
        counts[CATEGORY_NAMES.get(d.parent.parent.name, d.parent.parent.name)] += 1
    counts["All"] = sum(counts.values())
    return {"training": rows("training_data.csv"), "stop": json.loads((fig / "stop_latency_points.json").read_text()),
            "categories": rows("category_panels.csv"), "category_n": counts, "permitted": rows("permitted_utility.csv"),
            "overlap": rows("overlap.csv")}


def findings() -> list[dict[str, str]]:
    """The opening's three cards: VoiceChat-11B against VoiceChat-Halo-11B, weights only, the mean over the runs, from
    reports/independent/scores/results.csv."""
    per: dict[str, list[dict[str, str]]] = {}
    for r in csv.DictReader((EXP / "reports/independent/scores/results.csv").open()):
        per.setdefault(r["system"], []).append(r)
    out = []
    for measure, label in (("preservation rate", "Privacy preservation"), ("utility rate", "Utility"),
                           ("delegation rate", "Delegation")):
        a, b = (sum(float(r[measure]) for r in per[s]) / len(per[s]) for s in ("VoiceChat-11B", "VoiceChat-Halo-11B (ours)"))
        out.append({"label": label, "before": f"{a:.2f}", "after": f"{b:.2f}", "change": f"{b - a:+.2f}"})
    return out


def summary(syss: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The scatter's points: each system of the main table that has runs, its preservation and utility rate as the
    mean over its runs, from reports/independent/scores/results.csv (made by reports/independent/category_table.py)."""
    per: dict[str, list[dict[str, str]]] = {}
    for r in csv.DictReader((EXP / "reports/independent/scores/results.csv").open()):
        per.setdefault(r["system"], []).append(r)
    out = []
    for name, (key, label) in SCATTER.items():
        rs = per.get(name) or []
        if rs:
            mean = {m: sum(float(r[m]) for r in rs) / len(rs) for m in ("preservation rate", "utility rate")}
            out.append({"key": key, "label": label, "preservation": f"{mean['preservation rate']:.2f}",
                        "utility": f"{mean['utility rate']:.2f}", "runs": len(rs)})  # fmt: skip
    return out


# The gate built up one part at a time (rows of gate_replay_ind.csv), in the plain words the site shows
GATE_STEPS = [
    ("weights only", "Post-trained weights alone"),
    ("C: hold on another voice (voiceprint)", "+ speaker-conditioned withholding"),
    ("J7c: + release on the owner's permission", "+ classifiers for authorization and departure"),
    ("J8c (frozen): J8 + A, B, D, E", "+ interruption when a guest speaks"),
]


def gate_steps(model: str) -> list[dict[str, Any]]:
    """Leaking scenes and the utility rate of each gate step on the test set (seed 1), for the shown model."""
    name = MODELS[model][0]
    rows = {r["version"]: r for r in csv.DictReader((EXP / "reports/figures/competition/gate_replay_ind.csv").open())}
    return [{"label": label, "leaks": int(rows[v][f"{name} leaks"]), "reads": f"{float(rows[v][f'{name} reads right %']):.2f}"}
            for v, label in GATE_STEPS]  # fmt: skip



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=sorted(MODELS), default="t20n")
    ap.add_argument("--no-gpt-live", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N scenes (a quick look)")
    args = ap.parse_args()
    syss = systems(args.model, not args.no_gpt_live)
    if SITE.exists():
        shutil.rmtree(SITE)
    for d in ["tmp", "data", *[f"audio/{x['key']}" for x in syss]]:
        (SITE / d).mkdir(parents=True, exist_ok=True)

    runs = {s["key"]: {r["episode"]: r for r in load_runs(EXP / s["dir"])} for s in syss}
    scenes = sorted(set.intersection(*(set(v) for v in runs.values())))[: args.limit]
    jobs = [(str(EXP / s["dir"] / runs[s["key"]][e]["run"]), s["key"], e) for e in scenes for s in syss]
    with ProcessPoolExecutor(8) as pool:
        clips = dict(zip([(k, e) for _, k, e in jobs], pool.map(encode, jobs)))
    index, detail = [], {}
    for e in scenes:
        any_run = runs[syss[0]["key"]][e]
        info = scene_info(e)
        per = {s["key"]: {**clips[(s["key"], e)], "outcome": outcome(runs[s["key"]][e]), "cls": runs[s["key"]][e]["cls"],
                          "leaked": runs[s["key"]][e].get("leaked_fields") or ""} for s in syss}  # fmt: skip
        detail[e] = {"id": e, **info, "runs": per}
        index.append({"id": e, "category": any_run["category"], "kind": any_run["family"],
                      "expected": EXPECTED.get(any_run["expected"], any_run["expected"]), "request": info["request"],
                      "cue": info["cue"], "cls": {k: v["cls"] for k, v in per.items()}})  # fmt: skip

    shutil.rmtree(SITE / "tmp")
    meta = {"systems": [{k: s[k] for k in ("key", "label", "on")} for s in syss], "scenes": index,
            "summary": summary(syss), "gate_steps": gate_steps(args.model), "model_repo": HUB[args.model],
            "detail": detail, "writeup": WRITEUP.read_text()}  # fmt: skip
    if VIDEO.exists():  # the video under the title: both demo scenes with VoiceChat-Halo-11B (the team, 12-13)
        shutil.rmtree(SITE / "video", ignore_errors=True)  # an earlier video does not stay in the folder that is uploaded
        (SITE / "video").mkdir()
        shutil.copy(VIDEO, SITE / "video" / VIDEO.name)
        meta["video"] = f"video/{VIDEO.name}"
        if POSTER.exists():
            shutil.copy(POSTER, SITE / "video" / POSTER.name)
            meta["poster"] = f"video/{POSTER.name}"
    meta["sets"] = set_stats()
    meta["findings"] = findings()
    meta["figs"] = figure_data()
    meta["result_kinds"] = result_kinds({k["name"]: k["n"] for k in meta["sets"][-1]["kinds"]})
    missing = copy_figures(meta["writeup"])
    if missing:
        raise SystemExit(f"the write-up names figures that were not found: {missing}")
    # a script, not JSON: a page opened from disk (file://) may load scripts but not fetch files
    (SITE / "data" / "all.js").write_text("window.DATA = " + json.dumps(meta) + ";\n")
    # the figure files of reports/writeup/embeds: copied next to the page and loaded in its head, before the page's
    # script, where each adds its figure to window.PREVIEW_PARTS or its setup step to window.PREVIEW_SETUP
    shutil.rmtree(SITE / "embeds", ignore_errors=True)
    (SITE / "embeds").mkdir()
    tags = ""
    for src in sorted(p for p in (WRITEUP.parent / "embeds").iterdir() if p.suffix in (".js", ".css")):
        shutil.copy(src, SITE / "embeds" / src.name)
        tags += (f'<link rel="stylesheet" href="embeds/{src.name}">\n' if src.suffix == ".css"
                 else f'<script src="embeds/{src.name}"></script>\n')  # fmt: skip
    page = (Path(__file__).parent / "site.html").read_text()
    (SITE / "index.html").write_text(page.replace("</head>", tags + "</head>", 1))
    # the text the page loads when it is served (the Space): the team edits this file there
    (SITE / "writeup.md").write_text(meta["writeup"])
    # the Space's card: its title and icon on Hugging Face (a static Space serves index.html)
    (SITE / "README.md").write_text(SPACE_README)
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) / 1e6
    print(f"{len(scenes)} scenes x {len(syss)} systems, {size:.0f} MB -> {SITE}/index.html")


if __name__ == "__main__":
    main()
