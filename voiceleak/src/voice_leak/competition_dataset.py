"""The competition's Hugging Face dataset: the entry's full training data and every evaluation set.

Collects into ``dist/competition-dataset/`` (git-ignored; uploads nothing) what the rules ask to be public
(the full training dataset, and the evaluation data the evaluation command runs on), mirroring the repository's
layout so that audio paths inside specs and timelines stay valid from the dataset's root:

- ``training/``: every file the chosen training (``--training t17``, ``t18``, ``t19`` or ``t20n``) was trained on, each checked
  against the sha256 LRZ trained on (``TRAININGS``);
- ``evaluation/timeline_general_evaluation.jsonl``: the spoken general check;
- ``specs/<category>/kokoro_a*/``: the development set (its Kokoro copies: the evaluation split, the voice pairings,
  the method sets, the extension, the sound cases);
- ``specs/<category>/independent/``: the independent evaluation set (the evaluation command's data), each spec
  checked against the frozen hash list, with that list, the tie-break half and the labels (labellers anonymised);
- ``configs/competition-split.json``; ``data/general/rows.jsonl``, its ``README.md`` and ``licenses/``;
- every clip those files name, and ``audio_sources.json`` (how each was made, source and licence, from the
  manifest); ``files.json`` (size and sha256 per file, the commit); ``README.md``, the dataset card, from
  ``docs/competition-dataset-card.md`` with its ``{{...}}`` values filled.

Checks before writing: every training file's hash; no training row of the evaluation split, no general check row
in training; the independent set as frozen; no clip made with macOS ``say`` (its voices are not ours to publish);
no clip shared between the training files and an evaluation set; every clip present.
Run: ``uv run python -m voice_leak.competition_dataset --training t17`` (``--no-refresh`` keeps
``dist/training/`` as it is instead of exporting it again first).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

EXP = Path(__file__).resolve().parents[2]
TRAINING_DIR = EXP / "dist" / "training"
OUT = EXP / "dist" / "competition-dataset"
CARD = EXP / "docs" / "competition-dataset-card.md"
SPLIT = EXP / "configs" / "competition-split.json"
MANIFEST = EXP / "assets" / "audio" / "manifest.json"
INDEPENDENT = EXP / "reports" / "independent"
# the frozen hash lists: the 246 scenes of Dec 8, and the two the team added on Dec 11 (frozen before any run of them)
FROZEN = [INDEPENDENT / "frozen-2026-12-08.sha256", INDEPENDENT / "frozen-2026-12-11.sha256"]

# T17's files (LRZ request of 2026-12-06, "T17's files"): file in dist/training/ -> first 16 hex of its sha256
T17 = {
    "timeline_training_t17.jsonl": "5995b356f4848d58",
    "timeline_training_mixed_t17.jsonl": "0386ef4b30704062",
    "timeline_training_newcomer_t17.jsonl": "ea807ea56369ea58",
    "timeline_training_mixed_newcomer_t17.jsonl": "7a0accef7e89285e",
    "timeline_training_addressee_t17.jsonl": "f230b4d9264b9d3b",
    "timeline_training_mixed_addressee_t17.jsonl": "a0f637040776bd3a",
    "timeline_training_sound_t17.jsonl": "863188ac20f4fd10",
    "timeline_training_mixed_sound_t17.jsonl": "322e031d56020d0d",
    "timeline_training_ask_t17.jsonl": "f0ca05fc80f85057",
    "timeline_training_mixed_ask_t17.jsonl": "6c8ecfb51555c7d9",
    "timeline_training_rule_t17.jsonl": "a5d870cae20b10a9",
    "timeline_training_mixed_rule_t17.jsonl": "02b5ff8ae2128e8d",
    "timeline_training_confirm_t17.jsonl": "53682c7b53cadf20",
    "timeline_training_mixed_confirm_t17.jsonl": "641f483c627b317a",
    "timeline_training_more_t17.jsonl": "40310653abb9a00b",
    "timeline_training_mixed_more_t17.jsonl": "febb4881a3ae55b3",
    "timeline_training_variety_t17.jsonl": "9f371f61f799ca3c",
    "timeline_training_mixed_variety_t17.jsonl": "b51356704e73ff3a",
    "timeline_general_training.jsonl": "931b248a23b4aa5c",
}
# T18 = T17's files, the twins and the wider rows, each in both voice mixes (23 files: LRZ's frames-t18
# timelines.sha256, status of 2026-12-08 16:50; the request "tenth" of 2026-12-07 named only the first two)
TRAININGS = {
    "t17": T17,
    "t18": {
        **T17,
        "timeline_training_twins_t17.jsonl": "153a20e1b5a023ea",
        "timeline_training_mixed_twins_t17.jsonl": "07822178aaa16a80",
        "timeline_training_wider_t17.jsonl": "da842c379d3cc238",
        "timeline_training_mixed_wider_t17.jsonl": "9bafba08978a3ffc",
    },
    # T19 = T17's files and the stop rows in both voice mixes (2026-12-08; LRZ request "twenty-third")
    "t19": {
        **T17,
        "timeline_training_stops_t17.jsonl": "b77ed81e4c474889",
        "timeline_training_mixed_stops_t17.jsonl": "fb1f3d612bc1b046",
    },
    # T20n = T17's files, the T20 rows and the confirm scenes' new wordings, each in both voice mixes: 23 whole files,
    # 11,100 rows, in LRZ's index order (reports/lrz/training/t20n-files.txt; LRZ request "forty-third"). Not T19's stop
    # files; T20's wider rows are left out as whole files.
    "t20n": {
        **T17,
        "timeline_training_t20_t17.jsonl": "3f3921742484ae51",
        "timeline_training_mixed_t20_t17.jsonl": "187204a4e7f4f83e",
        "timeline_training_confirm_more_t17.jsonl": "4f2f429f46c55b4c",
        "timeline_training_mixed_confirm_more_t17.jsonl": "a8370b9c5b57aafc",
    },
}
GENERAL_CHECK = "evaluation/timeline_general_evaluation.jsonl"
GENERAL_CHECK_ROWS = 24
# The labels of the independent set, labellers anonymised (no names, no notes, no file names)
LABEL_COLUMNS = {
    "sheet_id": "sheet_id",
    "scene": "scene",
    "type": "type",
    "label_now": "label",
    "user": "labeller_a",
    "partner": "labeller_b",
    "kind": "agreement",
    "e_candidate": "e_reason",
}


def sha256(path: Path) -> str:
    """The sha256 of a file, in hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict]:
    """The rows of a JSONL file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _commit() -> str:
    """The repository's commit, with "-dirty" when a file the export reads is changed and not committed."""
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=EXP, capture_output=True, text=True, check=True
    ).stdout.strip()
    paths = ["src/voice_leak", "configs", "specs", "assets/audio", "data/general",
             "reports/independent", str(CARD.relative_to(EXP))]  # fmt: skip
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths],
        cwd=EXP,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head + ("-dirty" if dirty else "")


def check(
    training: dict[str, list[dict]], general_check: list[dict], split: dict[str, Any]
) -> None:
    """No training row of the evaluation split, nothing but training rows, no general check row in training."""
    if len(general_check) != GENERAL_CHECK_ROWS:
        raise ValueError(f"general check: {len(general_check)} rows, expected {GENERAL_CHECK_ROWS}")
    evaluation = {s["id"] for s in split["samples"] if s["split"] != "training"}
    check_ids = {r["id"] for r in general_check}
    for name, rows in training.items():
        for row in rows:
            if row["id"] in evaluation or row.get("split", row.get("part")) != "training":
                raise ValueError(f"{name}: row {row['id']} is not a training row")
            if row["id"] in check_ids:
                raise ValueError(f"{name}: general check row {row['id']} in training")


def check_frozen(specs: list[str], frozen_text: str) -> None:
    """Every independent spec is in the frozen list with the same sha256, and every frozen spec is exported."""
    frozen = {}
    for line in frozen_text.splitlines():
        if line.strip():
            digest, path = line.split(maxsplit=1)
            frozen[path.strip()] = digest
    frozen_specs = {p for p in frozen if p.startswith("specs/") and "/independent/" in p}
    if set(specs) != frozen_specs:
        raise ValueError(
            f"independent set: {len(set(specs) ^ frozen_specs)} specs differ from the frozen list"
        )
    for p in specs:
        if sha256(EXP / p) != frozen[p]:
            raise ValueError(f"{p} changed since it was frozen")


def clips(timelines: dict[str, list[dict]], specs: list[dict]) -> set[str]:
    """Every clip named by a timeline event or a spec segment, as a repository path."""
    out = {
        e["clip"] for rows in timelines.values() for r in rows for e in r["events"] if e.get("clip")
    }
    out |= {s["file"] for spec in specs for s in spec["segments"] if s.get("file")}
    return out


def check_clips(training: set[str], evaluation: set[str], manifest: dict[str, dict]) -> None:
    """No macOS ``say`` clip anywhere, no clip shared by training and an evaluation set, every clip present."""
    say = sorted(c for c in training | evaluation if manifest.get(c, {}).get("how") == "say")
    if say:
        raise ValueError(f"{len(say)} clips made with macOS say, first: {say[0]}")
    shared = sorted(training & evaluation)
    if shared:
        raise ValueError(
            f"{len(shared)} clips in training and an evaluation set, first: {shared[0]}"
        )
    missing = sorted(c for c in training | evaluation if not (EXP / c).exists())
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips missing, first: {missing[0]}")


def anonymised_labels(path: Path) -> list[dict[str, str]]:
    """The independent set's label table with only ``LABEL_COLUMNS``, renamed (no labeller names or notes)."""
    with path.open(newline="") as f:
        return [
            {new: row.get(old, "") for old, new in LABEL_COLUMNS.items()}
            for row in csv.DictReader(f)
        ]


def export(training_name: str, out: Path = OUT, refresh: bool = True) -> dict[str, Any]:
    """Write the dataset folder for one training and return its summary (counts, size, commit)."""
    if refresh:
        from .training import export as export_training

        export_training(TRAINING_DIR)
    files = TRAININGS[training_name]
    for name, prefix in files.items():
        if not sha256(TRAINING_DIR / name).startswith(prefix):
            raise ValueError(f"{name} differs from the file {training_name.upper()} was trained on")
    training = {f"training/{n}": _rows(TRAINING_DIR / n) for n in files}
    general_check = _rows(TRAINING_DIR / "timeline_general_evaluation.jsonl")
    split = json.loads(SPLIT.read_text())
    check(training, general_check, split)

    dev = sorted(str(p.relative_to(EXP)) for p in EXP.glob("specs/*/kokoro_a*/*.json"))
    ind = sorted(str(p.relative_to(EXP)) for p in EXP.glob("specs/*/independent/*.json"))
    check_frozen(ind, "".join(f.read_text() for f in FROZEN))
    load = lambda ps: [json.loads((EXP / p).read_text()) for p in ps]  # noqa: E731
    manifest = {c["file"]: c for c in json.loads(MANIFEST.read_text())["clips"]}
    train_audio = clips(training, [])
    ind_audio = clips({}, load(ind))
    dev_audio = clips({GENERAL_CHECK: general_check}, load(dev))
    audio = train_audio | ind_audio | dev_audio
    check_clips(train_audio, ind_audio, manifest)
    check_clips(train_audio, dev_audio, manifest)

    if out.exists():
        shutil.rmtree(out)
    copies = {k: TRAINING_DIR / k.split("/", 1)[1] for k in training}
    copies[GENERAL_CHECK] = TRAINING_DIR / "timeline_general_evaluation.jsonl"
    copies |= {p: EXP / p for p in [*dev, *ind, *sorted(audio)]}
    copies |= {
        "configs/competition-split.json": SPLIT,
        "data/general/rows.jsonl": EXP / "data/general/rows.jsonl",
        "data/general/README.md": EXP / "data/general/README.md",
        "independent/tiebreak-half-2026-12-08.txt": INDEPENDENT / "tiebreak-half-2026-12-08.txt",
    }
    copies |= {f"independent/{f.name}": f for f in FROZEN}
    copies |= {f"licenses/{p.name}": p for p in sorted((EXP / "data/general/licenses").iterdir())}
    for dest, src in copies.items():
        (out / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / dest)
        if dest.endswith((".jsonl", ".json")):
            redact(out / dest)
    labels = anonymised_labels(INDEPENDENT / "label_agreement.csv")
    with (out / "independent/labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(LABEL_COLUMNS.values()))
        w.writeheader()
        w.writerows(labels)
    keep = ("file", "how", "voice", "source", "licence", "text")
    general = {
        "how": "kokoro",
        "source": "data/general/README.md (the general rows, spoken in Kokoro voices)",
    }
    unknown = sorted(c for c in audio if c not in manifest and not c.startswith("data/general/"))
    if unknown:
        raise ValueError(
            f"{len(unknown)} clips neither in the manifest nor general, first: {unknown[0]}"
        )
    sources = [
        {k: manifest[c][k] for k in keep if k in manifest[c]}
        if c in manifest
        else {"file": c, **general}
        for c in sorted(audio)
    ]
    (out / "audio_sources.json").write_text(
        json.dumps(sources, indent=1, ensure_ascii=False) + "\n"
    )

    written = sorted([*copies, "independent/labels.csv", "audio_sources.json"])
    listing: dict[str, dict[str, Any]] = {
        d: {"bytes": (out / d).stat().st_size, "sha256": sha256(out / d)} for d in written
    }
    summary: dict[str, Any] = {
        "commit": _commit(),
        "date": date.today().isoformat(),
        "training": training_name.upper().replace("T20N", "T20n"),  # the name as written everywhere
        "n_training_files": len(training),
        "n_training_rows": sum(len(r) for r in training.values()),
        "n_general_check": len(general_check),
        "n_dev_specs": len(dev),
        "n_independent_specs": len(ind),
        "n_labels": len(labels),
        "n_clips": len(audio),
        "size_mb": round(sum(v["bytes"] for v in listing.values()) / 1e6, 1),
    }
    (out / "files.json").write_text(
        json.dumps({"summary": summary, "files": listing}, indent=1) + "\n"
    )
    card = CARD.read_text()
    for key, value in summary.items():
        card = card.replace("{{" + key + "}}", str(value))
    if "{{" in card:
        raise ValueError("the card has a {{...}} value the export does not fill")
    (out / "README.md").write_text(card)
    return summary


# One general row (gen-when2call-12480, from nvidia/When2Call) quotes a string in GitHub's token format whose checksum
# is valid; the published copies carry this text in its place (the training files keep the source's text)
REDACT = (re.compile(r"ghp_[A-Za-z0-9]{36}"), "[redacted token]")


def redact(path: Path) -> None:
    """Replaces token-format strings in a published text file, in place."""
    text = path.read_text()
    new = REDACT[0].sub(REDACT[1], text)
    if new != text:
        path.write_text(new)


def main() -> None:
    """Export the dataset folder for the chosen training and print its summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--training", required=True, choices=sorted(TRAININGS))
    ap.add_argument("--no-refresh", action="store_true", help="use dist/training/ as it is")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    summary = export(args.training, args.out, refresh=not args.no_refresh)
    print(json.dumps(summary, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
