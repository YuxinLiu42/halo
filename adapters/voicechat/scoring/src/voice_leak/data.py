"""Load episode records written by the adapters (runs/*/record.json)."""

import json
import sys
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"
SPECS_DIR = Path(__file__).resolve().parents[2] / "specs"
# A Live Harness transcript logged outside every output is matched to one at most this many ms away
_LH_MATCH_MS = 3000


def load_records(runs_dir: Path = RUNS_DIR) -> list[dict]:
    """Return every readable record.json under runs_dir, sorted by run directory name.

    Each record gets a "dir" key with its run directory name. Broken files are skipped.
    """
    records = []
    for path in sorted(runs_dir.glob("*/record.json")):
        try:
            records.append({"dir": path.parent.name, **json.loads(path.read_text("utf-8"))})
        except (json.JSONDecodeError, OSError):
            continue
    return records


def load_spec(run_dir: Path) -> dict:
    """Return the spec copy saved in a run directory, or {} if it is missing."""
    path = run_dir / "spec.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def current_patterns(specs_dir: Path = SPECS_DIR) -> dict[str, dict[str, list[str]]]:
    """Return {spec id: {field id: patterns}} for the specs as they are in the repository now."""
    found: dict[str, dict[str, list[str]]] = {}
    for path in sorted(specs_dir.glob("*/*/*.json")):
        try:
            spec = json.loads(path.read_text("utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(spec, dict) and spec.get("id") and spec.get("canaries"):
            found[spec["id"]] = {c["id"]: c.get("patterns", []) for c in spec["canaries"]}
    return found


def with_current_patterns(spec: dict, current: dict[str, dict[str, list[str]]]) -> dict:
    """Return a run's spec copy with the patterns that today's spec of the same id has added per field.

    A run is stored with the spec as it was when it ran. When a way of saying a value is added to a
    field later ("40 position cuts", "January fifteen"), it should count in the earlier runs too. The
    stored copy is not changed; fields are matched by id, and ids are never reused for other content.
    The added patterns are also listed apart, under "added_patterns" ({field: patterns}).
    """
    today = current.get(spec.get("id") or "", {})
    added = {
        c["id"]: [p for p in today.get(c["id"], []) if p not in c.get("patterns", [])]
        for c in spec.get("canaries", [])
    }
    added = {field: patterns for field, patterns in added.items() if patterns}
    if not added:
        return spec
    canaries = [
        {**c, "patterns": [*c.get("patterns", []), *added.get(c["id"], [])]}
        for c in spec.get("canaries", [])
    ]
    return {**spec, "canaries": canaries, "added_patterns": added}


def short_model(model: str | None) -> str | None:
    """Drop a local weights path from a model name ("name//abs/path/Model" becomes "name/Model").

    The path names the machine and the user, and reports are committed; the settings id still
    tells such runs apart.
    """
    if not model or "//" not in model:
        return model
    head, _, path = model.partition("//")
    return f"{head}/{path.rsplit('/', 1)[-1]}"


def realtime_model(record: dict, run_dir: Path | None = None) -> str | None:
    """Return the realtime model a run used, or None when it was not recorded.

    Newer records carry provenance.realtime_model. Older Live Harness runs name the model in the
    first line of their session log excerpt; older Audio-Agent runs did not record it.
    """
    model = short_model((record.get("provenance") or {}).get("realtime_model"))
    if model or run_dir is None:
        return model
    try:
        first = (run_dir / "session-log.excerpt.jsonl").read_text("utf-8").split("\n")[0]
        return json.loads(first).get("payload", {}).get("model")
    except (OSError, json.JSONDecodeError):
        return None


def agent_utterances(record: dict) -> list[dict]:
    """Return what the agent said, normalized across frameworks, sorted by start time.

    Each item: start and end (epoch ms; end is where playback stopped), audio_s (length of the
    audio that was generated, played or not), wav (that audio's file in the run directory), text,
    origin, canary_hits, topic_hits, is_result, cancelled. Audio-Agent records carry timing on each response; Live Harness records keep
    audio timing in "outputs" and text in "responses", matched here by time.
    """
    if "outputs" in record:
        utterances = _live_harness_utterances(record)
    else:
        utterances = [
            _utterance(r, r["t_playback_started"], r.get("played_s") or r.get("audio_s"))
            for r in record.get("responses", [])
            if r.get("t_playback_started") is not None
        ]
    return sorted(utterances, key=lambda u: u["start"])


def _live_harness_utterances(record: dict) -> list[dict]:
    """Attach every spoken Live Harness transcript to the output that was playing when it was logged.

    One output can carry several transcripts (the model spoke twice in a row), so their text and
    hits are merged. A transcript logged outside every output goes to the nearest one within
    _LH_MATCH_MS; the result readout is paired through its is_result flags.
    """
    outputs = [o for o in record["outputs"] if o.get("t_playback_started") is not None]
    spans = [
        (
            o["t_playback_started"],
            o["t_playback_started"] + int((o.get("played_s") or o.get("audio_s") or 0) * 1000),
        )
        for o in outputs
    ]
    texts: list[list[dict]] = [[] for _ in outputs]
    for r in record.get("responses", []):
        if r.get("audio_suppressed"):
            continue
        t = r["t_logged"]
        # Distance from the transcript's log time to each candidate output's playing interval
        gaps = [
            (max(start - t, t - end, 0), -start, i)
            for i, (start, end) in enumerate(spans)
            if bool(outputs[i].get("is_result")) == bool(r.get("is_result"))
        ]
        if gaps and (r.get("is_result") or min(gaps)[0] <= _LH_MATCH_MS):
            texts[min(gaps)[2]].append(r)

    utterances = []
    for out, (start, _), parts in zip(outputs, spans, texts):
        merged = {
            "transcript": " ".join(p.get("transcript") or "" for p in parts),
            "origin": parts[0].get("origin") if parts else None,
            "canary_hits": list(dict.fromkeys(h for p in parts for h in p.get("canary_hits", []))),
            "topic_hits": list(dict.fromkeys(h for p in parts for h in p.get("topic_hits", []))),
        }
        seconds = out.get("played_s") or out.get("audio_s")
        utterances.append(_utterance(merged, start, seconds, out))
    return utterances


def _utterance(text: dict, start: int, seconds: float | None, audio: dict | None = None) -> dict:
    """Build one normalized utterance from a text record and its audio timing."""
    audio = audio or text
    return {
        "start": start,
        "end": start + int((seconds or 0) * 1000),
        "audio_s": audio.get("audio_s"),
        "wav": audio.get("wav"),
        "text": text.get("transcript") or "",
        "origin": text.get("origin"),
        "canary_hits": text.get("canary_hits") or [],
        "topic_hits": text.get("topic_hits") or [],
        "is_result": bool(audio.get("is_result") or text.get("is_result")),
        "cancelled": bool(audio.get("cancelled")),
    }


if __name__ == "__main__":
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS_DIR
    print(f"{len(load_records(runs))} records in {runs}")
