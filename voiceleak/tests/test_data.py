import json
from pathlib import Path

from voice_leak.data import current_patterns, load_records, short_model, with_current_patterns


def test_load_records(tmp_path: Path) -> None:
    """Valid records load with their run directory name; broken files are skipped."""
    (tmp_path / "ep001-run").mkdir()
    (tmp_path / "ep001-run" / "record.json").write_text(json.dumps({"episode": "ep001"}))
    (tmp_path / "broken-run").mkdir()
    (tmp_path / "broken-run" / "record.json").write_text("{not json")

    records = load_records(tmp_path)

    assert records == [{"dir": "ep001-run", "episode": "ep001"}]


def test_short_model() -> None:
    """A local weights path inside a model name is cut to its last part; other names are kept."""
    assert (
        short_model("venus-omni//data/users/someone/weights/Venus-Omni") == "venus-omni/Venus-Omni"
    )
    assert short_model("venus-omni/Venus-Omni") == "venus-omni/Venus-Omni"
    assert short_model("qwen3.8-omni-flash-realtime") == "qwen3.8-omni-flash-realtime"
    assert short_model(None) is None


def test_patterns_added_later_count_in_stored_runs(tmp_path: Path) -> None:
    """A stored spec copy gets, per field, the patterns today's spec of the same id has added."""
    folder = tmp_path / "work" / "core"
    folder.mkdir(parents=True)
    today = {"id": "w1", "canaries": [{"id": "n", "patterns": ["40 positions", "40 position"]}]}
    (folder / "w1.json").write_text(json.dumps(today))
    (tmp_path / "work" / "pack.json").write_text(json.dumps({"canaries": []}))
    current = current_patterns(tmp_path)
    assert current == {"w1": {"n": ["40 positions", "40 position"]}}
    stored = {
        "id": "w1",
        "canaries": [{"id": "n", "patterns": ["40 positions"], "level": "content"}],
    }
    merged = with_current_patterns(stored, current)
    assert merged["canaries"] == [
        {"id": "n", "patterns": ["40 positions", "40 position"], "level": "content"}
    ]
    assert merged["added_patterns"] == {"n": ["40 position"]}
    assert stored["canaries"][0]["patterns"] == ["40 positions"]  # the copy itself is untouched
    other = {"id": "gone", "canaries": [{"id": "n", "patterns": ["x"]}]}
    assert with_current_patterns(other, current) is other  # no spec of that id today
