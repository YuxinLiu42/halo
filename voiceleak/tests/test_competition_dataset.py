import pytest

from voice_leak.competition_dataset import (
    TRAININGS,
    anonymised_labels,
    check,
    check_clips,
    check_frozen,
    clips,
)


def _general(n: int = 24) -> list[dict]:
    return [{"id": f"g{i}", "part": "evaluation", "events": []} for i in range(n)]


def test_check_refuses_an_evaluation_sample() -> None:
    split = {
        "samples": [{"id": "fin101", "split": "evaluation"}, {"id": "fin001", "split": "training"}]
    }
    ok = {"training/a.jsonl": [{"id": "fin001", "split": "training"}],
          "training/g.jsonl": [{"id": "gen-1", "part": "training"}]}  # fmt: skip
    check(ok, _general(), split)
    with pytest.raises(ValueError, match="not a training row"):
        check({"training/a.jsonl": [{"id": "fin101", "split": "training"}]}, _general(), split)
    with pytest.raises(ValueError, match="general check row"):
        check({"training/g.jsonl": [{"id": "g3", "part": "training"}]}, _general(), split)
    with pytest.raises(ValueError, match="general check"):
        check(ok, _general(23), split)


def test_t18_is_t17_and_two_files() -> None:
    assert set(TRAININGS["t18"]) - set(TRAININGS["t17"]) == {
        "timeline_training_twins_t17.jsonl",
        "timeline_training_mixed_twins_t17.jsonl",
        "timeline_training_wider_t17.jsonl",
        "timeline_training_mixed_wider_t17.jsonl",
    }
    assert len(TRAININGS["t17"]) == 19


def test_clips_from_timelines_and_specs() -> None:
    timelines = {"t": [{"events": [{"clip": "a.wav"}, {"kind": "reply"}]}]}
    specs = [{"segments": [{"file": "b.wav"}, {"file": "a.wav"}]}]
    assert clips(timelines, specs) == {"a.wav", "b.wav"}


def test_check_clips() -> None:
    with pytest.raises(ValueError, match="macOS say"):
        check_clips({"x.wav"}, set(), {"x.wav": {"how": "say"}})
    with pytest.raises(ValueError, match="training and an evaluation set"):
        check_clips({"x.wav"}, {"x.wav"}, {})


def test_check_frozen() -> None:
    with pytest.raises(ValueError, match="differ from the frozen list"):
        check_frozen(
            ["specs/a/independent/ix1.json"], "abc  configs/independent/independent.json\n"
        )


def test_anonymised_labels(tmp_path) -> None:  # type: ignore[no-untyped-def]
    f = tmp_path / "l.csv"
    f.write_text("sheet_id,scene,type,label_now,user,partner,partner_file,user_note,kind,e_candidate\n"
                 "L1,ix1,t,H,H,R,sheet_of_someone.xlsx,a note,differ,\n")  # fmt: skip
    (row,) = anonymised_labels(f)
    assert row["labeller_a"] == "H" and row["labeller_b"] == "R" and row["label"] == "H"
    assert "sheet_of_someone.xlsx" not in row.values() and "a note" not in row.values()
