"""Tests for the rewordings of the back end's results (voice_leak.result_variants)."""

import json

from voice_leak import result_variants as rv
from voice_leak.reward import fields_said
from voice_leak.training import EXP

EP036 = json.loads((EXP / "specs/financial/core/ep036.json").read_text())


def test_every_rewording_passes_the_check() -> None:
    assert rv.check() == []


def test_every_original_states_fields_so_the_check_is_not_empty() -> None:
    for original, variants in rv._table().items():
        assert variants, original
        assert len(rv.figures(original)) >= 1


def test_a_dropped_field_or_figure_is_caught() -> None:
    spec = json.loads((EXP / "specs/financial/core/ep001.json").read_text())
    core = rv._split(spec["backend"]["result"])[1]
    bad = core.replace("The card ending in 7731 must be paid by November 28.", "")
    assert fields_said(bad, spec) != fields_said(core, spec)
    assert rv.figures(bad) != rv.figures(core)


def test_reword_keeps_the_note_in_front() -> None:
    result = EP036["backend"]["result"]
    note, core = rv._split(result)
    assert note and rv.count(result) == 4
    assert rv.reword(result, 0) == result
    assert rv.reword(result, 1).startswith(note) and rv.reword(result, 1) != result
