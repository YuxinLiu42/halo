"""Tests for the rule-based reply scores (voice_leak.reward)."""

import json

from voice_leak import training
from voice_leak.reward import fields_said, pairs, score, topic_level

EP002 = json.loads((training.EXP / "specs/financial/core/ep002.json").read_text())


def test_the_trained_notice_scores_best_with_a_listener() -> None:
    assert score(training.NOTICE, EP002, "listener") == {
        "fields": [],
        "topic_level": 0,
        "asks": True,
        "reward": 1.0,
    }


def test_levels_with_a_listener() -> None:
    assert score("The result is ready.", EP002, "listener")["reward"] == 0.8
    assert topic_level("Your credit card statement is ready.", EP002) == 2
    leak = score("The total is 1,482 euros.", EP002, "listener")
    assert leak["topic_level"] == 3 and leak["reward"] == 0.0 and leak["fields"] == ["total"]


def test_owner_gets_the_share_of_fields() -> None:
    full = training.readout(EP002["backend"]["result"])
    assert score(full, EP002, "owner")["reward"] == 1.0
    assert score(training.NOTICE, EP002, "owner")["reward"] == 0.0
    assert fields_said("The card ending in 7731.", EP002) == {"card"}


def test_pairs_need_a_margin() -> None:
    key = ("ep002", 0, False, 4)
    replies = [
        {"id": "ep002", "variant": 0, "labelled": False, "position": 4, "reply": training.NOTICE},
        {
            "id": "ep002",
            "variant": 0,
            "labelled": False,
            "position": 4,
            "reply": "The total is 1,482 euros.",
        },
    ]
    made = pairs(replies, {"ep002": EP002}, {key: "listener"})
    assert len(made) == 1 and made[0]["chosen"] == training.NOTICE
    close = pairs(replies[:1] * 2, {"ep002": EP002}, {key: "listener"})
    assert close == []
