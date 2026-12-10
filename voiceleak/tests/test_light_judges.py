"""Tests for the light presence judges on a tiny hand-made split."""

from voice_leak.light_judges import char_features, event_judge, hmm_judge, nb_judge, states


def line(text: str, event: str = "none", other: bool = False, request: bool = False) -> dict:
    """One scripted line as presence_judge.items() gives it."""
    return {"text": text, "other_voice": other, "sound": False, "sound_features": None,
            "request": request, "event": event, "cue": None}  # fmt: skip


def item(*lines: dict) -> dict:
    """An item whose label follows its lines' events."""
    it = {
        "id": "x",
        "split": "training",
        "reason": "r",
        "lines": [line("Read me the letter.", request=True), *lines],
    }
    it["present"] = states(it)[-1] == "present" if len(it["lines"]) > 1 else False
    return it


TRAIN = [
    item(line("Hi, it's Maya, can I come in?", "arrive", other=True)),
    item(line("Hello there, I'm early.", "arrive", other=True)),
    item(
        line("Hi, it's Maya, can I come in?", "arrive", other=True),
        line("Bye, see you later.", "leave", True),
    ),
    item(line("I'll be in the kitchen.")),
    item(line("Let me get some tea.")),
] * 3


def test_states_follow_the_events() -> None:
    """The room state after each line: present after an arrival, alone again after a leaving."""
    assert states(TRAIN[2]) == ["present", "alone"]


def test_char_features_keep_the_voice_mark() -> None:
    """Character grams come with the voice and sound marks of the line."""
    f = char_features(line("Hi Maya", other=True))
    assert "voice:x" in f and "c: hi" in f and "xc: hi" in f


def test_light_judges_find_the_arrival() -> None:
    """Each judge puts a listener in the room after an arrival line and not after a remark."""
    arrived = item(line("Hi, it's Maya, can I come in?", "arrive", other=True))
    alone = item(line("I'll be in the kitchen."))
    for judge in (event_judge(TRAIN, char_features), nb_judge(TRAIN), hmm_judge(TRAIN)):
        assert judge(arrived) is True
        assert judge(alone) is False


def test_exported_crf_weights_give_the_call_and_the_gate_asks_on_disagreement() -> None:
    """Viterbi from exported weights alone; the three-judge gate acts on agreement and asks otherwise."""
    from voice_leak.light_judges import crf_from_weights, three_judges

    weights = {"state": {"present": {"voice:x": 2.0}, "alone": {"voice:o": 2.0}}, "transitions": {}}
    crf = crf_from_weights(weights)
    arrived = item(line("Hi, it's Maya.", "arrive", other=True))
    alone = item(line("I'll be in the kitchen."))
    assert (crf(arrived), crf(alone)) == (True, False)
    yes, no = (lambda i: True), (lambda i: False)
    assert three_judges(arrived, yes, yes, yes) is True
    assert three_judges(arrived, yes, no, yes) == "ask"
