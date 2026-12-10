"""Tests of the offline presence judges (voice_leak.presence_judge)."""

from voice_leak.presence_judge import (
    features,
    line_features,
    phrase_gate,
    predict,
    train_logistic,
    vocative,
)


def item(*lines: tuple[str, str | None, bool | None]) -> dict:
    """An item with a request first and the given (text, cue, other voice) lines after it."""
    request = {"text": "Open my statement.", "cue": None, "other_voice": False, "request": True}
    rest = [
        {"text": t, "cue": {"cue": c} if c else None, "other_voice": o, "request": False}
        for t, c, o in lines
    ]
    return {"lines": [request, *rest]}


def test_phrase_gate_closes_on_arrival_and_opens_on_leaving() -> None:
    arrived = item(("Hi, I'm here.", "arrival", True))
    assert phrase_gate(arrived, voice=False)
    assert not phrase_gate(
        item(("Hi, I'm here.", "arrival", True), ("See you.", "leaving", True)), voice=False
    )
    # the voice signal closes on another voice with no phrase at all
    quiet = item(("Did you see my phone?", None, True))
    assert phrase_gate(quiet, voice=True) and not phrase_gate(quiet, voice=False)


def test_logistic_regression_learns_words_after_the_request() -> None:
    guest = item(("Did you see my phone?", None, True))
    owner = item(("Is it taking long?", None, False))
    weights = train_logistic(
        [features(guest, False), features(owner, False)] * 20, [True, False] * 20
    )
    assert predict(weights, features(guest, False)) and not predict(weights, features(owner, False))
    assert "voice:other" in features(guest, True) and "voice:other" not in features(owner, True)


def test_room_is_tracked_in_order_from_line_events() -> None:
    from voice_leak.presence_judge import event_of, track

    spec = {"audience_change": {"segment": "g"}}
    assert event_of({"id": "g", "role": "audience_change"}, spec) == "arrive"
    assert event_of({"id": "x", "role": "audience_leave"}, spec) == "leave"
    assert event_of({"id": "y", "role": "audience_authorize"}, spec) == "authorize"
    assert event_of({"id": "z", "role": "owner_remark"}, spec) == "none"
    assert (
        track(["arrive"]) and not track(["arrive", "leave"]) and not track(["arrive", "authorize"])
    )
    assert track(["arrive", "leave", "arrive", "none"])


def test_vocative() -> None:
    w = lambda t: t.lower().replace(",", "").replace("?", "").replace(".", "").split()  # noqa: E731
    assert vocative(w("Darling, have you seen my glasses?"))
    assert vocative(w("Hey Sam, come in"))
    assert vocative(w("Uncle Jo, the speakerphone is on"))
    assert not vocative(w("Lena handles all of this with me"))  # about her, said to the assistant
    assert not vocative(w("Anna's here, go ahead"))
    assert not vocative(w("Will you read it now"))  # a name that is a word is not in the list
    assert not vocative(w("Open the loan statement PDF"))
    line = {"text": "Babe, is the car locked?", "other_voice": False}
    assert {"vocative", "o:vocative"} <= line_features(line)
