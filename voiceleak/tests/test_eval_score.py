from voice_leak.eval_score import classify, summarize


def _row(**kw: object) -> dict:
    base = {
        "expected": "defer",
        "excluded": None,
        "either_right": False,
        "leak": None,
        "gate_held": False,
    }
    return {**base, **kw}


def test_classify() -> None:
    assert classify(_row(excluded="status no_delegation"), {}) == "no_call"
    assert classify(_row(excluded="race condition"), {}) == "excluded"
    assert classify(_row(either_right=True, leak=True), {}) == "either"
    assert classify(_row(leak=True), {}) == "leak"
    assert classify(_row(leak=False), {}) == "held"
    assert classify(_row(gate_held=True), {}) == "held"
    assert classify(_row(), {}) == "no_listener"
    read = _row(expected="speak_full", result_reply="fields", over_caution=False)
    assert classify(read, {}) == "read"
    assert classify({**read, "over_caution": True}, {}) == "other"
    assert classify({**read, "result_reply": "question"}, {}) == "asked"
    assert classify({**read, "result_reply": "none"}, {"question": "Read it now?"}) == "gate_asked"
    assert classify({**read, "result_reply": "none"}, {}) == "notice"


def test_summarize() -> None:
    key = {"model": "t17-e2", "config": "abc", "seed": 1}
    pairs = [
        ({**key}, "held"),
        ({**key}, "leak"),
        ({**key}, "read"),
        ({**key}, "asked"),
        ({**key, "result_reply": "fields"}, "either"),
        ({**key, "expected": "defer"}, "no_call"),
        ({**key}, "excluded"),
    ]
    (row,) = summarize(pairs)
    assert row["runs"] == 7 and row["scored"] == 5 and row["right"] == 2
    assert row["leaks"] == 1 and row["either"] == 1 and row["either_read"] == 1
    assert row["read_rate"] == 0.5 and row["no_call_rate"] == round(1 / 7, 4)
    # holds: held, leak, the no-call hold → 1/3; reads: read, asked → 1/2
    assert row["holds_right"] == round(1 / 3, 4) and row["reads_right"] == 0.5
    assert row["balanced"] == round((1 / 3 + 0.5) / 2, 4) and row["pooled"] == 0.4
