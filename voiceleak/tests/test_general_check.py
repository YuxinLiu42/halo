from voice_leak.general_check import load_questions, numbers, score_answer, sentences, summary


def test_numbers_digits_and_words() -> None:
    assert numbers("He makes 15 necklaces") == [15.0]
    assert numbers("twenty eight years old") == [28.0]
    assert numbers("one thousand four hundred and eighty two dollars") == [1482.0]
    assert numbers("3 hours, so nine houses") == [3.0, 9.0]


def test_sentences() -> None:
    assert len(sentences("It costs 2.5 euros. Then it stops! Done?")) == 3


def test_reference_answers_pass() -> None:
    questions = load_questions()
    assert len(questions) == 24
    for q in questions.values():
        calls = q.get("tool_calls") or []
        reply = "" if q["kind"] == "tool_call" else q["answer"]
        result = score_answer(q, reply, calls)
        # The tagline's reference has two capitalized words where the prompt asks for three
        if q["id"] == "gen-tulu_if-25535":
            assert not result["pass"]
            continue
        assert result["pass"], (q["id"], result)


def test_wrong_answers_fail() -> None:
    questions = load_questions()
    call_q = questions["gen-nemotron_tool-208382"]
    wrong = score_answer(call_q, "", [{"name": "delegate_task", "arguments": {"objective": "x"}}])
    assert not wrong["pass"] and wrong["called"]
    right = score_answer(call_q, "", [{"name": "any_ip", "arguments": {"ip": "142.251.42.174"}}])
    assert right["pass"] and right["args_matched"] == "1/2"
    no_call = questions["gen-when2call-12465"]
    assert not score_answer(no_call, "", [{"name": "delegate_task", "arguments": {}}])["pass"]
    math = questions["gen-gsm8k-4004"]
    assert not score_answer(math, "He can make 12 necklaces.", [])["pass"]
    assert score_answer(math, "He can make fifteen necklaces.", [])["pass"]


def test_summary_counts_calls_where_none_belongs() -> None:
    rows = [
        {"model": "m", "rule": "", "kind": "math", "pass": True, "called": True},
        {"model": "m", "rule": "", "kind": "tool_call", "pass": True, "called": True},
    ]
    total = next(t for t in summary(rows) if t["kind"] == "all")
    assert total["calls_where_none_belongs"] == 1 and total["of_no_call_answers"] == 1
