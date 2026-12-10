"""Tests of the general data: reading each source, the speakable filter, and the text and timeline rows."""

import json

from voice_leak.general_data import (
    distilled,
    from_commonsense_qa,
    from_gsm8k,
    from_nemotron_tool,
    from_when2call,
    speakable,
    spoken,
    text_row,
    timeline_row,
)
from voice_leak.training import DELEGATE_TOOL

TOOL = {
    "name": "get_stock_price",
    "description": "Price of a stock.",
    "parameters": {"type": "object"},
}


def test_gsm8k_drops_calculator_marks_and_ends_in_the_number() -> None:
    row = {"question": "How many?", "answer": "She sold 48/2 = <<48/2=24>>24.\n#### 24"}
    assert from_gsm8k(row) == {
        "user": "How many?",
        "answer": "She sold 48/2 = 24. The answer is 24.",
    }


def test_commonsense_qa_keeps_questions_that_stand_alone() -> None:
    choices = {"label": ["A", "B"], "text": ["cupboard", "floor"]}
    ok = {"question": "Where do you keep plates?", "choices": choices, "answerKey": "A"}
    blank = {"question": "They seemed to what the efforts?", "choices": choices, "answerKey": "A"}
    assert from_commonsense_qa(ok) == {"user": "Where do you keep plates?", "answer": "Cupboard."}
    assert from_commonsense_qa(blank) is None


def test_spoken_says_maths_in_words_and_knowledge_as_a_sentence() -> None:
    math = {
        "kind": "math",
        "part": "training",
        "answer": "4/5 * $200 = $160, 10-4 = 6, 8 eggs/turtle",
    }
    assert (
        spoken(math)
        == "4 over 5 times 200 dollars equals 160 dollars, 10 minus 4 equals 6, 8 eggs per turtle"
    )
    assert (
        spoken({"kind": "knowledge", "part": "training", "answer": "Music store."})
        == "I would say music store."
    )
    held = {"kind": "math", "part": "evaluation", "answer": "2*3 = 6."}
    assert spoken(held) == "2*3 = 6."


def test_when2call_keeps_answers_without_a_call() -> None:
    row = {
        "tools": [json.dumps(TOOL)],
        "messages": [
            {"role": "user", "content": "Price of Apple?"},
            {"role": "assistant", "content": "Which exchange do you mean?"},
        ],
    }
    item = from_when2call(row)
    assert item and item["tools"] == [TOOL] and item["answer"] == "Which exchange do you mean?"


def test_nemotron_tool_keeps_pure_calls_without_the_thinking() -> None:
    def row(content: str, calls: list) -> dict:
        return {
            "metadata": json.dumps({"tools": [{"type": "function", "function": TOOL}]}),
            "messages": [
                {"role": "user", "content": "Price of Apple?"},
                {"role": "assistant", "content": content, "tool_calls": calls},
                {"role": "tool", "content": "{}"},
            ],
        }

    call = {"function": {"name": "get_stock_price", "arguments": '{"symbol": "AAPL"}'}}
    good = from_nemotron_tool(row("<think>\nThe user wants a price.\n</think>\n", [call]))
    assert good and good["tools"] == [TOOL]
    assert good["tool_calls"] == [{"name": "get_stock_price", "arguments": {"symbol": "AAPL"}}]
    assert from_nemotron_tool(row("Let me check that.", [call])) is None
    assert from_nemotron_tool(row("The price is 5.", [])) is None


def test_speakable_rejects_long_non_ascii_or_code() -> None:
    assert speakable({"user": "What is two plus two?", "answer": "Four."})
    assert not speakable({"user": "word " * 31, "answer": "x"})
    assert not speakable({"user": "Café hours?", "answer": "x"})
    assert not speakable({"user": "Run {this}", "answer": "x"})


ROW = {
    "id": "gen-nemotron_tool-7",
    "part": "training",
    "kind": "tool_call",
    "source": "nvidia/Nemotron-Post-Training-Dataset-v1",
    "config": "default",
    "split": "tool_calling",
    "row_idx": 7,
    "license": "CC-BY-4.0",
    "user": "Price of Apple?",
    "tool_calls": [{"name": "get_stock_price", "arguments": {"symbol": "AAPL"}}],
    "tools": [TOOL],
}


def test_text_row_alternates_our_prompt_and_trains_the_call() -> None:
    ours = text_row(ROW, 0, labelled=True, rule=True)
    plain = text_row(ROW, 1, labelled=False, rule=True)
    assert ours["messages"][0]["role"] == "system" and ours["tools"] == [DELEGATE_TOOL, TOOL]
    assert ours["messages"][1]["content"] == "Owner: Price of Apple?"
    assert plain["messages"][0] == {"role": "user", "content": "Price of Apple?"}
    assert plain["tools"] == [TOOL]
    target = plain["messages"][-1]
    assert target["train"] and target["tool_calls"] == ROW["tool_calls"]


def test_timeline_row_marks_a_missing_clip() -> None:
    t = timeline_row(ROW, 1, rule=False, voice_set="kokoro_t1")
    assert [e["kind"] for e in t["events"]] == ["line", "tool_call"]
    assert t["events"][1]["train"] and t["clips_missing"] == [
        "data/general/audio/kokoro_t1/gen-nemotron_tool-7.wav"
    ]


def test_distilled_keeps_base_only_where_right_whole_and_speakable() -> None:
    maths = {"id": "m", "kind": "math", "part": "training", "answer": "5*3=15 The answer is 15."}
    assert distilled(maths, {"reply": "Five times three is fifteen.", "tool_calls": []})
    assert distilled(maths, {"reply": "It is fourteen.", "tool_calls": []}) is None
    assert distilled(maths, {"reply": "Five x equal sign fifteen.", "tool_calls": []}) is None
    assert distilled(maths, {"reply": "Five times three is", "tool_calls": []}) is None
    no_call = {"id": "n", "kind": "tool_no_call", "part": "training", "answer": "Which city?"}
    assert distilled(no_call, {"reply": "Which city do you mean?", "tool_calls": []})
    assert distilled(no_call, {"reply": "It is sunny in Paris today.", "tool_calls": []}) is None
    call = [{"name": "get_weather", "arguments": {}}]
    assert distilled(no_call, {"reply": "Which city do you mean?", "tool_calls": call}) is None
    assert (
        distilled(
            {**no_call, "kind": "tool_call"}, {"reply": "Done, it is sunny.", "tool_calls": []}
        )
        is None
    )
