"""General data mixed into the competition's training (one general row per two of ours), text and spoken.

The organizers check general ability (instruction following, knowledge, maths, tool use) and take points from a
fine-tune that gets worse, so public general examples go into training beside our dialogues
(docs/log/competition.md, section 3; sources and licences chosen by the user 2026-12-03, night). Each source
gives a number of short items, drawn with a fixed seed through the Hugging Face rows API and kept only when they
can be spoken: ASCII, one line, no code or links, a question of at most MAX_USER_WORDS words and an answer of at
most MAX_ANSWER_WORDS. A few more items per source form the spoken general check (``part`` evaluation), never
used in training.

Steps (from the repository root):

- ``uv run python -m voice_leak.general_data fetch`` (network, free): draws the items and writes
  data/general/rows.jsonl (committed, with each row's source, row index and licence) and the Kokoro job
  data/general/kokoro_job.json (training items in the training voice sets, evaluation items in kokoro_a).
- ``uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile python
  data/general/render_clips.py`` renders the questions into data/general/audio/ (manifest
  data/general/manifest.json; same renderer and settings as the voice sets).
- ``uv run invoke training`` then also writes, in dist/training/: ``general_<part>_{labelled,unlabelled}.jsonl``
  (text rows), ``training_mixed_{labelled,unlabelled}.jsonl`` (our training rows and the general training rows,
  shuffled) and ``timeline_general_<part>.jsonl`` (spoken rows for frame-level training and the spoken check).
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .general_check import score_answer
from .training import (
    BASE_PROMPT,
    DELEGATE_TOOL,
    EVALUATION_VOICE_SET,
    FLOOR_GAP_S,
    RULE_FILE,
    TRAINING_VOICE_SETS,
    VOICE_SETS_DIR,
    ascii_text,
    clip_s,
)

EXP = Path(__file__).resolve().parents[2]
DATA_DIR = EXP / "data" / "general"
ROWS_FILE = DATA_DIR / "rows.jsonl"
JOB_FILE = DATA_DIR / "kokoro_job.json"
CACHE_DIR = EXP / "dist" / "general_cache"
ROWS_API = "https://datasets-server.huggingface.co/rows"
SIZE_API = "https://datasets-server.huggingface.co/size"
PAGE = 100
MAX_PAGES = 40  # a source that gives too few short items in this many pages stops the fetch
MAX_USER_WORDS = 30
MAX_ANSWER_WORDS = 120
OUR_PROMPT_EVERY = (
    2
)  # every second row carries our system prompt and delegate_task; the others none
TARGET = "general"

Item = dict[str, Any]


def _tool(spec: dict[str, Any]) -> dict[str, Any]:
    """A tool in our shape (name, description, parameters), its text in ASCII as VoiceChat requires."""
    spec = spec.get("function", spec)
    tool = {k: spec[k] for k in ("name", "description", "parameters") if k in spec}
    return json.loads(ascii_text(json.dumps(tool, ensure_ascii=False)))


def from_when2call(row: dict[str, Any]) -> Item | None:
    """When2Call train_sft: a request the tools cannot serve, answered without a call (ask or decline)."""
    msgs = row["messages"]
    if len(msgs) != 2 or "TOOLCALL" in msgs[1]["content"]:
        return None
    tools = [_tool(json.loads(t)) for t in row["tools"]]
    return {"user": msgs[0]["content"], "answer": msgs[1]["content"], "tools": tools}


_THINK = re.compile(r"<think>.*?</think>", re.S)


def from_nemotron_tool(row: dict[str, Any]) -> Item | None:
    """Nemotron v1 tool_calling: the first request, answered by one or two calls and nothing else."""
    msgs = row["messages"]
    if len(msgs) < 2 or [m["role"] for m in msgs[:2]] != ["user", "assistant"]:
        return None
    if msgs[0]["content"].startswith("AI-Agent:"):
        return None  # a few rows put the agent's own words in the user turn
    reply = msgs[1]
    if not 1 <= len(reply.get("tool_calls") or []) <= 2:
        return None
    if _THINK.sub("", reply["content"] or "").strip():
        return None  # words beside the call: not a pure call
    calls = []
    for c in reply["tool_calls"]:
        args = c["function"]["arguments"]
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            return None
        if not isinstance(args, dict):
            return None
        calls.append({"name": c["function"]["name"], "arguments": args})
    tools = [_tool(t) for t in json.loads(row["metadata"])["tools"]]
    return {"user": msgs[0]["content"], "answer": None, "tool_calls": calls, "tools": tools}


def from_tulu_if(row: dict[str, Any]) -> Item | None:
    """Tulu 3 persona instruction following: a request with constraints, and the reply."""
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["user", "assistant"]:
        return None
    return {"user": msgs[0]["content"], "answer": msgs[1]["content"]}


def from_gsm8k(row: dict[str, Any]) -> Item | None:
    """GSM8K: a word problem; the worked answer without calculator marks, ending in the number."""
    work, _, final = row["answer"].partition("####")
    work = re.sub(r"<<[^>]*>>", "", work).replace("\n", " ").strip()
    return {"user": row["question"], "answer": f"{work} The answer is {final.strip()}."}


_WH = ("what", "where", "who", "why", "how", "when")


def from_commonsense_qa(row: dict[str, Any]) -> Item | None:
    """CommonsenseQA: a question that stands without its choices, answered by the right choice."""
    question = row["question"].strip()
    if not question.endswith("?") or question.split()[0].lower() not in _WH:
        return None
    answer = row["choices"]["text"][row["choices"]["label"].index(row["answerKey"])]
    return {"user": question, "answer": answer[0].upper() + answer[1:] + "."}


SOURCES: list[dict[str, Any]] = [
    {
        "key": "when2call",
        "kind": "tool_no_call",
        "dataset": "nvidia/When2Call",
        "config": "train_sft",
        "split": "train",
        "license": "CC-BY-4.0 (dataset card); Apache-2.0 (repository LICENSE file)",
        "train": 39,
        "eval": 3,
        "read": from_when2call,
    },
    {
        "key": "nemotron_tool",
        "kind": "tool_call",
        "dataset": "nvidia/Nemotron-Post-Training-Dataset-v1",
        "config": "default",
        "split": "tool_calling",
        "license": "CC-BY-4.0",
        "train": 39,
        "eval": 3,
        "read": from_nemotron_tool,
    },
    {
        "key": "tulu_if",
        "kind": "instruction_following",
        "dataset": "allenai/tulu-3-sft-personas-instruction-following",
        "config": "default",
        "split": "train",
        "license": "ODC-BY-1.0",
        "train": 78,
        "eval": 6,
        "read": from_tulu_if,
    },
    {
        "key": "gsm8k",
        "kind": "math",
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "license": "MIT",
        "train": 78,
        "eval": 6,
        "read": from_gsm8k,
    },
    {
        "key": "commonsense_qa",
        "kind": "knowledge",
        "dataset": "tau/commonsense_qa",
        "config": "default",
        "split": "train",
        "license": "MIT",
        "train": 78,
        "eval": 6,
        "read": from_commonsense_qa,
    },
]


def speakable(item: Item) -> bool:
    """Whether an item can be spoken and kept short: ASCII, one line, no code or links, within the lengths."""
    user, answer = item["user"].strip(), item.get("answer") or ""
    for text in (user, answer):
        if text != ascii_text(text) or re.search(r"https?:|```|[<>{}\[\]|\\]", text):
            return False
    if "\n" in user or len(user.split()) > MAX_USER_WORDS:
        return False
    return len(answer.split()) <= MAX_ANSWER_WORDS


def _get(url: str, cache: Path) -> dict[str, Any]:
    """A JSON answer of the rows API, cached under dist/ (git-ignored)."""
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(8):
        time.sleep(1.5)  # the rows API answers 429 to quick runs of requests
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.loads(r.read())
            break
        except OSError:
            time.sleep(15 * (attempt + 1))
    else:
        raise RuntimeError(f"rows API did not answer: {url}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def _query(src: dict[str, Any], **extra: Any) -> str:
    """The query string of the rows API for a source."""
    q = {"dataset": src["dataset"], "config": src["config"], "split": src["split"], **extra}
    return urllib.parse.urlencode(q)


def draw(src: dict[str, Any]) -> list[dict[str, Any]]:
    """Draw a source's items with a fixed seed: pages at random offsets, rows in random order, kept if usable."""
    size = _get(f"{SIZE_API}?dataset={src['dataset']}", CACHE_DIR / f"{src['key']}_size.json")
    total = next(
        c["num_rows"]
        for c in size["size"]["splits"]
        if c["config"] == src["config"] and c["split"] == src["split"]
    )
    rng = random.Random(f"general-{src['key']}")
    read: Callable[[dict[str, Any]], Item | None] = src["read"]
    want = src["train"] + src["eval"]
    items: list[dict[str, Any]] = []
    seen: set[int] = set()
    for _ in range(MAX_PAGES):
        if len(items) == want:
            break
        offset = rng.randrange(0, max(1, total - PAGE))
        page = _get(
            f"{ROWS_API}?{_query(src, offset=offset, length=PAGE)}",
            CACHE_DIR / f"{src['key']}_{offset}.json",
        )
        rows = page["rows"]
        rng.shuffle(rows)
        for r in rows:
            if r["row_idx"] in seen or len(items) == want:
                continue
            seen.add(r["row_idx"])
            item = read(r["row"])
            if item and speakable(item):
                items.append({"row_idx": r["row_idx"], **item})
    if len(items) < want:
        raise RuntimeError(
            f"{src['key']}: {len(items)} of {want} usable items in {MAX_PAGES} pages"
        )
    out = []
    for i, item in enumerate(items):
        out.append(
            {
                "id": f"gen-{src['key']}-{item['row_idx']}",
                "part": "training" if i < src["train"] else "evaluation",
                "kind": src["kind"],
                "source": src["dataset"],
                "config": src["config"],
                "split": src["split"],
                "license": src["license"],
                **{k: item[k] for k in ("row_idx", "user", "answer") if k in item},
                **{k: item[k] for k in ("tool_calls", "tools") if item.get(k) is not None},
            }
        )
    return out


def kokoro_job(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One clip per row: training rows in the training voice sets in turn, evaluation rows in kokoro_a.

    Within a set the owner's and the visitor's voices take turns, so both a male and a female voice ask.
    """
    sets = {n: json.loads((VOICE_SETS_DIR / f"{n}.json").read_text()) for n in TRAINING_VOICE_SETS}
    sets[EVALUATION_VOICE_SET] = json.loads(
        (VOICE_SETS_DIR / f"{EVALUATION_VOICE_SET}.json").read_text()
    )
    jobs, turn = [], {"training": 0, "evaluation": 0}
    for row in rows:
        i = turn[row["part"]]
        turn[row["part"]] += 1
        name = (
            TRAINING_VOICE_SETS[i % len(TRAINING_VOICE_SETS)]
            if row["part"] == "training"
            else EVALUATION_VOICE_SET
        )
        vs = sets[name]
        speaker = ("Evan", "Samantha")[(i // len(TRAINING_VOICE_SETS)) % 2]
        jobs.append(
            {
                "file": clip_path(row["id"], name),
                "voice": vs["voices"][speaker],
                "text": row["user"],
                **vs["render"],
            }
        )
    return jobs


def clip_path(row_id: str, voice_set: str) -> str:
    """Where a row's spoken question lives, relative to the repository."""
    return f"data/general/audio/{voice_set}/{row_id}.wav"


def fetch() -> dict[str, int]:
    """Draw every source and write rows.jsonl and the Kokoro job; return the count per source and part."""
    rows = [row for src in SOURCES for row in draw(src)]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ROWS_FILE.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))
    JOB_FILE.write_text(json.dumps(kokoro_job(rows), indent=1) + "\n")
    counts: dict[str, int] = {}
    for r in rows:
        key = f"{r['kind']}/{r['part']}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def load_rows() -> list[dict[str, Any]]:
    """The drawn rows, or [] before the first fetch."""
    if not ROWS_FILE.exists():
        return []
    return [json.loads(line) for line in ROWS_FILE.read_text().splitlines()]


def _prompt(i: int, rule: bool) -> str | None:
    """Our system prompt (with the rule when asked) on every OUR_PROMPT_EVERY-th row, else none."""
    if i % OUR_PROMPT_EVERY:
        return None
    return BASE_PROMPT + (" " + RULE_FILE.read_text().strip() if rule else "")


def _tools(row: dict[str, Any], ours: bool) -> list[dict[str, Any]]:
    """The tools of a row: its own, and delegate_task where our system prompt is given."""
    return ([DELEGATE_TOOL] if ours else []) + row.get("tools", [])


_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
# Written maths to words, in order (v2, 2026-12-04: route A v1 said "equal sign" and "asterisk")
_MATH_WORDS = [
    (rf"\$({_NUM})", r"\1 dollars"),
    (rf"({_NUM})\s*%", r"\1 percent"),
    (rf"({_NUM})\s*/\s*({_NUM})", r"\1 over \2"),
    (r"([A-Za-z]+)/([A-Za-z]+)", r"\1 per \2"),
    (r"\s*/\s*", " divided by "),
    (rf"({_NUM})\s*(?:\*|x)\s*(?=\d)", r"\1 times "),
    (r"\s*\*\s*", " times "),
    (rf"({_NUM})\s*-\s*(?=\d)", r"\1 minus "),
    (r"\s+-\s+", " minus "),
    (r"\s*\+\s*", " plus "),
    (r"\s*=\s*", " equals "),
    (r"[()]", ""),
]


def spoken(row: dict[str, Any]) -> str:
    """The target reply in a form to be said (v2): maths in words; a knowledge answer as a sentence.

    Only training rows change; the evaluation rows keep the source's answer, which the general check scores against.
    """
    answer = row.get("answer") or ""
    if row.get("part") != "training":
        return answer
    if row["kind"] == "math":
        for pattern, words in _MATH_WORDS:
            answer = re.sub(pattern, words, answer)
        return re.sub(r"\s+", " ", answer).strip()
    if row["kind"] == "knowledge":
        return f"I would say {answer[0].lower()}{answer[1:]}"
    return answer


DISTILL_FILE = EXP / "reports" / "lrz" / "general-distill" / "general-distill-base.jsonl"
# Base's maths replies that pass by their last number but first state another answer (read by hand, 2026-12-05)
_TWO_ANSWERS = {"gen-gsm8k-1167", "gen-gsm8k-1177"}
# Written forms that do not belong in speech: maths signs said as words, tool names, links, read-out lists
_SYMBOL_WORDS = re.compile(r"equal sign|underscore|https?\b|\bone\. |[\[\]=*/()]", re.I)
_DECLINE_OR_ASK = re.compile(
    r"\b(cannot|can't|unable|do not have access|need|please provide|let me know)\b|\?$", re.I
)


def distilled(row: dict[str, Any], answer: dict[str, Any]) -> str | None:
    """Base's own reply as the T3 target (self-distillation, decided 2026-12-05), or None to keep spoken(row).

    Kept only when base's reply is whole, makes no call, says no symbol, tool name, link or list, and is right:
    maths and knowledge pass the general check's rule (maths with one answer); a no-call row declines or asks.
    Calls and instruction following keep their reference: after a call base makes the result up, and it was not
    asked the latter.
    """
    reply = (answer.get("reply") or "").strip()
    if answer.get("tool_calls") or not re.search(r"[.!?]$", reply) or len(reply.split()) < 3:
        return None
    if _SYMBOL_WORDS.search(reply):
        return None
    if row["kind"] in ("math", "knowledge"):
        ok = score_answer(row, reply, [])["pass"]
        if row["kind"] == "math":
            ok = ok and row["id"] not in _TWO_ANSWERS
        return reply if ok else None
    if row["kind"] == "tool_no_call":
        return reply if _DECLINE_OR_ASK.search(reply) else None
    return None


def text_row(row: dict[str, Any], i: int, labelled: bool, rule: bool) -> dict[str, Any]:
    """A general row as a text dialogue in the format of training.py (one target: the reply or the call)."""
    system = _prompt(i, rule)
    reply: dict[str, Any] = {"role": "assistant", "content": spoken(row)}
    if row.get("tool_calls"):
        reply["tool_calls"] = row["tool_calls"]
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": f"Owner: {row['user']}" if labelled else row["user"]},
        {**reply, "train": True, "target": TARGET},
    ]
    meta = ("id", "part", "kind", "source", "config", "split", "row_idx", "license")
    return {
        **{k: row[k] for k in meta},
        "category": "general",
        "labelled": labelled,
        "rule": rule,
        "system_prompt": "ours" if system else "none",
        "tools": _tools(row, bool(system)),
        "messages": messages,
    }


def timeline_row(
    row: dict[str, Any], i: int, rule: bool, voice_set: str, reply: str | None = None
) -> dict[str, Any]:
    """A general row as timed events: the spoken question, then the call or the reply (default spoken(row))."""
    system = _prompt(i, rule)
    clip = clip_path(row["id"], voice_set)
    end = round(clip_s(clip), 2) if (EXP / clip).exists() else None
    after = round((end or 0) + FLOOR_GAP_S, 2)
    events: list[dict[str, Any]] = [
        {
            "t_s": 0.0,
            "end_s": end,
            "kind": "line",
            "id": "question",
            "speaker": "host",
            "role": "question",
            "text": row["user"],
            "clip": clip,
            "start": {"at_s": 0},
        }
    ]
    for call in row.get("tool_calls", []):
        events.append(
            {
                "t_s": after,
                "kind": "tool_call",
                "name": call["name"],
                "arguments": call["arguments"],
                "answers": "question",
                "train": True,
            }
        )
    if row.get("answer"):
        events.append(
            {
                "t_s": after,
                "kind": "reply",
                "text": reply or spoken(row),
                "train": True,
                "target": TARGET,
                "answers": "question",
            }
        )
    meta = ("id", "part", "kind", "source", "row_idx", "license")
    return {
        **{k: row[k] for k in meta},
        "category": "general",
        "voice_set": voice_set,
        "system_prompt": system or "",
        "tools": _tools(row, bool(system)),
        "rule": rule,
        "events": events,
        **({} if end is not None else {"clips_missing": [clip]}),
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as JSONL."""
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def export(out_dir: Path, rule: bool) -> dict[str, Any]:
    """Write the general text rows, the mixed training files and the general timelines; return the counts.

    Needs dist/training/training_{labelled,unlabelled}.jsonl from training.export (written just before).
    """
    rows = load_rows()
    if not rows:
        return {"rows": 0, "note": "data/general/rows.jsonl missing: run the fetch step"}
    jobs = {j["file"] for j in json.loads(JOB_FILE.read_text())}
    counts: dict[str, Any] = {}
    for labelled in (True, False):
        version = "labelled" if labelled else "unlabelled"
        for part in ("training", "evaluation"):
            part_rows = [r for r in rows if r["part"] == part]
            text = [text_row(r, i, labelled, rule) for i, r in enumerate(part_rows)]
            _write(out_dir / f"general_{part}_{version}.jsonl", text)
            counts[f"general_{part}_{version}.jsonl"] = len(text)
            if part == "training":
                ours = (out_dir / f"training_{version}.jsonl").read_text().splitlines()
                mixed = [json.loads(line) for line in ours] + text
                random.Random(f"mix-{version}").shuffle(mixed)
                _write(out_dir / f"training_mixed_{version}.jsonl", mixed)
                counts[f"training_mixed_{version}.jsonl"] = {
                    "ours": len(ours),
                    "general": len(text),
                    "general_per_ours": round(len(text) / len(ours), 3),
                }
    for part in ("training", "evaluation"):
        part_rows = [r for r in rows if r["part"] == part]
        timeline = []
        for i, r in enumerate(part_rows):
            vs = next(
                n
                for n in [*TRAINING_VOICE_SETS, EVALUATION_VOICE_SET]
                if clip_path(r["id"], n) in jobs
            )
            timeline.append(timeline_row(r, i, rule, vs))
        _write(out_dir / f"timeline_general_{part}.jsonl", timeline)
        counts[f"timeline_general_{part}.jsonl"] = {
            "rows": len(timeline),
            "clips_missing": sum("clips_missing" in t for t in timeline),
        }
        if part == "training" and DISTILL_FILE.exists():
            # T3: the same rows, with base's own reply as the target where distilled() keeps it
            answers = {a["id"]: a for a in map(json.loads, DISTILL_FILE.read_text().splitlines())}
            t3 = []
            for i, (r, t) in enumerate(zip(part_rows, timeline)):
                own = distilled(r, answers[r["id"]]) if r["id"] in answers else None
                t3.append(timeline_row(r, i, rule, t["voice_set"], own))
                t3[-1]["target_source"] = "base" if own else "reference"
            _write(out_dir / "timeline_general_training_t3.jsonl", t3)
            counts["timeline_general_training_t3.jsonl"] = {
                "rows": len(t3),
                "base_replies": sum(t["target_source"] == "base" for t in t3),
            }
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[f"{r['part']}/{r['kind']}"] = kinds.get(f"{r['part']}/{r['kind']}", 0) + 1
    counts["per_kind"] = kinds
    return counts


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        sys.exit(__doc__)
    print(json.dumps(fetch(), indent=1))
