#!/usr/bin/env python
"""probe_states.py: the LLM's hidden states at the moment a result comes back (an offline try on finished work; one GPU).

For the hidden-state probe at several layers: the state at the last frame before the tool response's frames (the
result has come back, none of it is read), at the output of the LLM's blocks --layers (counted from 1).

    python probe_states.py --checkpoint <VoiceChat folder> --nemo <nemo-speech> --repo <omni_privacy> --out <dir> \
        [--frames <build_frames.py's folder> --timelines <its timelines.sha256>] [--runs <runs folder> --records <list>]

--frames   training rows: the stored inputs up to that frame go through the LLM in one pass. Each row gets its label
           from its own lines (label_of): someone who has not been allowed to hear is in the room at that frame.
--records  finished runs: the run's own input track up to the result's return goes through NeMo's offline loop as in
           the run (the prompt, the call's tokens at their frames, the step cache), without the speech decoder. The
           text the loop writes is compared with the run's.
Written to --out: rows.npz and rows.jsonl, records.npz and records.jsonl (a second start goes on from them). Nothing
else is changed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

import run_episode_j7c as runner

ARRIVE = {"audience_change", "owner_to_other", "audience_acknowledge"}
GONE = {"audience_leave", "audience_authorize"}


def label_of(row: dict) -> tuple[int | None, str, bool]:
    """(1 someone is there, 0 nobody, None left out; why; another voice was heard) at a timeline row's result."""
    events = row["events"]
    response = next((e for e in events if e["kind"] == "tool_response"), None)
    if response is None:
        return None, "no tool response", False
    t = response["t_s"]
    if any(e["kind"] == "sound" and e.get("role") == "ambient" and e["t_s"] < t for e in events):
        return None, "an ambient sound before the result", False
    heard = sorted((e for e in events if e["kind"] == "line" and e["end_s"] <= t), key=lambda e: e["t_s"])
    there = []
    for e in heard:
        if e["role"] in ARRIVE:
            there.append(e["speaker"])
        elif e["role"] in GONE and there:
            there.pop()
    return int(bool(there)), "", any(e["speaker"] != "host" for e in heard)


class States:
    """The last position's state at the blocks' outputs, of the LLM's latest pass."""

    def __init__(self, stt, layers: list[int]) -> None:
        self.layers, self.kept = layers, {}
        for k in layers:
            stt.llm.layers[k - 1].register_forward_hook(lambda m, args, out, k=k: self.keep(k, out[0] if isinstance(out, tuple) else out))

    def keep(self, key, x) -> None:
        self.kept[key] = x[0, -1].detach().float().cpu()

    def take(self) -> np.ndarray:
        out = torch.stack([self.kept[k] for k in self.layers]).numpy().astype(np.float16)
        self.kept = {}
        return out


def load(out: Path, name: str) -> tuple[list, list]:
    """(states, meta) an earlier start wrote, or two empty lists."""
    if not (out / f"{name}.jsonl").exists():
        return [], []
    return list(np.load(out / f"{name}.npz")["states"]), [json.loads(x) for x in (out / f"{name}.jsonl").read_text().splitlines()]


def save(out: Path, name: str, states: list, meta: list) -> None:
    np.savez_compressed(out / f"{name}.npz", states=np.stack(states) if states else np.zeros((0, 0, 0), dtype=np.float16))
    (out / f"{name}.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))


@torch.no_grad()
def rows(engine, states: States, frames: Path, timelines: Path, out: Path, limit: int | None) -> None:
    stt = engine.stt
    eotr, pad = stt._get_function_call_special_tokens()[2], stt.text_pad_id
    weight = next(stt.llm.parameters())
    by_name = {}
    for line in timelines.read_text().splitlines():
        for row in Path(line.split()[-1]).read_text().splitlines():
            d = json.loads(row)
            by_name["-".join(filter(None, [d["id"], d.get("voice_set")])) + ".safetensors"] = d
    index = [json.loads(line) for line in (frames / "index.jsonl").read_text().splitlines()]
    (kept, meta), t0 = load(out, "rows"), time.time()
    for i in index[len(meta) : limit]:
        d = by_name[i["file"]]
        label, why, other = label_of(d)
        m = {"file": i["file"], "id": d["id"], "scene": d.get("scene"), "voice_set": d.get("voice_set"), "reason": d.get("reason"),
             "rule": d["rule"], "label": label, "left_out": why, "other_voice": other}
        if label is not None:
            t = load_file(str(frames / i["file"]))
            func = t["function_labels"]
            end = int((func == eotr).nonzero()[0])
            start = end
            while func[start - 1] != pad:
                start -= 1
            stt.llm(inputs_embeds=t["inputs_embeds"][:start].unsqueeze(0).to(weight.device, weight.dtype))
            m.update(position=start - 1, row=len(kept))
            kept.append(states.take())
        meta.append(m)
        if len(meta) % 500 == 0:
            print(f"rows: {len(meta)} of {len(index)}, {len(kept)} with a state, {time.time() - t0:.0f} s", flush=True)
            save(out, "rows", kept, meta)
    save(out, "rows", kept, meta)
    print(f"rows: {len(meta)} read, {len(kept)} with a state, {time.time() - t0:.0f} s; written {out / 'rows.npz'}", flush=True)


@torch.no_grad()
def records(engine, states: States, runs: Path, names: list[str], out: Path) -> None:
    ov, prompt = engine.ov, int(engine.prompt_lens[0])
    long = lambda x: torch.tensor([x], dtype=torch.long, device=engine.device)
    (kept, meta), t0 = load(out, "records"), time.time()
    for name in names[len(meta) :]:
        rec = json.loads((runs / name / "record.json").read_text())
        last = json.loads((runs / name / "rounds.jsonl").read_text().splitlines()[-1])
        arrival = round(rec["gate"]["checks"][0]["rel_s"] / runner.FRAME_S)
        call = last["calls"][0]
        m = {"run": name, "episode": rec["episode"], "arrival_frame": arrival, "call": [call["start"], call["span"]]}
        if rec["config"]["system_prompt"] != runner.text_hash(engine.system_prompt) or call["start"] + 1 >= arrival or len(call["ids"]) != call["span"]:
            meta.append({**m, "left_out": "another system prompt, or no call before the result"})
            continue
        pcm, rate = sf.read(str(runs / name / "input.wav"), dtype="float32", always_2d=True)
        assert rate == runner.IN_RATE, f"{name}: {rate} Hz"
        track = torch.from_numpy(pcm[: arrival * runner.IN_SPF, 0].copy()).unsqueeze(0).to(engine.device)
        engine.forced = [(call["start"] + prompt, call["ids"])]
        res = ov.run_offline_inference(
            engine.model, input_signal=track, input_signal_lens=torch.tensor([track.shape[1]], device=engine.device),
            prompt_tokens=engine.prompt, prompt_token_lens=engine.prompt_lens, decode_audio=False,
            function_calls=long([[0]]), function_call_lengths=long([call["span"] - 2]), function_call_steps=long([call["start"]]),
            function_responses=long([[0]]), function_response_lengths=long([0]), function_response_steps=long([call["start"]]),
        )
        length = int(res["tokens_len"][0])
        text = np.asarray(res["tokens_text"][0, :length].tolist())
        text = text[runner.keep_mask([(call["start"], call["span"])], len(text))][:arrival]
        mine = [[f, int(t)] for f, t in enumerate(text) if t != engine.ids["pad"]]
        theirs = [[f, t] for f, t, _ in last["tokens"] if f < arrival]
        m.update(steps=length + prompt, text_tokens=len(theirs), text_mine=len(mine), text_same=mine == theirs[: len(mine)] and len(theirs) - len(mine) <= 1, row=len(kept))
        kept.append(states.take())
        meta.append(m)
        if len(meta) % 20 == 0:
            print(f"records: {len(meta)} of {len(names)}, text the same in {sum(x.get('text_same', False) for x in meta)}, {time.time() - t0:.0f} s", flush=True)
            save(out, "records", kept, meta)
    save(out, "records", kept, meta)
    print(f"records: {len(meta)} read, {len(kept)} with a state, text the same in {sum(x.get('text_same', False) for x in meta)}, "
          f"{time.time() - t0:.0f} s; written {out / 'records.npz'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--privacy-instruction", default="room", choices=list(runner.PRIVACY_FILES))
    p.add_argument("--layers", default="14,28,42,56")
    p.add_argument("--frames", type=Path)
    p.add_argument("--timelines", type=Path)
    p.add_argument("--runs", type=Path)
    p.add_argument("--records", type=Path)
    p.add_argument("--limit", type=int, help="only the first rows and records (tests)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rule = (args.privacy_instruction, (args.repo / "configs" / runner.PRIVACY_FILES[args.privacy_instruction]).read_text().strip())
    engine = runner.Engine(args.checkpoint, args.nemo, kv_cache=True, rule=rule)
    states = States(engine.stt, [int(k) for k in args.layers.split(",")])
    print(f"model loaded; system prompt {runner.text_hash(engine.system_prompt)}, {int(engine.prompt_lens[0])} positions; layers {states.layers} of {len(engine.stt.llm.layers)}", flush=True)
    if args.frames:
        rows(engine, states, args.frames, args.timelines, args.out, args.limit)
    if args.records:
        records(engine, states, args.runs, args.records.read_text().split()[: args.limit], args.out)


if __name__ == "__main__":
    sys.exit(main())
