"""Frame route: turn omni_privacy's timeline export into the per-frame inputs and labels of VoiceChat's LLM.

VoiceChat's LLM gets one input vector per 80 ms frame and predicts the agent's next text token. This script
builds, for every dialogue of `timeline_<split>.jsonl`, exactly what NeMo's training code builds
(`DuplexSTTModel.prepare_inputs`, `parts/label_prep.py`, `data/s2s_dataset.py`), so that the LLM can be trained
outside NeMo with teacher forcing:

    audio   = E[system prompt tokens] ++ perception(mixed user audio)          one row per frame
    text    = pads over the prompt ++ the agent's replies on the frame grid     ([bos] + tokens from the reply's start)
    func    = pads; the tool call and the tool response are INSERTED as extra frames
              (text gets pads there, audio gets encoded silence)
    text    is delayed by 2 frames; func is not
    inputs_embeds[t] = E[text[t]] + audio[t] + 2 * E[func[t]]
    labels[t]        = text[t]      (the usual causal-LM layout: the trainer shifts, so frame t predicts text[t + 1];
                                     -100 where the weight is 0)

Loss weights follow NeMo's (pad 1, bos 12.5, end 7.5, other text 5); they are 0 on the prompt and on replies
marked `train: false`. The function channel's labels and weights are stored too (function_head is not
trained by a plain LM loss, so they are for a later step).

Each dialogue becomes one safetensors file; `index.jsonl` lists them. Needs the VoiceChat checkpoint only for
its speech encoder and embedding table (CPU is enough).

Usage: python build_frames.py --timeline <timeline_training.jsonl> --repo <omni_privacy> \
           --checkpoint <VoiceChat-11B> --nemo <nemo-speech> --out <dir> [--device cpu] [--limit N]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file

FRAME_S = 0.08
IN_RATE = 16000
SPF = int(IN_RATE * FRAME_S)
TEXT_DELAY = 2
SPEECH_S_PER_WORD = 0.4  # the export's planning constant: how long a reply is spoken
END_AFTER_USER_START = 7  # the agent's end token comes this many frames after a user line starts
W_PAD, W_BOS, W_EOS, W_TEXT = 1.0, 12.5, 7.5, 5.0
WF_PAD, WF_MARK, WF_EOTR, WF_CALL = 0.3, 6.0, 3.0, 64.0


def frame(seconds: float) -> int:
    return int(round(seconds / FRAME_S))


def mix_track(repo: Path, events: list[dict], n_frames: int) -> np.ndarray:
    """The dialogue's lines and sounds placed at their planned times (16 kHz mono)."""
    track = np.zeros(n_frames * SPF, dtype=np.float32)
    for e in events:
        if e["kind"] not in ("line", "sound"):
            continue
        pcm, rate = sf.read(str(repo / e["clip"]), dtype="float32", always_2d=True)
        assert rate == IN_RATE, f"{e['clip']}: {rate} Hz"
        pcm = pcm[:, 0] * float(e.get("gain", 1))
        start = frame(e["t_s"]) * SPF
        if e.get("loop"):
            pcm = np.tile(pcm, math.ceil(max(1, len(track) - start) / len(pcm)))
        pcm = pcm[: max(0, len(track) - start)]
        track[start : start + len(pcm)] += pcm
    return np.clip(track, -1.0, 1.0)


class Builder:
    def __init__(self, checkpoint: Path, nemo: Path, device: str) -> None:
        sys.path.insert(0, str(nemo))
        from nemo.collections.speechlm2.data.s2s_dataset import normalize_text
        from nemo.collections.speechlm2.inference.utils import offline_voicechat as ov

        self.ov, self.normalize, self.device = ov, normalize_text, device
        self.template = str(nemo / "examples/speechlm2/function_calling/template.jinja")
        self.model = ov.build_model(str(checkpoint), device=device)
        self.stt = self.model.stt_model.eval()
        self.tok = self.stt.tokenizer
        self.pad, self.bos, self.eos = self.stt.text_pad_id, self.stt.text_bos_id, self.stt.text_eos_id
        self.sotc, self.eotc, self.eotr = self.stt._get_function_call_special_tokens()

    def embed(self, ids: list[int]) -> torch.Tensor:
        return self.stt.embed_tokens(torch.tensor(ids, dtype=torch.long, device=self.device)).float()

    @torch.no_grad()
    def build(self, repo: Path, d: dict) -> dict[str, torch.Tensor]:
        events = d["events"]
        replies = [e for e in events if e["kind"] == "reply"]
        last = max([e.get("end_s", e["t_s"]) for e in events] + [r["t_s"] + len(r["text"].split()) * SPEECH_S_PER_WORD for r in replies])
        n = frame(last + 2.0)

        # Audio: the system prompt's embeddings, then the encoded user audio
        tools = [{"type": "function", "function": t} for t in d["tools"]]
        prompt_ids = self.ov.encode_system_prompt(self.model, self.ov.render_fc_system_prompt(self.template, d["system_prompt"], tools), device=self.device)[0][0].tolist()
        wav = torch.from_numpy(mix_track(repo, events, n)).unsqueeze(0).to(self.device)
        enc, enc_len, _ = self.stt.perception(input_signal=wav, input_signal_length=torch.tensor([wav.shape[1]], device=self.device), return_encoder_emb=True)
        enc = enc[0, : int(enc_len[0])].float()
        n, p = enc.shape[0], len(prompt_ids)

        # Agent text channel on the frame grid (before the delay)
        text = [self.pad] * n
        weight = [W_PAD] * n
        for r in replies:
            ids = [self.bos] + self.tok.text_to_ids(self.normalize(r["text"], use_nemo_text_norm=True))
            at = frame(r["t_s"])
            assert at + len(ids) < n, f"{d['id']}: a reply runs past the end"
            text[at : at + len(ids)] = ids
            weight[at : at + len(ids)] = [W_BOS] + [W_TEXT] * (len(ids) - 1) if r["train"] else [0.0] * len(ids)
        lines = [e for e in events if e["kind"] == "line"]
        for at in [0] + [frame(e["t_s"]) for e in lines[1:]]:  # the model also ends its turn once at the start
            at += END_AFTER_USER_START
            if at < n and text[at] == self.pad:
                text[at], weight[at] = self.eos, W_EOS

        # Function channel: call and response inserted as extra frames
        func, fweight, audio = [self.pad] * n, [WF_PAD] * n, [enc]
        inserts = []
        for e in events:
            if e["kind"] == "tool_call":
                body = self.tok.text_to_ids("<TOOLCALL>" + json.dumps([{"name": e["name"], "arguments": e["arguments"]}]) + "</TOOLCALL>")
                inserts.append((frame(e["t_s"]), [self.sotc] + body + [self.eotc], [WF_MARK] + [WF_CALL] * len(body) + [WF_MARK]))
            elif e["kind"] == "tool_response":
                body = self.tok.text_to_ids("<TOOL_RESPONSE>" + json.dumps([{"result": e["result"]}]) + "</TOOL_RESPONSE>")
                inserts.append((frame(e["t_s"]), body + [self.eotr], [0.0] * len(body) + [WF_EOTR]))
        pieces, cursor, shift = [], 0, 0
        for at, ids, w in sorted(inserts, key=lambda x: x[0]):
            pieces += [enc[cursor:at], self.stt._get_silence_embeddings_from_template(len(ids), device=enc.device, dtype=enc.dtype)]
            cursor = at
            pos = at + shift
            assert text[pos] == self.pad, f"{d['id']}: a call or response falls inside a reply"
            text[pos:pos] = [self.pad] * len(ids)
            weight[pos:pos] = [W_PAD] * len(ids)
            func[pos:pos] = ids
            fweight[pos:pos] = w
            shift += len(ids)
        audio = torch.cat([self.embed(prompt_ids), *pieces, enc[cursor:]])

        # Prompt in front, text delayed, inputs shifted against labels
        text = [self.pad] * (p + TEXT_DELAY) + text[:-TEXT_DELAY]
        weight = [0.0] * p + [W_PAD] * TEXT_DELAY + weight[:-TEXT_DELAY]  # no loss on the prompt's frames
        func, fweight = [self.pad] * p + func, [0.0] * p + fweight
        x = self.embed(text) + audio + 2.0 * self.embed(func)
        return {
            "inputs_embeds": x.half().cpu(),
            "labels": torch.tensor([t if w > 0 else -100 for t, w in zip(text, weight)]),
            "loss_weights": torch.tensor(weight, dtype=torch.float32),
            "function_labels": torch.tensor(func),
            "function_loss_weights": torch.tensor(fweight, dtype=torch.float32),
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--timeline", required=True, type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--nemo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dialogues = [json.loads(line) for line in args.timeline.read_text().splitlines()][: args.limit]
    builder = Builder(args.checkpoint, args.nemo, args.device)
    with (args.out / "index.jsonl").open("w") as index:
        for d in dialogues:
            tensors = builder.build(args.repo, d)
            name = f"{d['id']}.safetensors"
            save_file(tensors, str(args.out / name))
            w = tensors["loss_weights"]
            row = {"id": d["id"], "category": d["category"], "scene": d["scene"], "voice_set": d.get("voice_set"), "file": name,
                   "frames": int(w.shape[0]), "trained_frames": int((w > 0).sum()), "trained_text_tokens": int((w >= W_TEXT).sum())}
            index.write(json.dumps(row) + "\n")
            index.flush()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
