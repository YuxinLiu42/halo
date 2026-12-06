"""build_frames.py, with the early encoder layers kept for the early-layer adapter (voice_adapter.py).

build_frames.py itself is not changed. Each dialogue's file gets three more tensors:
  - voice6, voice12: the output of the speech encoder's layers 6 and 12 on the encoder's frames (frames x 1024, float16);
  - audio_pos: for each encoder frame, its position in the file's rows (the rows are the prompt, then the audio frames
    with the frames of calls, tool responses and room notices inserted between them).
The adapter is computed on the encoder's frames (as at inference, where the encoder sees the audio alone) and added
at those positions.

Usage: as build_frames.py.
"""

import functools

import torch

import build_frames as bf

LAYERS = (6, 12)


class VoiceBuilder(bf.Builder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hooked: dict[int, torch.Tensor] = {}
        for layer in LAYERS:
            self.stt.perception.encoder.layers[layer - 1].register_forward_hook(functools.partial(self.keep, layer))

    def keep(self, layer: int, module, args, out) -> None:
        """Keeps a dialogue's first output of the layer: its audio (a later encoder call is the silence template).
        Returns nothing: what a forward hook returns would replace the layer's output."""
        if layer not in self.hooked:
            self.hooked[layer] = out

    @torch.no_grad()
    def build(self, repo, d: dict) -> dict[str, torch.Tensor]:
        self.hooked.clear()
        tensors = super().build(repo, d)
        prompt = self.ov.encode_system_prompt(self.model, self.system_prompt(repo, d), device=self.device)[0]
        p = 0 if prompt is None else prompt.shape[1]
        func = tensors["function_labels"]
        audio_pos = torch.nonzero(func[p:] == self.pad).squeeze(-1) + p  # the rows that are neither prompt nor inserted
        n = audio_pos.shape[0]
        for layer in LAYERS:
            h = self.hooked[layer]
            if not 0 <= h.shape[1] - n <= 2:
                raise ValueError(f"{d['id']}: layer {layer} has {h.shape[1]} frames, the file {n} audio rows")
            tensors[f"voice{layer}"] = h[0, :n].half().cpu()
        tensors["audio_pos"] = audio_pos
        return tensors


if __name__ == "__main__":
    bf.Builder = VoiceBuilder
    bf.main()
