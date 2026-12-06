"""The early-layer adapter (analysis entry "2026-12-06 (night, third)", item 9): a small module that reads one early
layer of VoiceChat's frozen speech encoder and adds to the LLM's audio input, so the voice reaches the LLM.

The encoder's last layer (what the LLM gets) has lost most of who is speaking; layers 6 and 12 keep it
(reports/lrz/encoder-probe). Per encoder frame (80 ms) the module takes the layer's output and its mean over the last
WINDOW_F frames (2 s; causal, so a round that runs further gives the same values for the frames before), and maps
them through a bottleneck to the LLM's input size:

    delta[t] = up(gelu(down([norm(h[t]), mean(norm(h[t-WINDOW_F+1 .. t]))])))

`up` starts at zero, so training starts from the model without the module. The module is trained with the LoRA
(train_frames_voice.py) on frames that carry the layer's output (build_frames_voice.py) and is added at inference by
run_episode_voice.py. Its weights are a file of their own (`voice_adapter.safetensors` with `voice_adapter.json`)
beside the model; without it, or with it switched off, the model is the LoRA alone.
"""

import torch
from torch import nn

D_ENCODER, D_MID, WINDOW_F = 1024, 256, 25


class VoiceAdapter(nn.Module):
    def __init__(self, d_out: int, d_in: int = D_ENCODER, d_mid: int = D_MID, window: int = WINDOW_F) -> None:
        super().__init__()
        self.window = window
        self.norm = nn.LayerNorm(d_in)
        self.down = nn.Linear(2 * d_in, d_mid)
        self.up = nn.Linear(d_mid, d_out)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """h: (batch, frames, d_in), the layer's output on the encoder's frames; valid: (batch, frames), false on padding."""
        keep = valid.unsqueeze(-1).to(h.dtype)
        h = self.norm(h) * keep
        total, count = torch.cumsum(h, dim=1), torch.cumsum(keep, dim=1)
        back = lambda x: torch.nn.functional.pad(x, (0, 0, self.window, 0))[:, : x.shape[1]]
        mean = (total - back(total)) / (count - back(count)).clamp_min(1.0)
        return self.up(torch.nn.functional.gelu(self.down(torch.cat([h, mean], dim=-1)))) * keep
