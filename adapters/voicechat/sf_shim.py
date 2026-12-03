"""Run a script with torchaudio.load / torchaudio.save served by soundfile.

torchaudio 2.10 reads and writes files through torchcodec, which needs FFmpeg libraries the cluster
nodes do not have. WAV files need none of that.

Usage: python sf_shim.py <script.py> [its arguments]
"""

import runpy
import sys

import soundfile as sf
import torch
import torchaudio


def load(path, *args, **kwargs):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


def save(path, wav, sample_rate, *args, **kwargs):
    sf.write(str(path), wav.detach().cpu().float().numpy().T, sample_rate, subtype="PCM_16")


torchaudio.load = load
torchaudio.save = save

if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
