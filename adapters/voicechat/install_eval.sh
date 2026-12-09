#!/usr/bin/env bash
# The evaluation command's environment on a fresh machine (Linux x86_64, an NVIDIA driver for CUDA 12.8, git, a C
# compiler; the Halo image has all of them). Tried on a Modal B200 (2026-12-09, rehearsal R0): 64 s, the same 397
# packages as the venv the development and sealed runs used.
#
#   bash install_eval.sh <venv folder> <NeMo Speech folder>
#
# 1. A venv with Python 3.12 and requirements-eval.txt. Every index is searched (the PyTorch index alone has older
#    certifi and others), mamba-ssm and causal-conv1d come from their prebuilt wheels for torch 2.10 / CUDA 12 without
#    their declared dependencies (quack-kernels, tilelang, apache-tvm-ffi: never installed in the runs' venv), and the
#    13 packages that come as source build with gcc (CC/CXX; a Python that names clang would fail without clang).
# 2. NeMo Speech at the commit the runs used, installed editable without dependencies (its own pins are in the file).
# 3. The models the code loads by Hugging Face id, at the revisions the runs used, into the Hugging Face cache, with
#    the cache's "main" pointed at them: Nemotron-H's remote code and config (VoiceChat's LLM is built from them, by
#    NeMo, with no revision), Parakeet (the heard text and the replies' timing) and TitaNet (J8's speaker signal).
#    Run the evaluation with HF_HUB_OFFLINE=1 and local --checkpoint and --data folders, so that nothing newer is
#    fetched: `hf download <id> --local-dir <folder>` for both first.
# A Hugging Face token, if one is needed, is read from HF_TOKEN.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
VENV=${1:?venv folder} NEMO=${2:?NeMo Speech folder}
NEMO_COMMIT=097dfe9e2f55baf653b83035868bdc89849f1b47
TORCH_INDEX=https://download.pytorch.org/whl/cu128
MAMBA_WHEEL=https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
CONV_WHEEL=https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
export CC=${CC:-gcc} CXX=${CXX:-g++}
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }

uv venv --python 3.12 "$VENV"
rest=$(mktemp)
grep -v '^mamba-ssm==\|^causal-conv1d==\|^nemo-toolkit==' "$A/requirements-eval.txt" > "$rest"
uv pip install --python "$VENV/bin/python" -r "$rest" --extra-index-url $TORCH_INDEX --index-strategy unsafe-best-match
uv pip install --python "$VENV/bin/python" --no-deps "$MAMBA_WHEEL" "$CONV_WHEEL"
rm -f "$rest"

[ -d "$NEMO/.git" ] || git clone -q --filter=blob:none https://github.com/NVIDIA-NeMo/Speech "$NEMO"
git -C "$NEMO" checkout -q $NEMO_COMMIT
uv pip install --python "$VENV/bin/python" --no-deps -e "$NEMO"

"$VENV/bin/python" - <<'EOF'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

PINS = {  # id: (revision, files), as in the cache of the runs
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2": ("6533e8de2c68e4536bf7c411d7a3ce5734111476", ["*.py", "*.json"]),
    "nvidia/parakeet-tdt-1.1b": ("53276c6469d1f17a1352e30c4d11be3d0d7e9575", None),
    "nvidia/speakerverification_en_titanet_large": ("0dc382f40121a5fbd34db10a2bb04d826c2be6a8", None),
}
token = os.environ.get("HF_TOKEN") or None
for repo, (rev, files) in PINS.items():
    path = Path(snapshot_download(repo, revision=rev, allow_patterns=files, token=token))
    ref = path.parent.parent / "refs" / "main"  # an offline load of "main" takes this revision
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(rev)
    print(f"{repo} at {rev[:12]}")
EOF
echo "installed: $(uv pip freeze --python "$VENV/bin/python" | grep -c .) packages; run the evaluation with HF_HUB_OFFLINE=1"
