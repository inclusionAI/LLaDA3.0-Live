#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
command -v nvcc >/dev/null
NATIVE_ENV_DIR=${DUPLEX_NATIVE_ENV_DIR:-/tmp/duplex_audio_sglang}
python3 -m venv --system-site-packages "$NATIVE_ENV_DIR"
export DUPLEX_SETUP_DIR
DUPLEX_SETUP_DIR=$(mktemp -d)
# The experiment image supplies CUDA 13 and auxiliary SGLang dependencies.
# Install the exercised serving path; avoid optional CUDA Tile rc5's unreachable NVIDIA stub.
"$NATIVE_ENV_DIR/bin/python" - <<'PY'
from pathlib import Path
import os
root = Path(os.environ["DUPLEX_SETUP_DIR"])
lines=Path('requirements/native.txt').read_text().splitlines();native=('sglang==','sglang-omni==','sglang-kernel==','flashinfer-python==')
(root / 'base.txt').write_text('\n'.join(l for l in lines if not l.startswith(native))+'\n')
(root / 'engines.txt').write_text('\n'.join(l for l in lines if l.startswith(native))+'\n')
PY
"$NATIVE_ENV_DIR/bin/pip" install -r "$DUPLEX_SETUP_DIR/base.txt"
"$NATIVE_ENV_DIR/bin/pip" install --no-deps -r "$DUPLEX_SETUP_DIR/engines.txt"
python3 -c 'import os,shutil; shutil.rmtree(os.environ["DUPLEX_SETUP_DIR"])'
mkdir -p runtime results logs
ln -sfn "$NATIVE_ENV_DIR" runtime/sglang
runtime/sglang/bin/python -c 'import torch;from sglang_omni.models.qwen3_omni.bootstrap import create_thinker_scheduler;assert torch.cuda.is_available();print("SGLang-Omni runtime imports passed")'
