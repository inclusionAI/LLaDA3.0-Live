#!/usr/bin/env bash
# Install the tested Linux GPU profile without inheriting Python packages.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT PIP_REQUIREMENT PIP_TARGET PIP_PREFIX
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
python3 - <<'PY'
import platform, sys
if sys.version_info[:2] != (3, 12) or sys.platform != "linux" or platform.machine() != "x86_64":
    raise SystemExit("The pinned environment requires CPython 3.12 on Linux x86_64")
PY
case ${DUPLEX_MTP_RUNTIME:-sglang} in
  sglang|torch) ;;
  *) echo 'Unknown DUPLEX_MTP_RUNTIME' >&2; exit 2 ;;
esac
command -v nvcc >/dev/null
command -v gcc >/dev/null
command -v g++ >/dev/null
command -v git >/dev/null
options=(--no-cache-dir --no-deps --require-hashes)
if [[ $# == 2 && $1 == --wheelhouse ]]; then
  options+=(--no-index --find-links "$(realpath "$2")")
elif [[ $# == 0 ]]; then
  options+=(--index-url https://pypi.org/simple --extra-index-url https://pypi.nvidia.com)
else
  echo "Usage: bash scripts/setup_clean.sh [--wheelhouse DIRECTORY]" >&2
  exit 2
fi
for env in sglang selfspec; do
  if [[ -e runtime/$env || -L runtime/$env ]]; then
    echo "Use a new checkout. runtime/$env already exists." >&2
    exit 1
  fi
done
install_env() {
  local target=runtime/$1
  python3 -m venv "$target"
  "$target/bin/python" -m pip install "${options[@]}" --only-binary=:all: -r "requirements/cu13/$2.txt"
}
install_env sglang native
install_env selfspec engine
runtime/sglang/bin/python -m pip install "${options[@]}" --only-binary=:all: -r requirements/cu13/mtp-sglang.txt
runtime/sglang/bin/python -c 'import wetext; from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd'
runtime/sglang/bin/python -c 'from sglang_omni.models.qwen3_omni.bootstrap import create_thinker_scheduler'
echo "Ready. Configure model paths in config/local.env."
