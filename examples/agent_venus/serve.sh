#!/usr/bin/env bash
# Optional Linux host launcher. Separate, preinstalled HF and vLLM environments.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -z ${MODEL_PATH:-} && -n ${MODEL_ROOT:-} ]]; then MODEL_PATH="$MODEL_ROOT/thinker"; fi
: "${MODEL_PATH:?Set MODEL_PATH to a trusted, duplex-enabled Live HF export}"
: "${LIVE_PYTHON:?Set LIVE_PYTHON to the Python executable in your Live HF environment}"
: "${VLLM_BIN:?Set VLLM_BIN to the vllm executable in your Agent-Venus environment}"
[[ -f "$MODEL_PATH/config.json" && -x "$LIVE_PYTHON" && -x "$VLLM_BIN" ]] || {
  echo "Check MODEL_PATH, LIVE_PYTHON and VLLM_BIN (absolute paths)."; exit 2;
}
prompt=(--system-prompt "$PWD/examples/agent_venus/desktop_prompt.txt")
if "$LIVE_PYTHON" - "$MODEL_PATH/config.json" <<'EOF'
import json, sys
with open(sys.argv[1]) as f:
    presets = json.load(f)["duplex"].get("additional_system_prompts", {})
sys.exit(0 if presets.get("gui") else 1)
EOF
then
    prompt=(--prompt-preset gui)
fi
live= gui=
cleanup() {
    trap - EXIT INT TERM
    for pid in "$live" "$gui"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
CUDA_VISIBLE_DEVICES="${LIVE_GPU:-0}" "$LIVE_PYTHON" hf/hf_duplex.py \
    --model "$MODEL_PATH" --port 18777 "${prompt[@]}" &
live=$!
CUDA_VISIBLE_DEVICES="${VENUS_GPU:-1}" "$VLLM_BIN" serve \
    "${VENUS_WEIGHTS:-inclusionAI/Agent-Venus-35BA3B}" \
    --served-model-name inclusionAI/Agent-Venus-35BA3B \
    --host 127.0.0.1 --port 8000 --trust-remote-code --tensor-parallel-size 1 \
    --max-model-len "${VENUS_CONTEXT:-32768}" --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 &
gui=$!
wait -n "$live" "$gui"
