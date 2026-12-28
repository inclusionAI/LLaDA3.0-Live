#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
# Allow an AR control on a separate port without rewriting local.env.
port=${DUPLEX_CLOVER_PORT:-}
mode=${DUPLEX_CLOVER_MODE:-}
if [[ -f config/local.env ]]; then source config/local.env; fi
# Older split deployments explicitly selected the clover adapter.
mode=${mode:-${DUPLEX_CLOVER_MODE:-}}
if [[ -z $mode && ${DUPLEX_LLADA_LIVE_ENGINE:-} == clover ]]; then mode=self-spec; fi
mode=${mode:-ar}
export HOST=127.0.0.1
: "${DUPLEX_CLOVER_SOURCE:?Set the pinned SGLang source directory}"
: "${DUPLEX_LLADA_LIVE_MODEL:?Set the llada3_live Thinker directory}"
python3 scripts/prepare_sglang.py "$DUPLEX_CLOVER_SOURCE" --check
case ${DUPLEX_CLOVER_SAMPLING:-greedy} in
  greedy) ;;
  rejection)
    [[ $mode == self-spec ]] || {
      echo "Rejection sampling requires self-spec mode" >&2; exit 1;
    }
    export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
    ;;
  *) echo "Unknown DUPLEX_CLOVER_SAMPLING" >&2; exit 1 ;;
esac
export LLADA_LIVE_MODEL_PATH="$DUPLEX_LLADA_LIVE_MODEL"
export SGLANG_PYTHON="${DUPLEX_CLOVER_PYTHON:-$PWD/runtime/selfspec/bin/python}"
export CUDA_VISIBLE_DEVICES="${DUPLEX_CLOVER_GPU:-${DUPLEX_GPU:-0}}"
export PORT="${port:-${DUPLEX_CLOVER_PORT:-18895}}"
export CONTEXT_LENGTH=32768 MAX_TOTAL_TOKENS="${DUPLEX_LLADA_LIVE_KV_TOKENS:-262144}"
export MEM_FRACTION_STATIC="${DUPLEX_CLOVER_MEMORY_FRACTION:-0.30}"
export LLADA_LIVE_SHORT_PREFILL=${LLADA_LIVE_SHORT_PREFILL:-1}
export SGLANG_ENABLE_COLOCATED_BATCH_GEN=1
export LLADA_LIVE_BATCH_SIZE=${DUPLEX_CLOVER_BATCH_SIZE:-4}
[[ $LLADA_LIVE_BATCH_SIZE =~ ^[1-4]$ ]] || { echo "Batch size must be 1..4" >&2; exit 2; }
# Each of eight streaming sessions retains a request row between chunks.
# Leave a full microbatch free for the scheduler's admission check.
rows=$((8 + LLADA_LIVE_BATCH_SIZE))
exec bash "$DUPLEX_CLOVER_SOURCE/examples/llada_live/serve_clover.sh" "$mode" \
  --enable-streaming-session --max-mamba-cache-size 32 \
  --max-running-requests "$rows" --pp-max-micro-batch-size "$LLADA_LIVE_BATCH_SIZE" "$@"
