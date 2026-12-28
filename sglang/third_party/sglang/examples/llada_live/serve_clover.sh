#!/usr/bin/env bash
set -euo pipefail
mode=${1:-ar}
if [[ "$mode" != ar && "$mode" != self-spec ]]; then
  echo "Usage: bash $0 {ar|self-spec} [extra SGLang arguments]" >&2
  exit 2
fi
if (( $# )); then shift; fi
: "${LLADA_LIVE_MODEL_PATH:?Set LLADA_LIVE_MODEL_PATH to the llada3_live Thinker directory}"
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
task_python=${SGLANG_PYTHON:-python}
export PYTHONPATH="$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
# The server's warmup/health requests target loopback. Container HTTP proxies
# can otherwise route these requests away and kill an already serving process.
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
args=(
  --model-path "$LLADA_LIVE_MODEL_PATH"
  --host "${HOST:-127.0.0.1}" --port "${PORT:-30000}"
  --tp-size 1 --pp-size 1 --dp-size 1 --ep-size 1
  --dtype bfloat16 --attention-backend triton
  --linear-attn-prefill-backend triton --linear-attn-decode-backend triton
  --context-length "${CONTEXT_LENGTH:-32768}"
  --max-total-tokens "${MAX_TOTAL_TOKENS:-32768}"
  --max-running-requests 1 --max-mamba-cache-size 4 --mamba-ssm-dtype float32
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.70}"
  --disable-overlap-schedule --disable-radix-cache --disable-custom-all-reduce
  --disable-shared-experts-fusion --enable-deterministic-inference
  --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled
)
if [[ "$mode" == self-spec ]]; then
  # CLOVER resolves both widths from the trained block size in the export.
  args+=(--speculative-algorithm CLOVER --linear-attn-verify-backend triton
    --speculative-clover-cuda-graph "${LLADA_LIVE_CLOVER_CUDA_GRAPH:-both}")
  # The worker owns preview and verify graphs, so
  # the generic target graph dispatcher above must stay disabled for CLOVER.
  if [[ ${LLADA_LIVE_CLOVER_TUNED_MOE:-1} == 1 ]]; then
    args+=(--speculative-clover-tuned-moe)
  fi
else
  # Warm each allowed AR decode shape, including partially drained batches.
  sizes=(1 2 3 4)
  limit=${LLADA_LIVE_BATCH_SIZE:-1}
  args+=(--cuda-graph-backend-decode full
    --cuda-graph-bs-decode "${sizes[@]:0:limit}" --cuda-graph-max-bs-decode "$limit")
fi
if [[ ${LLADA_LIVE_DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "$task_python" -m sglang.launch_server "${args[@]}" "$@"
  printf '\n'
else
  "$task_python" "$repo_root/python/sglang/srt/configs/llada_live_contract.py" "$LLADA_LIVE_MODEL_PATH"
  exec "$task_python" -m sglang.launch_server "${args[@]}" "$@"
fi
