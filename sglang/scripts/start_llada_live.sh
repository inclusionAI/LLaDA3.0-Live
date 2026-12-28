#!/usr/bin/env bash
# Launch the streaming stack, or attach to separately managed engine and TTS.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ -f config/local.env ]]; then source config/local.env; fi
case ${1:-} in
  ""|--harness-only) ;;
  *) echo "Usage: bash scripts/start_llada_live.sh [--harness-only]" >&2; exit 2 ;;
esac
mkdir -p results logs
export PYTHONDONTWRITEBYTECODE=1
export DUPLEX_FRONTEND=llada_live
export CUDA_VISIBLE_DEVICES="${DUPLEX_CLOVER_GPU:-${DUPLEX_GPU:-0}}" OMP_NUM_THREADS=1
: "${DUPLEX_LLADA_LIVE_MODEL:?Set the LLaDA-Live checkpoint in config/local.env}"
export DUPLEX_TALKER_SPEAKER="${DUPLEX_TALKER_SPEAKER:-llada_female}"
export DUPLEX_TTS_TOKEN_TRANSPORT=llada_live_ids
export DUPLEX_RECORDINGS_DIR="${DUPLEX_RECORDINGS_DIR:-$PWD/state_backup/call_recordings}"
export DUPLEX_LLADA_LIVE_NATIVE_MODEL="${DUPLEX_LLADA_LIVE_NATIVE_MODEL:-/tmp/duplex_llada_live_native}"
export DUPLEX_STATE_DB="${DUPLEX_STATE_DB:-/tmp/duplex_audio_state/tasks.sqlite3}"
export DUPLEX_STATE_BACKUP_DIR="${DUPLEX_STATE_BACKUP_DIR:-$PWD/state_backup}"
export DUPLEX_SPEECH_URL="${DUPLEX_SPEECH_URL:-http://127.0.0.1:${DUPLEX_LLADA_LIVE_SPEECH_PORT:-18891}}"
port=${DUPLEX_LLADA_LIVE_PORT:-18892}
export DUPLEX_NATIVE_URL="http://127.0.0.1:$port"
python=runtime/sglang/bin/python

check_port() {
  "$python" - "$1" <<'PY'
import socket, sys
with socket.socket() as sock:
    if sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0:
        raise SystemExit(f"Port {sys.argv[1]} already in use, refusing a second service")
PY
}
check_port "$port"
if [[ ${1:-} != --harness-only ]]; then
  : "${DUPLEX_MTP_MODEL:?Set the HF Talker directory}"
  case ${DUPLEX_MTP_RUNTIME:-sglang} in
    sglang|torch) ;;
    *) echo "DUPLEX_MTP_RUNTIME must be sglang or torch" >&2; exit 2 ;;
  esac
  case ${DUPLEX_LLADA_LIVE_ENGINE:-omni} in
    sglang|clover)
      check_port "${DUPLEX_CLOVER_PORT:-18895}"
      nohup bash scripts/start_selfspec_engine.sh > logs/engine.log 2>&1 </dev/null &
      echo $! > results/engine.pid
      ;;
    omni)
      "$python" scripts/prepare_llada_live.py \
        --model "$DUPLEX_LLADA_LIVE_MODEL" --output "$DUPLEX_LLADA_LIVE_NATIVE_MODEL"
      ;;
    *) echo "Unknown DUPLEX_LLADA_LIVE_ENGINE" >&2; exit 2 ;;
  esac
  bash scripts/start_speech_pool.sh
  if [[ ${DUPLEX_LLADA_LIVE_ENGINE:-omni} != omni ]]; then
    "$python" scripts/wait_ready.py engine "$DUPLEX_CLOVER_URL"
  fi
fi

nohup "$python" -m uvicorn duplex_live.server:app --app-dir src \
  --host 127.0.0.1 --port "$port" --no-access-log \
  > logs/llada_live_service.log 2>&1 </dev/null &
echo $! > results/llada_live_service.pid
"$python" scripts/wait_ready.py llada_live_service "$DUPLEX_NATIVE_URL"
if [[ "${DUPLEX_LLADA_LIVE_DELEGATION:-0}" == 1 ]]; then
  bash scripts/start_responses_backend.sh "${DUPLEX_BACKEND_MODEL:-}"
fi
if [[ "${DUPLEX_LLADA_LIVE_WEB:-1}" == 1 ]]; then
  bash scripts/start_web.sh
fi
