#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p results logs
export DUPLEX_TALKER_PYTHON="${DUPLEX_TALKER_PYTHON:-$PWD/runtime/sglang/bin/python}"
export DUPLEX_TTS_WORKERS="${DUPLEX_TTS_WORKERS:-4}"
export DUPLEX_TTS_WORKER_BASE_PORT="${DUPLEX_TTS_WORKER_BASE_PORT:-18901}"
export CUDA_VISIBLE_DEVICES="${DUPLEX_GPU:-0}" OMP_NUM_THREADS=1
IFS=, read -r -a speech_gpus <<< "${DUPLEX_TTS_GPUS:-${DUPLEX_GPU:-0}}"
for ((i=0; i<DUPLEX_TTS_WORKERS; i++)); do
  pidfile="results/llada_live_speech_worker${i}.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then continue; fi
  gpu=${speech_gpus[$((i % ${#speech_gpus[@]}))]}
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$DUPLEX_TALKER_PYTHON" -m uvicorn duplex_live.speech_server:app --app-dir src \
    --host 127.0.0.1 --port "$((DUPLEX_TTS_WORKER_BASE_PORT+i))" --no-access-log \
    > "logs/llada_live_speech_worker${i}.log" 2>&1 &
  echo $! > "$pidfile"
done
if [[ -f results/llada_live_speech.pid ]] && kill -0 "$(cat results/llada_live_speech.pid)" 2>/dev/null; then exit 0; fi
nohup runtime/sglang/bin/python -m uvicorn duplex_live.speech_pool:app --app-dir src \
  --host 127.0.0.1 --port "${DUPLEX_LLADA_LIVE_SPEECH_PORT:-18891}" --no-access-log \
  > logs/llada_live_speech.log 2>&1 &
echo $! > results/llada_live_speech.pid
