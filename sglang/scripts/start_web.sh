#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if test -f results/web_ui.pid && kill -0 "$(cat results/web_ui.pid)" 2>/dev/null; then
 echo 'Web UI already running.';exit 0
fi
PYTHONPATH=src:.. nohup runtime/sglang/bin/python -m uvicorn duplex_live.web_gateway:application --host "${DUPLEX_UI_HOST:-127.0.0.1}" --port "${DUPLEX_UI_PORT:-18884}" --ws-max-size 131072 --ws-max-queue 8 --no-access-log > logs/web_ui.log 2>&1 &
echo $! > results/web_ui.pid
echo "Started web UI on port ${DUPLEX_UI_PORT:-18884}."
