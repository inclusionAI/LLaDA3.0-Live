#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
model=${1:-}
if [[ -z "$model" ]]; then
  model=$(runtime/sglang/bin/python -c 'import json;print(json.load(open("config/responses_backend.json"))["model"])')
fi
export DUPLEX_BACKEND_MODEL="$model"
runtime/sglang/bin/python - <<'PY'
from pathlib import Path
import json,os,urllib.request
cfg=json.loads(Path('config/responses_backend.json').read_text())
assert os.environ['DUPLEX_BACKEND_MODEL'] in cfg['allowed_models'],'unsupported model'
assert Path(cfg['key_file']).is_file(),'Provider key file missing'
assert Path('config/worker.key').is_file(),'worker credential missing'
assert json.load(urllib.request.urlopen(os.environ.get('DUPLEX_NATIVE_URL','http://127.0.0.1:18892')+'/health',timeout=10))['ready']
PY
count=${DUPLEX_BACKEND_WORKERS:-4}
[[ "$count" =~ ^[0-9]+$ ]] && ((count >= 1 && count <= 16)) || { echo 'DUPLEX_BACKEND_WORKERS must be 1 through 16'; exit 1; }
mkdir -p results logs
for ((i=0; i<count; i++)); do
  pidfile=results/responses_backend.pid
  logfile=logs/responses_backend.log
  if ((i > 0)); then
    pidfile="results/responses_backend_worker${i}.pid"
    logfile="logs/responses_backend_worker${i}.log"
  fi
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then continue; fi
  nohup runtime/sglang/bin/python -u -m duplex_live.worker --name "backend-$DUPLEX_BACKEND_MODEL-$i" --handler duplex_live.responses_backend:handle --url "${DUPLEX_NATIVE_URL:-http://127.0.0.1:18892}" > "$logfile" 2>&1 &
  echo $! > "$pidfile"
  printf 'Started backend worker %s model=%s pid=%s\n' "$i" "$DUPLEX_BACKEND_MODEL" "$!"
done
