#!/usr/bin/env bash
# Each check runs in its own interpreter to isolate process-global clients.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ -f config/local.env ]]; then source config/local.env; fi
: "${DUPLEX_LLADA_LIVE_MODEL:?Set the local thinker directory in config/local.env}"
# Keep small CPU fixtures from using every visible host thread.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
python=${PYTHON:-runtime/sglang/bin/python}
for check in tests/test_*.py ../web/tests/test_*.py; do
  echo "Running $check"
  "$python" -B "$check"
done
if command -v node >/dev/null; then
  node --input-type=module --check < ../web/static/call.js
  node --input-type=module --check < ../web/static/i18n.js
  for check in ../web/tests/test_*.cjs; do
    node "$check"
  done
else
  echo "Node.js unavailable, skipping web checks"
fi
