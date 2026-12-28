#!/bin/bash
set -euo pipefail
umask 077
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
cd "$(dirname "$0")"
python="${PYTHON:-python3.12}"
if ! command -v "$python" >/dev/null; then python=python3; fi
"$python" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 14), "Install Python 3.12 and try again."'
dir="${LIVE_VENV:-$HOME/Library/Caches/LiveVenus/python-$("$python" -c 'import sys;print(sys.implementation.cache_tag)')}"
if [[ ! -x "$dir/bin/python" ]]; then "$python" -m venv "$dir"; fi
if ! cmp -s requirements.txt "$dir/installed.txt"; then
    "$dir/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
    cp requirements.txt "$dir/installed.txt"
fi
exec "$dir/bin/python" -B desktop.py "$@"
