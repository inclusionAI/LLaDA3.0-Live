#!/usr/bin/env bash
# Compatibility entry point for a separately managed engine and speech pool.
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash scripts/start_llada_live.sh --harness-only
