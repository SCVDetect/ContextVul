#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python replicate.py all "${1:-pilot}" --seed "${SEED:-17}" "${@:2}"
