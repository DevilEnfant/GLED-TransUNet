#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python predict_render.py --config configs/512.yaml "$@"
