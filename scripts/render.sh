#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python render.py --config configs/512.yaml
