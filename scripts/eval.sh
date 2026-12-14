#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${1:-0}"
exec python evaluation.py --config configs/512.yaml --device cuda:0
