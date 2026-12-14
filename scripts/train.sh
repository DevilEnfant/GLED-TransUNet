#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS="${1:-0}"
export CUDA_VISIBLE_DEVICES="$GPUS"
IFS=',' read -r -a devices <<< "$GPUS"
if (( ${#devices[@]} == 1 )); then
  exec python train.py --config configs/512.yaml
fi
exec torchrun --standalone --nnodes=1 --nproc_per_node="${#devices[@]}" train.py --config configs/512.yaml
