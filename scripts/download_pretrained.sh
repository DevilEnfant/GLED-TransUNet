#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights
FILE='weights/R50+ViT-B_16.npz'
URL='https://huggingface.co/ccf92/ViT_IQA_Model/resolve/main/R50%2BViT-B_16.npz'
EXPECTED='ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe'
if [[ ! -f "$FILE" ]]; then
  curl --fail --location --retry 3 --continue-at - --output "$FILE" "$URL"
fi
printf '%s  %s\n' "$EXPECTED" "$FILE" | sha256sum --check
