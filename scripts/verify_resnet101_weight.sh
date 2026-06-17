#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCH_HOME="${TORCH_HOME:-$ROOT_DIR/pretrained/torch_home}"
WEIGHT_FILE="${WEIGHT_FILE:-$TORCH_HOME/models/resnet101-5d3b4d8f.pth}"
EXPECTED_PREFIX="5d3b4d8f"
SOURCE_URL="https://download.pytorch.org/models/resnet101-5d3b4d8f.pth"

if [ ! -f "$WEIGHT_FILE" ]; then
  echo "[MISSING] $WEIGHT_FILE"
  echo "expected source: $SOURCE_URL"
  echo "place the file there or let train.py download it when network is allowed"
  exit 1
fi

ACTUAL_SHA256="$(sha256sum "$WEIGHT_FILE" | awk '{print $1}')"
echo "weight: $WEIGHT_FILE"
echo "sha256: $ACTUAL_SHA256"

case "$ACTUAL_SHA256" in
  "$EXPECTED_PREFIX"*)
    echo "[OK] sha256 prefix matches $EXPECTED_PREFIX"
    ;;
  *)
    echo "[FAIL] sha256 prefix does not match $EXPECTED_PREFIX" >&2
    exit 1
    ;;
esac
