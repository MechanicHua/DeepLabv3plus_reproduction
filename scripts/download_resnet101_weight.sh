#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCH_HOME="${TORCH_HOME:-$ROOT_DIR/pretrained/torch_home}"
WEIGHT_FILE="${WEIGHT_FILE:-$TORCH_HOME/models/resnet101-5d3b4d8f.pth}"
SOURCE_URL="https://download.pytorch.org/models/resnet101-5d3b4d8f.pth"
EXPECTED_PREFIX="5d3b4d8f"

mkdir -p "$(dirname "$WEIGHT_FILE")"

if [ ! -f "$WEIGHT_FILE" ]; then
  echo "downloading: $SOURCE_URL"
  echo "target: $WEIGHT_FILE"
  curl \
    -L \
    --fail \
    --retry 5 \
    --retry-delay 10 \
    --connect-timeout 30 \
    --continue-at - \
    "$SOURCE_URL" \
    -o "$WEIGHT_FILE"
else
  echo "weight exists: $WEIGHT_FILE"
fi

ACTUAL_SHA256="$(sha256sum "$WEIGHT_FILE" | awk '{print $1}')"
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
