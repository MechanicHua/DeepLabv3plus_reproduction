#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE_DIR="${ARCHIVE_DIR:-$ROOT_DIR/datasets/archives}"
VOC_FILE="${VOC_FILE:-$ARCHIVE_DIR/VOCtrainval_11-May-2012.tar}"
SBD_FILE="${SBD_FILE:-$ARCHIVE_DIR/benchmark.tgz}"
CONDA_ENV="${CONDA_ENV:-deeplab_py36}"
DEFAULT_ENV_PY="$HOME/.conda/envs/$CONDA_ENV/bin/python"
if [ ! -x "$DEFAULT_ENV_PY" ]; then
  DEFAULT_ENV_PY="/public/apps/anaconda3/envs/$CONDA_ENV/bin/python"
fi
if [ ! -x "$DEFAULT_ENV_PY" ]; then
  DEFAULT_ENV_PY="$ROOT_DIR/env/deeplab_py36/bin/python"
fi
ENV_PY="${ENV_PY:-$DEFAULT_ENV_PY}"
MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT_DIR/logs/matplotlib}"

VOC_MD5="6cd6e144f989b92b3379bac3b3de84fd"
SBD_MD5="82b4d87ceb2ed10f6038a1cba92111cb"

require_file() {
  if [ ! -f "$1" ]; then
    echo "missing required archive: $1" >&2
    exit 1
  fi
}

require_file "$VOC_FILE"
require_file "$SBD_FILE"
require_file "$ENV_PY"

mkdir -p "$ROOT_DIR/datasets" "$MPLCONFIGDIR"

echo "checking archive md5"
echo "$VOC_MD5  $VOC_FILE" | md5sum -c -
echo "$SBD_MD5  $SBD_FILE" | md5sum -c -

echo "extracting VOC archive"
tar -xf "$VOC_FILE" -C "$ROOT_DIR/datasets"

echo "extracting SBD archive"
tar -xzf "$SBD_FILE" -C "$ROOT_DIR/datasets"

echo "verifying extracted VOC/SBD layout"
MPLCONFIGDIR="$MPLCONFIGDIR" "$ENV_PY" "$ROOT_DIR/scripts/verify_voc_sbd_layout.py" \
  --root "$ROOT_DIR" \
  --samples "${SAMPLES:-3}"

echo "dataset preparation completed"
