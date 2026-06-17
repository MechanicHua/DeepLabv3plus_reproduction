#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/download}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/assets_${RUN_ID}.log"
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
TORCH_HOME="${TORCH_HOME:-$ROOT_DIR/pretrained/torch_home}"

mkdir -p "$LOG_DIR" "$MPLCONFIGDIR" "$TORCH_HOME/models"

exec > >(tee "$LOG_FILE") 2>&1

echo "== DeepLabv3+ asset download =="
date -Is
echo "root: $ROOT_DIR"
echo "env_python: $ENV_PY"
echo "torch_home: $TORCH_HOME"
echo "log: $LOG_FILE"
echo

echo "== Download and extract VOC2012/SBD =="
EXTRACT=1 "$ROOT_DIR/scripts/download_voc_sbd_archives.sh"
echo

echo "== Download ResNet101 ImageNet weight =="
TORCH_HOME="$TORCH_HOME" "$ROOT_DIR/scripts/download_resnet101_weight.sh"
echo

echo "== Verify VOC/SBD layout =="
MPLCONFIGDIR="$MPLCONFIGDIR" "$ENV_PY" "$ROOT_DIR/scripts/verify_voc_sbd_layout.py" \
  --root "$ROOT_DIR" \
  --samples "${SAMPLES:-3}"
echo

echo "== Reproduction state after asset download =="
CONDA_ENV="$CONDA_ENV" ENV_PY="$ENV_PY" MPLCONFIGDIR="$MPLCONFIGDIR" TORCH_HOME="$TORCH_HOME" \
  "$ROOT_DIR/scripts/check_repro_state.sh"
echo

echo "asset download completed"
echo "log: $LOG_FILE"
