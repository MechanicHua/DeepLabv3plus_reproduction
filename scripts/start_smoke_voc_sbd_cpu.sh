#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-deeplab_py36}"
if [ -n "${ENV_DIR:-}" ]; then
  ACTIVATE_TARGET="$ENV_DIR"
  ENV_DIR="$ENV_DIR"
elif [ -x "$HOME/.conda/envs/$CONDA_ENV/bin/python" ]; then
  ENV_DIR="$HOME/.conda/envs/$CONDA_ENV"
  ACTIVATE_TARGET="$CONDA_ENV"
elif [ -x "/public/apps/anaconda3/envs/$CONDA_ENV/bin/python" ]; then
  ENV_DIR="/public/apps/anaconda3/envs/$CONDA_ENV"
  ACTIVATE_TARGET="$CONDA_ENV"
else
  ENV_DIR="$ROOT_DIR/env/deeplab_py36"
  ACTIVATE_TARGET="$ENV_DIR"
fi

TMUX_SOCKET="${TMUX_SOCKET:-$ROOT_DIR/logs/tmux/deeplab_cpu.sock}"
SESSION="${SESSION:-deeplab_smoke_cpu}"
CHECKNAME="${CHECKNAME:-deeplab-resnet-smoke-cpu}"
PRETRAINED="${PRETRAINED:-True}"
BASE_SIZE="${BASE_SIZE:-129}"
CROP_SIZE="${CROP_SIZE:-129}"
MAX_TRAIN_ITERS="${MAX_TRAIN_ITERS:-2}"
MAX_VAL_ITERS="${MAX_VAL_ITERS:-2}"
SMOKE_LOG_DIR="$ROOT_DIR/logs/smoke_cpu"
SMOKE_LOG="$SMOKE_LOG_DIR/${CHECKNAME}_$(date +%Y%m%d_%H%M%S).log"

require_path() {
  if [ ! -e "$1" ]; then
    echo "missing required path: $1" >&2
    exit 1
  fi
}

require_path "$ENV_DIR/bin/python"
require_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/JPEGImages"
require_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/SegmentationClass"
require_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/ImageSets/Segmentation/train.txt"
require_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt"
require_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/img"
require_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/cls"
require_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/train.txt"
require_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/val.txt"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for CPU smoke training" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/logs/tmux" "$SMOKE_LOG_DIR" "$ROOT_DIR/logs/matplotlib" "$ROOT_DIR/pretrained/torch_home"

if tmux -S "$TMUX_SOCKET" has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

COMMAND=$(cat <<EOF
cd "$ROOT_DIR"
source /public/apps/anaconda3/etc/profile.d/conda.sh
conda activate "$ACTIVATE_TARGET"
export TORCH_HOME="$ROOT_DIR/pretrained/torch_home"
export MPLCONFIGDIR="$ROOT_DIR/logs/matplotlib"
python train.py --backbone resnet --lr 0.007 --workers 0 --use-sbd True --epochs 1 --batch-size 1 --test-batch-size 1 --gpu-ids 0 --checkname "$CHECKNAME" --eval-interval 1 --dataset pascal --pretrained "$PRETRAINED" --base-size "$BASE_SIZE" --crop-size "$CROP_SIZE" --max-train-iters "$MAX_TRAIN_ITERS" --max-val-iters "$MAX_VAL_ITERS" --no-cuda 2>&1 | tee "$SMOKE_LOG"
EOF
)

tmux -S "$TMUX_SOCKET" new-session -d -s "$SESSION" "$COMMAND"
echo "started tmux session: $SESSION"
echo "tmux socket: $TMUX_SOCKET"
echo "log: $SMOKE_LOG"
