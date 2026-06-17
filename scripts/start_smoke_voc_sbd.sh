#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-deeplab_torch19}"
if [ -n "${ENV_DIR:-}" ]; then
  ACTIVATE_TARGET="$ENV_DIR"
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
TMUX_SOCKET="${TMUX_SOCKET:-$ROOT_DIR/logs/tmux/deeplab.sock}"
SESSION="${SESSION:-deeplab_smoke}"
VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
GPU_IDS="${GPU_IDS:-0}"
CHECKNAME="${CHECKNAME:-deeplab-resnet-smoke}"
BACKBONE="${BACKBONE:-resnet}"
LR="${LR:-0.00175}"
BATCH_SIZE="${BATCH_SIZE:-2}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-$BATCH_SIZE}"
WORKERS="${WORKERS:-2}"
EPOCHS="${EPOCHS:-1}"
OUT_STRIDE="${OUT_STRIDE:-16}"
LOSS_TYPE="${LOSS_TYPE:-ce}"
USE_SBD="${USE_SBD:-True}"
PRETRAINED="${PRETRAINED:-True}"
BASE_SIZE="${BASE_SIZE:-513}"
CROP_SIZE="${CROP_SIZE:-513}"
MAX_TRAIN_ITERS="${MAX_TRAIN_ITERS:-5}"
MAX_VAL_ITERS="${MAX_VAL_ITERS:-5}"
SMOKE_LOG_DIR="$ROOT_DIR/logs/smoke"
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

if [[ "$VISIBLE_DEVICES" == *","* ]] || [[ "$GPU_IDS" == *","* ]]; then
  echo "single-GPU policy violation: CUDA_VISIBLE_DEVICES=$VISIBLE_DEVICES GPU_IDS=$GPU_IDS" >&2
  echo "Expose exactly one physical GPU and use GPU_IDS=0." >&2
  exit 1
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for smoke training" >&2
  exit 1
fi

if ! "$ENV_DIR/bin/python" - <<'PY' >/dev/null 2>&1
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
then
  echo "PyTorch CUDA is not available in $ENV_DIR; refusing to start the GPU smoke test" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi >/dev/null 2>&1 || echo "warning: nvidia-smi failed, but PyTorch CUDA check passed" >&2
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
echo "launch command:"
echo "CUDA_VISIBLE_DEVICES=$VISIBLE_DEVICES python train.py --backbone $BACKBONE --out-stride $OUT_STRIDE --lr $LR --workers $WORKERS --use-sbd $USE_SBD --epochs $EPOCHS --batch-size $BATCH_SIZE --test-batch-size $TEST_BATCH_SIZE --gpu-ids $GPU_IDS --checkname $CHECKNAME --eval-interval 1 --dataset pascal --pretrained $PRETRAINED --loss-type $LOSS_TYPE --base-size $BASE_SIZE --crop-size $CROP_SIZE --max-train-iters $MAX_TRAIN_ITERS --max-val-iters $MAX_VAL_ITERS"
CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" python train.py --backbone "$BACKBONE" --out-stride "$OUT_STRIDE" --lr "$LR" --workers "$WORKERS" --use-sbd "$USE_SBD" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --test-batch-size "$TEST_BATCH_SIZE" --gpu-ids "$GPU_IDS" --checkname "$CHECKNAME" --eval-interval 1 --dataset pascal --pretrained "$PRETRAINED" --loss-type "$LOSS_TYPE" --base-size "$BASE_SIZE" --crop-size "$CROP_SIZE" --max-train-iters "$MAX_TRAIN_ITERS" --max-val-iters "$MAX_VAL_ITERS" 2>&1 | tee "$SMOKE_LOG"
EOF
)

tmux -S "$TMUX_SOCKET" new-session -d -s "$SESSION" "$COMMAND"
echo "started tmux session: $SESSION"
echo "tmux socket: $TMUX_SOCKET"
echo "log: $SMOKE_LOG"
