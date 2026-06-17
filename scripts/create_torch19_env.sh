#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-deeplab_torch19}"
SOURCE_ENV="${SOURCE_ENV:-/public/apps/anaconda3/envs/pytorch}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/env}"
LOG_FILE="$LOG_DIR/create_${ENV_NAME}_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

exec > >(tee "$LOG_FILE") 2>&1

echo "== Create DeepLab PyTorch 1.x compatibility environment =="
date -Is
echo "root: $ROOT_DIR"
echo "env_name: $ENV_NAME"
echo "source_env: $SOURCE_ENV"
echo "log: $LOG_FILE"
echo

source /public/apps/anaconda3/etc/profile.d/conda.sh

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "environment exists: $ENV_NAME"
else
  echo "cloning $SOURCE_ENV -> $ENV_NAME"
  conda create -y -n "$ENV_NAME" --clone "$SOURCE_ENV"
fi

conda activate "$ENV_NAME"

echo "== Install runtime dependencies =="
pip install \
  tqdm==4.66.5 \
  scipy==1.7.3 \
  matplotlib==3.5.3 \
  tensorboardX==1.8 \
  protobuf==3.19.6

echo "== Verify environment =="
python - <<'PY'
import sys
print("python", sys.version.replace("\n", " "))
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_devices", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
import torchvision
print("torchvision", torchvision.__version__)
for name in ("tqdm", "scipy", "matplotlib", "tensorboardX"):
    mod = __import__(name)
    print(name, getattr(mod, "__version__", "unknown"))
import google.protobuf
print("protobuf", google.protobuf.__version__)
PY

echo "== Export snapshots =="
conda env export > "$ROOT_DIR/environment_${ENV_NAME}.yml"
conda list --explicit > "$ROOT_DIR/environment_${ENV_NAME}_explicit.txt"
pip freeze > "$ROOT_DIR/requirements_${ENV_NAME}.txt"

echo "environment completed: $ENV_NAME"
echo "log: $LOG_FILE"
