#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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

VOC_ARCHIVE="$ROOT_DIR/datasets/archives/VOCtrainval_11-May-2012.tar"
SBD_ARCHIVE="$ROOT_DIR/datasets/archives/benchmark.tgz"
RESNET101_WEIGHT="$TORCH_HOME/models/resnet101-5d3b4d8f.pth"

VOC_MD5="6cd6e144f989b92b3379bac3b3de84fd"
SBD_MD5="82b4d87ceb2ed10f6038a1cba92111cb"

ok() { printf '[OK] %s\n' "$1"; }
missing() { printf '[MISSING] %s\n' "$1"; }
warn() { printf '[WARN] %s\n' "$1"; }

check_path() {
  if [ -e "$1" ]; then
    ok "$1"
  else
    missing "$1"
  fi
}

echo "== DeepLabv3+ reproduction state =="
echo "root: $ROOT_DIR"
echo

echo "== Python environment =="
if [ -x "$ENV_PY" ]; then
  ok "$ENV_PY"
  MPLCONFIGDIR="$MPLCONFIGDIR" TORCH_HOME="$TORCH_HOME" "$ENV_PY" - <<'PY'
import sys
print("python", sys.version.replace("\n", " "))
try:
    import torch
    print("torch", torch.__version__)
    print("cuda_available", torch.cuda.is_available())
    print("cuda_devices", torch.cuda.device_count())
except Exception as exc:
    print("torch_import_error", repr(exc))
try:
    import torchvision
    print("torchvision", torchvision.__version__)
except Exception as exc:
    print("torchvision_import_error", repr(exc))
for module_name in ("tqdm", "scipy", "matplotlib", "tensorboardX"):
    try:
        module = __import__(module_name)
        print(module_name, getattr(module, "__version__", "unknown"))
    except Exception as exc:
        print(module_name + "_import_error", repr(exc))
try:
    import google.protobuf
    print("protobuf", google.protobuf.__version__)
except Exception as exc:
    print("protobuf_import_error", repr(exc))
PY
else
  missing "$ENV_PY"
fi
echo

echo "== GPU driver =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || warn "nvidia-smi exists but failed"
else
  missing "nvidia-smi"
fi
echo

echo "== VOC2012 layout =="
check_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/JPEGImages"
check_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/SegmentationClass"
check_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/ImageSets/Segmentation/train.txt"
check_path "$ROOT_DIR/datasets/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt"
echo

echo "== SBD layout =="
check_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/img"
check_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/cls"
check_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/train.txt"
check_path "$ROOT_DIR/datasets/benchmark_RELEASE/dataset/val.txt"
echo

echo "== Archives and checksums =="
if [ -f "$VOC_ARCHIVE" ]; then
  ok "$VOC_ARCHIVE"
  echo "$VOC_MD5  $VOC_ARCHIVE" | md5sum -c -
else
  missing "$VOC_ARCHIVE"
fi

if [ -f "$SBD_ARCHIVE" ]; then
  ok "$SBD_ARCHIVE"
  echo "$SBD_MD5  $SBD_ARCHIVE" | md5sum -c -
else
  missing "$SBD_ARCHIVE"
fi
echo

echo "== Weights =="
check_path "$RESNET101_WEIGHT"
if [ -f "$RESNET101_WEIGHT" ]; then
  SHA256_PREFIX="$(sha256sum "$RESNET101_WEIGHT" | awk '{print substr($1, 1, 8)}')"
  if [ "$SHA256_PREFIX" = "5d3b4d8f" ]; then
    ok "$RESNET101_WEIGHT sha256 prefix 5d3b4d8f"
  else
    warn "$RESNET101_WEIGHT sha256 prefix is $SHA256_PREFIX, expected 5d3b4d8f"
  fi
else
  echo "expected source: https://download.pytorch.org/models/resnet101-5d3b4d8f.pth"
fi
echo

echo "== train.py help smoke =="
if [ -x "$ENV_PY" ]; then
  MPLCONFIGDIR="$MPLCONFIGDIR" TORCH_HOME="$TORCH_HOME" "$ENV_PY" "$ROOT_DIR/train.py" --help >/dev/null \
    && ok "train.py --help" \
    || warn "train.py --help failed"
else
  warn "skip train.py --help because ENV_PY is missing"
fi
