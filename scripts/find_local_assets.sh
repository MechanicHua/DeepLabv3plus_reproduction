#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAXDEPTH="${MAXDEPTH:-6}"

if [ "$#" -gt 0 ]; then
  SEARCH_ROOTS=("$@")
else
  SEARCH_ROOTS=("/home/huayu" "/public" "/mnt")
fi

echo "== DeepLabv3+ local asset search =="
echo "project root: $ROOT_DIR"
echo "maxdepth: $MAXDEPTH"
echo

for root in "${SEARCH_ROOTS[@]}"; do
  if [ ! -e "$root" ]; then
    echo "[SKIP] $root does not exist"
    continue
  fi

  echo "== Search root: $root =="
  find "$root" -maxdepth "$MAXDEPTH" \
    \( -path "$ROOT_DIR/logs" -o -path "$ROOT_DIR/logs/*" \) -prune -o \
    \( \
      -name 'VOCtrainval_11-May-2012.tar' -o \
      -name 'benchmark.tgz' -o \
      -name 'resnet101-5d3b4d8f.pth' -o \
      -name 'VOC2012' -o \
      -name 'benchmark_RELEASE' \
    \) -print 2>/dev/null || true
  echo
done
