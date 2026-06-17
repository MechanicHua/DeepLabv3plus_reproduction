#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE_DIR="$ROOT_DIR/datasets/archives"
EXTRACT="${EXTRACT:-0}"

VOC_URL="http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
VOC_FILE="$ARCHIVE_DIR/VOCtrainval_11-May-2012.tar"
VOC_MD5="6cd6e144f989b92b3379bac3b3de84fd"

SBD_URL="https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz"
SBD_FILE="$ARCHIVE_DIR/benchmark.tgz"
SBD_MD5="82b4d87ceb2ed10f6038a1cba92111cb"

download_if_missing() {
  local url="$1"
  local output="$2"

  if [ -f "$output" ]; then
    echo "archive exists: $output"
    return
  fi

  echo "downloading: $url"
  echo "target: $output"
  curl \
    -L \
    --fail \
    --retry 5 \
    --retry-delay 10 \
    --connect-timeout 30 \
    --continue-at - \
    "$url" \
    -o "$output"
}

mkdir -p "$ARCHIVE_DIR"

download_if_missing "$VOC_URL" "$VOC_FILE"
download_if_missing "$SBD_URL" "$SBD_FILE"

echo "$VOC_MD5  $VOC_FILE" | md5sum -c -
echo "$SBD_MD5  $SBD_FILE" | md5sum -c -

if [ "$EXTRACT" = "1" ]; then
  echo "extracting VOC archive under $ROOT_DIR/datasets"
  tar -xf "$VOC_FILE" -C "$ROOT_DIR/datasets"
  echo "extracting SBD archive under $ROOT_DIR/datasets"
  tar -xzf "$SBD_FILE" -C "$ROOT_DIR/datasets"
else
  echo "archives verified. Set EXTRACT=1 to extract them."
fi
