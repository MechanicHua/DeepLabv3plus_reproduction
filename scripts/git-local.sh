#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -d "/home/huayu/.conda/envs/deeplab_torch19/bin" ]; then
  export PATH="/home/huayu/.conda/envs/deeplab_torch19/bin:${PATH}"
fi
exec git --git-dir="${ROOT_DIR}/.git_real" --work-tree="${ROOT_DIR}" "$@"
