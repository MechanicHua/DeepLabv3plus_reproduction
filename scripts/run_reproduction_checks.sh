#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-deeplab_torch19}"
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
LOG_FILE="${LOG_FILE:-$ROOT_DIR/logs/reproduction_checks.log}"

mkdir -p "$ROOT_DIR/logs" "$MPLCONFIGDIR" "$TORCH_HOME"
export CONDA_ENV ENV_PY MPLCONFIGDIR TORCH_HOME

exec > >(tee "$LOG_FILE") 2>&1

echo "== DeepLabv3+ reproduction checks =="
date -Is
echo "root: $ROOT_DIR"
echo "env_python: $ENV_PY"
echo

echo "== Shell syntax =="
bash -n \
  "$ROOT_DIR/scripts/check_repro_state.sh" \
  "$ROOT_DIR/scripts/download_all_assets.sh" \
  "$ROOT_DIR/scripts/download_voc_sbd_archives.sh" \
  "$ROOT_DIR/scripts/download_resnet101_weight.sh" \
  "$ROOT_DIR/scripts/prepare_voc_sbd_from_archives.sh" \
  "$ROOT_DIR/scripts/start_smoke_voc_sbd.sh" \
  "$ROOT_DIR/scripts/start_smoke_voc_sbd_cpu.sh" \
  "$ROOT_DIR/scripts/start_train_voc_sbd.sh" \
  "$ROOT_DIR/scripts/verify_resnet101_weight.sh"
echo "[OK] shell scripts"
echo

echo "== Python compile =="
MPLCONFIGDIR="$MPLCONFIGDIR" TORCH_HOME="$TORCH_HOME" "$ENV_PY" -m py_compile \
  "$ROOT_DIR/train.py" \
  "$ROOT_DIR/modeling/deeplab.py" \
  "$ROOT_DIR/modeling/backbone/__init__.py" \
  "$ROOT_DIR/utils/saver.py" \
  "$ROOT_DIR/scripts/audit_reproduction_state.py" \
  "$ROOT_DIR/scripts/codepath_cpu_check.py" \
  "$ROOT_DIR/scripts/fixture_voc_sbd_smoke.py" \
  "$ROOT_DIR/scripts/summarize_deeplab_run.py" \
  "$ROOT_DIR/scripts/verify_voc_sbd_layout.py" \
  "$ROOT_DIR/scripts/visualize_voc_prediction.py"
echo "[OK] python compile"
echo

echo "== train.py help =="
MPLCONFIGDIR="$MPLCONFIGDIR" TORCH_HOME="$TORCH_HOME" "$ENV_PY" "$ROOT_DIR/train.py" --help >/dev/null
echo "[OK] train.py --help"
echo

echo "== Environment and data state =="
"$ROOT_DIR/scripts/check_repro_state.sh"
echo

echo "== Local asset search =="
"$ROOT_DIR/scripts/find_local_assets.sh" > "$ROOT_DIR/logs/local_asset_search.log"
cat "$ROOT_DIR/logs/local_asset_search.log"
echo

echo "== Fixture run summary =="
MPLCONFIGDIR="$MPLCONFIGDIR" TORCH_HOME="$TORCH_HOME" "$ENV_PY" \
  "$ROOT_DIR/scripts/summarize_deeplab_run.py" \
  --dataset fixture_pascal \
  --checkname deeplab-resnet-fixture-smoke \
  --log-glob "$ROOT_DIR/logs/fixture_smoke/*.log"
echo

echo "== Reproduction audit =="
"$ROOT_DIR/scripts/audit_reproduction_state.py" --output "$ROOT_DIR/logs/reproduction_audit.md"
echo

echo "== Check output =="
echo "log: $LOG_FILE"
echo "audit: $ROOT_DIR/logs/reproduction_audit.md"
