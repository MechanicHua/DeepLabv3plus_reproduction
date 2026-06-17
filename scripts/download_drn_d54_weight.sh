#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="${URL:-http://dl.yf.io/drn/drn_d_54-0e0534ff.pth}"
OUT="${OUT:-$ROOT_DIR/pretrained/torch_home/hub/checkpoints/drn_d_54-0e0534ff.pth}"
EXPECTED_SIZE="${EXPECTED_SIZE:-143493874}"
PARTS="${PARTS:-8}"
LOG_PREFIX="${LOG_PREFIX:-$ROOT_DIR/logs/downloads/drn_d54_part}"

mkdir -p "$(dirname "$OUT")" "$(dirname "$LOG_PREFIX")"

TMP_DIR="${OUT}.parts"
ASSEMBLED="${OUT}.assembled"
mkdir -p "$TMP_DIR"

chunk=$(( (EXPECTED_SIZE + PARTS - 1) / PARTS ))

download_part() {
  local idx="$1"
  local start=$(( idx * chunk ))
  local end=$(( start + chunk - 1 ))
  local part="$TMP_DIR/part_${idx}"
  local expected

  if [ "$start" -ge "$EXPECTED_SIZE" ]; then
    return 0
  fi

  if [ "$end" -ge "$EXPECTED_SIZE" ]; then
    end=$(( EXPECTED_SIZE - 1 ))
  fi
  expected=$(( end - start + 1 ))

  if [ -f "$part" ] && [ "$(stat -c '%s' "$part")" -eq "$expected" ]; then
    echo "part $idx already complete: $part"
    return 0
  fi

  rm -f "$part"
  echo "downloading part $idx bytes $start-$end"
  curl -fL \
    --retry 8 \
    --retry-delay 5 \
    --connect-timeout 30 \
    --range "$start-$end" \
    --output "$part" \
    "$URL" \
    > "${LOG_PREFIX}_${idx}.log" 2>&1

  actual="$(stat -c '%s' "$part")"
  if [ "$actual" -ne "$expected" ]; then
    echo "part $idx size mismatch: expected $expected, got $actual" >&2
    return 1
  fi
}

pids=""
for idx in $(seq 0 $(( PARTS - 1 ))); do
  download_part "$idx" &
  pids="$pids $!"
done

for pid in $pids; do
  wait "$pid"
done

rm -f "$ASSEMBLED"
for idx in $(seq 0 $(( PARTS - 1 ))); do
  part="$TMP_DIR/part_${idx}"
  if [ -f "$part" ]; then
    cat "$part" >> "$ASSEMBLED"
  fi
done

actual_size="$(stat -c '%s' "$ASSEMBLED")"
if [ "$actual_size" -ne "$EXPECTED_SIZE" ]; then
  echo "assembled size mismatch: expected $EXPECTED_SIZE, got $actual_size" >&2
  exit 1
fi

mv "$ASSEMBLED" "$OUT"
echo "download complete: $OUT"
sha256sum "$OUT"
