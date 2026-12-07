#!/usr/bin/env bash
# One-command starter: launches the full ablation in the background with nohup.
#
# Usage on the cloud:
#   bash scripts/start_ablation.sh
#
# Optional overrides:
#   ISAACLAB_DIR=/root/autodl-tmp/IsaacLab
#   SEED=0
#   NUM_ENVS=3072
#   STAGE1_ITERS=800 STAGE2_ITERS=1200 STAGE3_ITERS=2000
#   SAVE_INTERVAL=200
#
# Follow progress:
#   tail -f logs/ablation/driver_*.log
#
# Stop:
#   bash scripts/stop_ablation.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if [ -z "${ISAACLAB_DIR:-}" ]; then
  for d in /root/autodl-tmp/IsaacLab "$HOME/IsaacLab"; do
    if [ -d "$d" ]; then ISAACLAB_DIR="$d"; break; fi
  done
fi
if [ -z "${ISAACLAB_DIR:-}" ] || [ ! -d "$ISAACLAB_DIR" ]; then
  echo "ERROR: IsaacLab not found. Set ISAACLAB_DIR=/path/to/IsaacLab" >&2
  exit 2
fi

LOG_DIR="$PROJECT_DIR/logs/ablation"
mkdir -p "$LOG_DIR"
PID_FILE="$LOG_DIR/driver.pid"

if [ -f "$PID_FILE" ]; then
  old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "${old_pid:-}" ] && kill -0 "$old_pid" 2>/dev/null; then
    echo "An ablation driver is already running (pid=$old_pid)."
    echo "Stop it first: bash $PROJECT_DIR/scripts/stop_ablation.sh"
    exit 1
  fi
fi

TS="$(date '+%Y%m%d_%H%M%S')"
DRIVER_LOG="$LOG_DIR/driver_${TS}.log"

echo "Starting ablation in background..."
echo "  project : $PROJECT_DIR"
echo "  isaaclab: $ISAACLAB_DIR"
echo "  log     : $DRIVER_LOG"

nohup env \
  PROJECT_DIR="$PROJECT_DIR" \
  ISAACLAB_DIR="$ISAACLAB_DIR" \
  SEED="${SEED:-0}" \
  NUM_ENVS="${NUM_ENVS:-3072}" \
  STAGE1_ITERS="${STAGE1_ITERS:-800}" \
  STAGE2_ITERS="${STAGE2_ITERS:-1200}" \
  STAGE3_ITERS="${STAGE3_ITERS:-2000}" \
  SAVE_INTERVAL="${SAVE_INTERVAL:-200}" \
  SKIP_DONE="${SKIP_DONE:-1}" \
  FAIL_FAST="${FAIL_FAST:-0}" \
  bash "$PROJECT_DIR/scripts/run_ablation_all.sh" \
  > "$DRIVER_LOG" 2>&1 &

pid=$!
echo "$pid" > "$PID_FILE"

echo "  pid     : $pid"
echo "  pid file: $PID_FILE"
echo
echo "Follow progress:"
echo "  tail -f $DRIVER_LOG"
echo
echo "Stop:"
echo "  bash $PROJECT_DIR/scripts/stop_ablation.sh"
