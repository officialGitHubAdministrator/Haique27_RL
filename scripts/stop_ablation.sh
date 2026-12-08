#!/usr/bin/env bash
# Stop the background ablation driver started by start_ablation.sh.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PID_FILE="$PROJECT_DIR/logs/ablation/driver.pid"

if [ ! -f "$PID_FILE" ]; then
  echo "No pid file: $PID_FILE"
  exit 0
fi

pid="$(cat "$PID_FILE" 2>/dev/null || true)"
if [ -z "${pid:-}" ]; then
  echo "Empty pid file."
  rm -f "$PID_FILE"
  exit 0
fi

if kill -0 "$pid" 2>/dev/null; then
  # Kill the driver and any direct child (uv/python training process).
  pkill -TERM -P "$pid" 2>/dev/null || true
  kill -TERM "$pid" 2>/dev/null || true
  sleep 2
  pkill -KILL -P "$pid" 2>/dev/null || true
  kill -KILL "$pid" 2>/dev/null || true
  echo "Stopped pid $pid"
else
  echo "Process $pid is not running."
fi
rm -f "$PID_FILE"
