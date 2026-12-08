#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-/home/fuker/drone_ws/IsaacLab}"
PY="${ISAACLAB_DIR}/.venv/bin/python"
LOG_DIR="${1:-logs/train_hierarchical_run}"

export OMNI_KIT_ACCEPT_EULA=yes
export PYTHONPATH="src:${PYTHONPATH:-}"

echo "=== 1/4 Stage 1 Baseline ==="
"$PY" scripts/train.py --config configs/env/baseline.yaml --headless --log_dir "$LOG_DIR"

echo "=== 2/4 Stage 2 DR + Disturbance ==="
"$PY" scripts/train.py --config configs/env/dr.yaml --init_checkpoint "${LOG_DIR}/stage1/model_final.pt" --headless --log_dir "$LOG_DIR"

echo "=== 3/4 Stage 3 Agile Waypoints + Trajectories ==="
"$PY" scripts/train.py --config configs/env/full.yaml --init_checkpoint "${LOG_DIR}/stage2/model_final.pt" --headless --log_dir "$LOG_DIR"

echo "=== 4/4 Evaluate (78 scenarios) & Export ONNX ==="
"$PY" scripts/eval.py --baseline --headless --output_dir "$LOG_DIR"
"$PY" scripts/eval.py --checkpoint "${LOG_DIR}/stage3/model_final.pt" --headless --output_dir "$LOG_DIR" --report
"$PY" scripts/export_onnx.py --checkpoint "${LOG_DIR}/stage3/model_final.pt" --output "${LOG_DIR}/deploy/policy.onnx" --verify
