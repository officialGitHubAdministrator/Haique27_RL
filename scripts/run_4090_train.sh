#!/usr/bin/env bash
# Portable cloud RTX 4090 (24 GB VRAM) full-scale Sim2Real training -> eval -> ONNX opset 16 pipeline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Discover Python interpreter: ISAACLAB_PYTHON > ISAACLAB_DIR/.venv > ../IsaacLab/.venv > python3
if [[ -n "${ISAACLAB_PYTHON:-}" ]]; then
    PYTHON_BIN="${ISAACLAB_PYTHON}"
elif [[ -n "${ISAACLAB_DIR:-}" && -x "${ISAACLAB_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ISAACLAB_DIR}/.venv/bin/python"
elif [[ -x "${REPO_ROOT}/../IsaacLab/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/../IsaacLab/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/configs/env/rtx4090_full.yaml}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERATIONS="${MAX_ITERATIONS:-2000}"
EVAL_ENVS="${EVAL_ENVS:-64}"
SEED="${SEED:-42}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/logs/rtx4090_full_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${RUN_DIR}"

echo "[run_4090_train] Python: ${PYTHON_BIN}"
echo "[run_4090_train] Config: ${CONFIG_PATH} (num_envs=${NUM_ENVS}, max_iterations=${MAX_ITERATIONS})"
echo "[run_4090_train] Output: ${RUN_DIR}"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/train.py" \
    --config "${CONFIG_PATH}" \
    --mode full \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${MAX_ITERATIONS}" \
    --seed "${SEED}" \
    --log_dir "${RUN_DIR}" \
    "$@"

LATEST_CKPT="$(find "${RUN_DIR}" -maxdepth 2 -type f -name 'model_*.pt' | sort -V | tail -n 1)"
if [[ -z "${LATEST_CKPT}" ]]; then
    LATEST_CKPT="$(find "${RUN_DIR}" -type f -name '*.pt' | sort -V | tail -n 1)"
fi
if [[ -z "${LATEST_CKPT}" ]]; then
    echo "[run_4090_train] Error: no checkpoint produced under ${RUN_DIR}" >&2
    exit 1
fi

echo "[run_4090_train] Evaluating checkpoint: ${LATEST_CKPT}"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval.py" \
    --checkpoint "${LATEST_CKPT}" \
    --config "${CONFIG_PATH}" \
    --mode full \
    --headless \
    --num_envs "${EVAL_ENVS}" \
    --seed "${SEED}" \
    --output_dir "${RUN_DIR}/eval"

ONNX_OUT="${RUN_DIR}/quadrotor_policy.onnx"
echo "[run_4090_train] Exporting ONNX opset 16: ${ONNX_OUT}"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/export_onnx.py" \
    --checkpoint "${LATEST_CKPT}" \
    --config "${CONFIG_PATH}" \
    --output "${ONNX_OUT}" \
    --verify

echo "[run_4090_train] Pipeline complete: ${RUN_DIR}"
