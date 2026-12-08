#!/usr/bin/env bash
# One-seed v2 ablation: run all 10 configs (P0-P7 + M1/M2) automatically.
#
# Usage on the cloud:
#   tmux new -s ablation
#   bash scripts/run_ablation_v2_1seed.sh
#
# Overrides: NUM_ENVS, STAGE1_ITERS, STAGE2_ITERS, STAGE3_ITERS, SAVE_INTERVAL

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-/root/autodl-tmp/IsaacLab}"

export SEED=0
export NUM_ENVS="${NUM_ENVS:-3072}"
export STAGE1_ITERS="${STAGE1_ITERS:-800}"
export STAGE2_ITERS="${STAGE2_ITERS:-1200}"
export STAGE3_ITERS="${STAGE3_ITERS:-2000}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-200}"

mkdir -p "$PROJECT_DIR/logs/ablation/runs"
TS="$(date '+%Y%m%d_%H%M%S')"
LOG="$PROJECT_DIR/logs/ablation/v2_1seed_${TS}.log"

echo "=== v2 one-seed ablation ==="
echo "  project : $PROJECT_DIR"
echo "  isaaclab: $ISAACLAB_DIR"
echo "  envs    : $NUM_ENVS"
echo "  stages  : $STAGE1_ITERS / $STAGE2_ITERS / $STAGE3_ITERS"
echo "  log     : $LOG"

ISAACLAB_DIR="$ISAACLAB_DIR" \
  bash "$PROJECT_DIR/scripts/run_ablation_v2.sh" 2>&1 | tee "$LOG"

echo
echo "=== summary: last Stage-3 metrics ==="
for name in P0_body19 P1_body_r9 P2_body_q P3_body_noyaw P4_body_nod \
            P5_body_nov P6_body_leak P7_world M1_h5 M2_h10 G0_gru64 G1_gru128; do
  f=$(ls "$PROJECT_DIR/logs/ablation/runs/v2_${name}_s0_stage3.log" 2>/dev/null || true)
  if [ -n "$f" ]; then
    fd=$(grep "Metrics/final_distance_to_goal" "$f" | tail -1 || true)
    rm=$(grep "Metrics/hover_rmse" "$f" | tail -1 || true)
    yr=$(grep "Metrics/yaw_rmse" "$f" | tail -1 || true)
    to=$(grep "Episode_Termination/timeout" "$f" | tail -1 || true)
    echo "$name | ${fd#*: } | ${rm#*: } | ${yr#*: } | ${to#*: }"
  else
    echo "$name | missing"
  fi
done
echo "=== done $(date) ==="
