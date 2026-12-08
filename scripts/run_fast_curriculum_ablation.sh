#!/usr/bin/env bash
# Fast 1-seed curriculum ablation (~6 h on a 4090).
#
# Stage 1: hover, small initial offset          250 iters
# Stage 2: point-to-point, radius 0.5 m         300 iters
# Stage 3: point-to-point, radius 1.0 m + DR    450 iters
# Total: 1000 iters/config, 13 configs = 13k iters.
#
# Usage:
#   ISAACLAB_DIR=/root/autodl-tmp/IsaacLab \
#     bash scripts/run_fast_curriculum_ablation.sh

set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
cd "$ISAACLAB_DIR"

NUM_ENVS="${HAIQUE_NUM_ENVS:-3072}"
SEED="${SEED:-0}"
TASK="Haique27-Quadrotor-Hover-v0"

# name  H  I  V  O
CONFIGS=(
  "16_h1   1  0 0 0"
  "19v_h1  1  0 1 0"
  "19o_h1  1  0 0 1"
  "19i_h1  1  1 0 0"
  "22vo_h1 1  0 1 1"
  "22vi_h1 1  1 1 0"
  "22oi_h1 1  1 0 1"
  "25_h1   1  1 1 1"
  "16_h10  10 0 0 0"
  "19v_h10 10 0 1 0"
  "19i_h10 10 1 0 0"
  "25_h10  10 1 1 1"
  "25_h5   5  1 1 1"
)

stage () {
  local name="$1" H="$2" I="$3" V="$4" O="$5"
  local stage_id="$6" iters="$7" wp="$8" init_xy="$9" init_z="${10}"
  local dr="${11}" delay="${12}" noise="${13}" ramp="${14}" ckpt="${15}"

  local exp="fast_${name}_s${SEED}_stage${stage_id}"
  local args=(--task "$TASK" --seed "$SEED")
  if [ -n "$ckpt" ]; then
    args+=(--checkpoint "$ckpt")
  fi

  echo "=== ${exp} iters=${iters} wp=${wp} init_xy=${init_xy} DR=${dr} delay=${delay} noise=${noise} $(date) ==="
  env \
    HAIQUE_HISTORY_LEN="$H" \
    HAIQUE_OBS_INTEGRAL="$I" \
    HAIQUE_OBS_VEL="$V" \
    HAIQUE_OBS_OMEGA="$O" \
    HAIQUE_WAYPOINT="$wp" \
    HAIQUE_INIT_XY="$init_xy" \
    HAIQUE_INIT_Z="$init_z" \
    HAIQUE_DR="$dr" \
    HAIQUE_DELAY="$delay" \
    HAIQUE_NOISE="$noise" \
    HAIQUE_DR_RAMP="$ramp" \
    HAIQUE_WIND=0 \
    HAIQUE_NUM_ENVS="$NUM_ENVS" \
    HAIQUE_MAX_ITERS="$iters" \
    HAIQUE_EXP="$exp" \
    HAIQUE_NOISE_STD=0.22 \
    uv run --no-sync isaaclab train --rl_library rsl_rl "${args[@]}"
}

for cfg in "${CONFIGS[@]}"; do
  read -r name H I V O <<< "$cfg"

  # Stage 1: easy hover, no disturbance
  stage "$name" "$H" "$I" "$V" "$O" 1 250 0.0 0.10 0.03 0 0 0 0 ""
  ck=$(ls -t "logs/rsl_rl/fast_${name}_s${SEED}_stage1"/*/model_*.pt | head -1)

  # Stage 2: larger point-to-point
  stage "$name" "$H" "$I" "$V" "$O" 2 300 0.5 0.20 0.05 0 0 0 0 "$ck"
  ck=$(ls -t "logs/rsl_rl/fast_${name}_s${SEED}_stage2"/*/model_*.pt | head -1)

  # Stage 3: full point + four-DR + action delay + observation noise
  stage "$name" "$H" "$I" "$V" "$O" 3 450 1.0 0.30 0.10 1 1 1 10000000 "$ck"
done

echo "=== fast ablation done $(date) ==="
