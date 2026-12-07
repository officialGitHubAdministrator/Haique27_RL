#!/usr/bin/env bash
# Observation-dimension ablation for the pure-policy quadrotor.
# Run on the cloud from the Isaac Lab directory:
#   ISAACLAB_DIR=/root/autodl-tmp/IsaacLab bash scripts/run_obs_ablation.sh
#
# Each config is trained from scratch with the same PPO/reward/env count/iters.
# Three seeds are used for statistical comparison.

set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
cd "$ISAACLAB_DIR"

NUM_ENVS="${HAIQUE_NUM_ENVS:-3072}"
ITERS="${HAIQUE_MAX_ITERS:-3000}"
TASK="Haique27-Quadrotor-Hover-v0"

run_one () {
  local name="$1" hist="$2" integ="$3" vel="$4" omega="$5" seed="$6"
  echo "=== ${name} seed=${seed} H=${hist} I=${integ} V=${vel} O=${omega} $(date) ==="
  env \
    HAIQUE_HISTORY_LEN="$hist" \
    HAIQUE_OBS_INTEGRAL="$integ" \
    HAIQUE_OBS_VEL="$vel" \
    HAIQUE_OBS_OMEGA="$omega" \
    HAIQUE_WAYPOINT=1.0 \
    HAIQUE_DR=0 \
    HAIQUE_DELAY=0 \
    HAIQUE_DR_RAMP=0 \
    HAIQUE_WIND=0 \
    HAIQUE_NOISE=0 \
    HAIQUE_NUM_ENVS="$NUM_ENVS" \
    HAIQUE_MAX_ITERS="$ITERS" \
    HAIQUE_EXP="abl_${name}_s${seed}" \
    HAIQUE_NOISE_STD=0.20 \
    uv run --no-sync isaaclab train --rl_library rsl_rl \
      --task "$TASK" \
      --seed "$seed"
}

for seed in 0 1 2; do
  # per-frame: e(3), [I(3)], R(9), [omega(3)], [v(3)], u(4)
  run_one "25_h1"   1  1 1 1 "$seed"   # current 25-D single frame
  run_one "22_h1"   1  0 1 1 "$seed"   # no integral
  run_one "16_h10" 10  0 0 0 "$seed"   # paper-style minimal + history
  run_one "22_h10" 10  0 1 1 "$seed"   # no integral + history
  run_one "25_h5"   5  1 1 1 "$seed"   # compact history compromise
  run_one "25_h10" 10  1 1 1 "$seed"   # current + full history
done

echo "=== ablation training done $(date) ==="
