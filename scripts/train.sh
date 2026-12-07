#!/usr/bin/env bash
# Training recipe for the Haique 27 quadrotor.
# Run on the GPU host, from the Isaac Lab checkout:
#   cd /root/autodl-tmp/IsaacLab
#   bash /root/autodl-tmp/Haique27_RL/scripts/train.sh baseline
set -euo pipefail

STAGE="${1:-baseline}"
TASK="Haique27-Quadrotor-Hover-v0"

run() {
  uv run --no-sync isaaclab train --rl_library rsl_rl \
    --task "$TASK" --viz none
}

case "$STAGE" in
  smoke)
    # 20 iterations, catches scene/obs/reward bugs before spending GPU hours
    HAIQUE_NUM_ENVS=64 HAIQUE_MAX_ITERS=20 HAIQUE_EXP=haique27_smoke run
    ;;

  baseline)
    # no wind, no DR: first policy that can hover
    HAIQUE_NUM_ENVS=4096 HAIQUE_MAX_ITERS=1500 HAIQUE_EXP=haique27_baseline \
      HAIQUE_DR=0 HAIQUE_DELAY=0 HAIQUE_WIND=0 run
    ;;

  dr)
    # mass + thrust coefficient + inertia + action delay
    HAIQUE_NUM_ENVS=4096 HAIQUE_MAX_ITERS=2000 HAIQUE_EXP=haique27_dr \
      HAIQUE_DR=1 HAIQUE_DELAY=1 HAIQUE_WIND=0 run
    ;;

  wind)
    # DR + OU wind + observation noise + estimator latency
    HAIQUE_NUM_ENVS=4096 HAIQUE_MAX_ITERS=2000 HAIQUE_EXP=haique27_dr_wind \
      HAIQUE_DR=1 HAIQUE_DELAY=1 HAIQUE_WIND=1 HAIQUE_NOISE=1 HAIQUE_SENSOR_DELAY=1 run
    ;;

  waypoint)
    # random waypoints within 1 m radius, DR + wind + noise + latency
    HAIQUE_NUM_ENVS=4096 HAIQUE_MAX_ITERS=2000 HAIQUE_EXP=haique27_waypoint \
      HAIQUE_WAYPOINT=1.0 HAIQUE_DR=1 HAIQUE_DELAY=1 HAIQUE_WIND=1 HAIQUE_NOISE=1 \
      HAIQUE_SENSOR_DELAY=1 run
    ;;

  *)
    echo "usage: $0 {smoke|baseline|dr|wind|waypoint}"
    exit 1
    ;;
esac
