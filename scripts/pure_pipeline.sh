#!/usr/bin/env bash
set -u
cd /root/autodl-tmp/IsaacLab

export HEADLESS=1
export HAIQUE_NUM_ENVS=3072

OUT=/root/autodl-tmp/pure_run
mkdir -p "$OUT/final"
exec > >(tee -a "$OUT/pipeline.log") 2>&1

CFG=/root/autodl-tmp/Haique27_RL/src/haique27_rl/envs/quadrotor_env_cfg.py

if ! grep -q "observation_space = 25" "$CFG"; then
  echo "!! not pure-policy code: observation_space != 25. abort."
  exit 1
fi
if ! grep -q "enable_altitude_trim: bool = False" "$CFG"; then
  echo "!! altitude trim still enabled. abort."
  exit 1
fi
if ! grep -q "enable_pos_hold: bool = False" "$CFG"; then
  echo "!! position hold still enabled. abort."
  exit 1
fi

launch() {
  name=$1; iters=$2; noise=$3; ckpt=$4; shift 4
  args=(--task Haique27-Quadrotor-Hover-v0)
  [ -n "$ckpt" ] && args+=(--checkpoint "$ckpt")
  echo "=== $name start $(date) iters=$iters noise=$noise ckpt=${ckpt:-none} ==="
  env "$@" \
    HAIQUE_NOISE_STD="$noise" \
    HAIQUE_MAX_ITERS="$iters" \
    HAIQUE_EXP="$name" \
    uv run --no-sync isaaclab train --rl_library rsl_rl "${args[@]}" \
    || echo "!!! $name failed $(date)"
  echo "=== $name end $(date) ==="
}

# A: pure baseline
launch baseline_pure 6000 0.30 "" \
  HAIQUE_DR=0 HAIQUE_DELAY=0 HAIQUE_WIND=0 HAIQUE_NOISE=0 HAIQUE_SENSOR_DELAY=0
BASE=$(ls -t logs/rsl_rl/baseline_pure/*/model_*.pt 2>/dev/null | head -1)
echo "baseline checkpoint: ${BASE:-none}"

# B: pure policy + four DR
launch dr_pure 6000 0.25 "$BASE" \
  HAIQUE_DR=1 HAIQUE_DELAY=1 HAIQUE_DR_RAMP=10000000 \
  HAIQUE_WIND=0 HAIQUE_NOISE=0 HAIQUE_SENSOR_DELAY=0
DR=$(ls -t logs/rsl_rl/dr_pure/*/model_*.pt 2>/dev/null | head -1)
echo "dr checkpoint: ${DR:-none}"

# C: pure policy + waypoint + DR
launch wp_pure 6000 0.20 "$DR" \
  HAIQUE_DR=1 HAIQUE_DELAY=1 HAIQUE_DR_RAMP=0 \
  HAIQUE_WAYPOINT=1.0 \
  HAIQUE_WIND=0 HAIQUE_NOISE=0 HAIQUE_SENSOR_DELAY=0
WP=$(ls -t logs/rsl_rl/wp_pure/*/model_*.pt 2>/dev/null | head -1)
echo "waypoint checkpoint: ${WP:-none}"

for pair in "baseline_pure:$BASE" "dr_pure:$DR" "wp_pure:$WP"; do
  name=${pair%%:*}
  ck=${pair#*:}
  [ -n "$ck" ] && cp "$ck" "$OUT/final/${name}.pt"
done

eval_trace() {
  name=$1; ck=$2; waypoint=$3
  [ -z "$ck" ] && return
  echo "=== eval $name start $(date) ==="
  env HAIQUE_TRACE=1 HAIQUE_NUM_ENVS=16 HAIQUE_MAX_ITERS=20 \
      HAIQUE_EXP="eval_${name}" \
      HAIQUE_WAYPOINT="$waypoint" \
      HAIQUE_DR=1 HAIQUE_DELAY=1 HAIQUE_DR_RAMP=0 \
      HAIQUE_WIND=0 HAIQUE_NOISE=0 \
      uv run --no-sync isaaclab train --rl_library rsl_rl \
      --task Haique27-Quadrotor-Hover-v0 --checkpoint "$ck" \
      > "$OUT/eval_${name}.log" 2>&1 || true
  echo "=== eval $name end $(date) ==="
}

eval_trace baseline_pure "$BASE" 0
eval_trace dr_pure "$DR" 0
eval_trace wp_pure "$WP" 1.0

{
  echo "=== summary $(date) ==="
  for d in baseline_pure dr_pure wp_pure; do
    echo "--- $d"
    ls -lh logs/rsl_rl/$d/*/model_*.pt 2>/dev/null | tail -3
  done
  nvidia-smi
  df -h /root/autodl-tmp
} > "$OUT/summary.txt"

tar czf "$OUT/pure_models.tar.gz" -C "$OUT" final
echo "=== all done $(date) ==="
