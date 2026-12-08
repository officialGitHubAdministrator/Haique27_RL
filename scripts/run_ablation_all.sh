#!/usr/bin/env bash
# One-shot ablation runner for the Haique27 quadrotor.
#
# Runs 13 observation configurations x 3 curriculum stages in one process.
# It is safe to stop and restart: completed stages are skipped via marker files.
#
# Usage (foreground):
#   ISAACLAB_DIR=/root/autodl-tmp/IsaacLab \
#     bash scripts/run_ablation_all.sh
#
# Usually start it through:
#   bash scripts/start_ablation.sh
#
# Useful overrides:
#   SEED=0                 random seed (default 0)
#   NUM_ENVS=3072          parallel envs
#   SKIP_DONE=1            skip stages whose marker exists (default 1)
#   FAIL_FAST=0            keep going after a failed run (default 0)
#   STAGE1_ITERS=800 STAGE2_ITERS=1200 STAGE3_ITERS=2000
#   SAVE_INTERVAL=200      checkpoint interval (default 200 for strict runs)

set -uo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if [ -z "${ISAACLAB_DIR:-}" ]; then
  for d in /root/autodl-tmp/IsaacLab "$HOME/IsaacLab"; do
    if [ -d "$d" ]; then ISAACLAB_DIR="$d"; break; fi
  done
fi
if [ -z "${ISAACLAB_DIR:-}" ] || [ ! -d "$ISAACLAB_DIR" ]; then
  echo "ERROR: IsaacLab directory not found. Set ISAACLAB_DIR=/path/to/IsaacLab" >&2
  exit 2
fi

NUM_ENVS="${NUM_ENVS:-3072}"
SEED="${SEED:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
FAIL_FAST="${FAIL_FAST:-0}"
STAGE1_ITERS="${STAGE1_ITERS:-800}"
STAGE2_ITERS="${STAGE2_ITERS:-1200}"
STAGE3_ITERS="${STAGE3_ITERS:-2000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-200}"
TASK="Haique27-Quadrotor-Hover-v0"

LOG_DIR="$PROJECT_DIR/logs/ablation"
RUN_LOG_DIR="$LOG_DIR/runs"
DONE_DIR="$LOG_DIR/done"
mkdir -p "$RUN_LOG_DIR" "$DONE_DIR"

cd "$ISAACLAB_DIR"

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

latest_ckpt () {
  local exp_dir="$1"
  ls -t "$exp_dir"/*/model_*.pt 2>/dev/null | head -1 || true
}

run_stage () {
  local name="$1" H="$2" I="$3" V="$4" O="$5"
  local sid="$6" iters="$7" wp="$8" init_xy="$9" init_z="${10}"
  local dr="${11}" delay="${12}" noise="${13}" sensor_delay="${14}" ramp="${15}"
  local ckpt="${16}"

  local exp="abl_${name}_s${SEED}_stage${sid}"
  local done_file="$DONE_DIR/${name}_s${SEED}_stage${sid}.done"
  local stage_log="$RUN_LOG_DIR/${exp}.log"
  local exp_dir="$ISAACLAB_DIR/logs/rsl_rl/$exp"

  # Skip a stage only when both its marker and its checkpoint exist.
  if [ "$SKIP_DONE" = "1" ] && [ -f "$done_file" ] && [ -n "$(latest_ckpt "$exp_dir")" ]; then
    echo "[SKIP] $exp"
    return 0
  fi

  if [ "$sid" -gt 1 ] && { [ -z "$ckpt" ] || [ ! -f "$ckpt" ]; }; then
    echo "[ERROR] $exp: missing checkpoint from previous stage: '$ckpt'" >&2
    return 1
  fi

  local -a args=(--task "$TASK" --seed "$SEED")
  if [ -n "$ckpt" ]; then
    args+=(--checkpoint "$ckpt")
  fi

  echo "[RUN ] $exp  H=$H I=$I V=$V O=$O  wp=$wp  iters=$iters  DR=$dr delay=$delay noise=$noise sensor_delay=$sensor_delay  $(date '+%F %T')"
  echo "       log: $stage_log"

  # Use env only for this child process; no leakage between stages.
  if ! env \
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
      HAIQUE_SENSOR_DELAY="$sensor_delay" \
      HAIQUE_DR_RAMP="$ramp" \
      HAIQUE_WIND=0 \
      HAIQUE_NUM_ENVS="$NUM_ENVS" \
      HAIQUE_MAX_ITERS="$iters" \
      HAIQUE_SAVE_INTERVAL="$SAVE_INTERVAL" \
      HAIQUE_EXP="$exp" \
      HAIQUE_NOISE_STD=0.22 \
      HEADLESS=1 \
      PYTHONUNBUFFERED=1 \
      uv run --no-sync isaaclab train --rl_library rsl_rl "${args[@]}" \
      > "$stage_log" 2>&1
  then
    echo "[FAIL] $exp  (see $stage_log)" >&2
    tail -n 30 "$stage_log" >&2 || true
    return 1
  fi

  if [ -z "$(latest_ckpt "$exp_dir")" ]; then
    echo "[FAIL] $exp: training exited 0 but no model_*.pt found" >&2
    return 1
  fi

  touch "$done_file"
  echo "[DONE] $exp  $(date '+%F %T')"
  return 0
}

echo "============================================================"
echo " Haique27 observation ablation"
echo " project : $PROJECT_DIR"
echo " isaaclab: $ISAACLAB_DIR"
echo " envs    : $NUM_ENVS"
echo " seed    : $SEED"
echo " stages  : $STAGE1_ITERS / $STAGE2_ITERS / $STAGE3_ITERS iters"
echo " start   : $(date '+%F %T')"
echo "============================================================"

FAILED=0
for cfg in "${CONFIGS[@]}"; do
  read -r name H I V O <<< "$cfg"

  # Stage 1: easy hover, no disturbance.
  if ! run_stage "$name" "$H" "$I" "$V" "$O" 1 "$STAGE1_ITERS" \
      0.0 0.10 0.03 0 0 0 0 0 ""; then
    FAILED=$((FAILED + 1))
    [ "$FAIL_FAST" = "1" ] && break
    continue
  fi
  ck1=$(latest_ckpt "$ISAACLAB_DIR/logs/rsl_rl/abl_${name}_s${SEED}_stage1")

  # Stage 2: point-to-point, radius 0.5 m.
  if ! run_stage "$name" "$H" "$I" "$V" "$O" 2 "$STAGE2_ITERS" \
      0.5 0.20 0.05 0 0 0 0 0 "$ck1"; then
    FAILED=$((FAILED + 1))
    [ "$FAIL_FAST" = "1" ] && break
    continue
  fi
  ck2=$(latest_ckpt "$ISAACLAB_DIR/logs/rsl_rl/abl_${name}_s${SEED}_stage2")

  # Stage 3: radius 1.0 m + four-DR + action delay + observation noise/delay.
  if ! run_stage "$name" "$H" "$I" "$V" "$O" 3 "$STAGE3_ITERS" \
      1.0 0.30 0.10 1 1 1 1 10000000 "$ck2"; then
    FAILED=$((FAILED + 1))
    [ "$FAIL_FAST" = "1" ] && break
    continue
  fi
done

echo "============================================================"
echo " finished: $(date '+%F %T')"
echo " failed runs: $FAILED"
echo " done markers: $(find "$DONE_DIR" -name '*.done' | wc -l) / $(( ${#CONFIGS[@]} * 3 ))"
echo "============================================================"

if [ "$FAILED" -gt 0 ]; then
  exit 1
fi
