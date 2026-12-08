#!/usr/bin/env bash
# V2 observation ablation: body-frame 19-D base (no integral) + memory/history.
#
# Phase 1 configs (single seed or SEEDS="0 1 2"):
#   P0  body19    : e_b, d_feat, g_b, [cos dpsi, sin dpsi], omega_b, v_b, u_cmd_prev
#   P1  body_r9   : g_b+dpsi replaced by R(9)
#   P2  body_q    : g_b+dpsi replaced by quaternion(4)
#   P3  body_noyaw: drop cos/sin dpsi (3-DoF)
#   P4  body_nod  : drop d_feat
#   P5  body_nov  : drop v_b
#   P6  body_leak : u_prev = executed action (leak control)
#   P7  world     : e_w + R(9) + omega_b + v_w + u_cmd (world frame control)
#   M1  H5        : P0 with 5-frame history
#   M2  H10       : P0 with 10-frame history
#
# Usage:
#   ISAACLAB_DIR=/root/autodl-tmp/IsaacLab \
#   SEEDS="0 1 2" bash scripts/run_ablation_v2.sh

set -uo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ISAACLAB_DIR="${ISAACLAB_DIR:-/root/autodl-tmp/IsaacLab}"
cd "$ISAACLAB_DIR"

NUM_ENVS="${NUM_ENVS:-3072}"
SEEDS="${SEEDS:-0}"
STAGE1_ITERS="${STAGE1_ITERS:-800}"
STAGE2_ITERS="${STAGE2_ITERS:-1200}"
STAGE3_ITERS="${STAGE3_ITERS:-2000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-200}"
TASK="Haique27-Quadrotor-Hover-v0"

# name  BODY DFEAT GRAV YAW QUAT VEL OMEGA INTEGRAL LEAK HIST YT  RNN  RNNHID RNLAYERS
CONFIGS=(
  "P0_body19    1 1 1 1 0 1 1 0 0 1 0.5 0 64 1"
  "P1_body_r9   1 1 0 0 0 1 1 0 0 1 0.5 0 64 1"
  "P2_body_q    1 1 0 0 1 1 1 0 0 1 0.5 0 64 1"
  "P3_body_noyaw 1 1 1 0 0 1 1 0 0 1 0.0 0 64 1"
  "P4_body_nod  1 0 1 1 0 1 1 0 0 1 0.5 0 64 1"
  "P5_body_nov  1 1 1 1 0 0 1 0 0 1 0.5 0 64 1"
  "P6_body_leak 1 1 1 1 0 1 1 0 1 1 0.5 0 64 1"
  "P7_world     0 1 0 0 0 1 1 0 0 1 0.5 0 64 1"
  "M1_h5        1 1 1 1 0 1 1 0 0 5 0.5 0 64 1"
  "M2_h10       1 1 1 1 0 1 1 0 0 10 0.5 0 64 1"
  "G0_gru64     1 1 1 1 0 1 1 0 0 1 0.5 1 64 1"
  "G1_gru128    1 1 1 1 0 1 1 0 0 1 0.5 1 128 1"
)

latest_ckpt () {
  ls -t "$ISAACLAB_DIR/logs/rsl_rl/$1"/*/model_*.pt 2>/dev/null | head -1 || true
}

run_stage () {
  local name="$1" B="$2" D="$3" G="$4" Y="$5" Q="$6" V="$7" O="$8" I="$9" L="${10}" H="${11}" YT="${12}" RN="${13}" RH="${14}" RL="${15}"
  local sid="${16}" iters="${17}" wp="${18}" init_xy="${19}" init_z="${20}" dr="${21}" delay="${22}" noise="${23}" ckpt="${24}"
  local exp="v2_${name}_s${SEED}_stage${sid}"
  local args=(--task "$TASK" --seed "$SEED")
  [ -n "$ckpt" ] && args+=(--checkpoint "$ckpt")

  echo "=== ${exp} H=${H} body=${B} dfeat=${D} grav_yaw=${G} yaw=${Y} quat=${Q} vel=${V} omega=${O} leak=${L} yaw_track=${YT} rnn=${RN} rnn_hid=${RH} wp=${wp} init_xy=${init_xy} DR=${dr} $(date) ==="

  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY] skip: uv run --no-sync isaaclab train ${args[*]}"
    return 0
  fi
  env \
    HAIQUE_HISTORY_LEN="$H" \
    HAIQUE_OBS_BODY="$B" \
    HAIQUE_OBS_DFEAT="$D" \
    HAIQUE_OBS_GRAV_YAW="$G" \
    HAIQUE_OBS_YAW="$Y" \
    HAIQUE_OBS_QUAT="$Q" \
    HAIQUE_OBS_VEL="$V" \
    HAIQUE_OBS_OMEGA="$O" \
    HAIQUE_OBS_INTEGRAL="$I" \
    HAIQUE_OBS_LEAK="$L" \
    HAIQUE_YAW_TRACK="$YT" \
    HAIQUE_POLICY_RNN="$RN" \
    HAIQUE_RNN_HIDDEN="$RH" \
    HAIQUE_RNN_LAYERS="$RL" \
    HAIQUE_WAYPOINT="$wp" \
    HAIQUE_INIT_XY="$init_xy" \
    HAIQUE_INIT_Z="$init_z" \
    HAIQUE_YAW_TO_TARGET=1 \
    HAIQUE_DR="$dr" \
    HAIQUE_DELAY="$delay" \
    HAIQUE_NOISE="$noise" \
    HAIQUE_DR_RAMP="${DR_RAMP:-10000000}" \
    HAIQUE_WIND=0 \
    HAIQUE_NUM_ENVS="$NUM_ENVS" \
    HAIQUE_MAX_ITERS="$iters" \
    HAIQUE_SAVE_INTERVAL="$SAVE_INTERVAL" \
    HAIQUE_EXP="$exp" \
    HAIQUE_NOISE_STD=0.22 \
    HEADLESS=1 \
    PYTHONUNBUFFERED=1 \
    uv run --no-sync isaaclab train --rl_library rsl_rl "${args[@]}" \
    > "$PROJECT_DIR/logs/ablation/runs/${exp}.log" 2>&1 \
    && latest_ckpt "$exp" >/dev/null \
    || { echo "[FAIL] $exp"; tail -n 30 "$PROJECT_DIR/logs/ablation/runs/${exp}.log" || true; return 1; }
  echo "[DONE] $exp"
}

mkdir -p "$PROJECT_DIR/logs/ablation/runs"

for SEED in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    read -r name B D G Y Q V O I L H YT RN RH RL <<< "$cfg"

    run_stage "$name" "$B" "$D" "$G" "$Y" "$Q" "$V" "$O" "$I" "$L" "$H" "$YT" "$RN" "$RH" "$RL" \
      1 "$STAGE1_ITERS" 0.0 0.10 0.03 0 0 0 "" \
      || continue
    ck=$(latest_ckpt "v2_${name}_s${SEED}_stage1")

    run_stage "$name" "$B" "$D" "$G" "$Y" "$Q" "$V" "$O" "$I" "$L" "$H" "$YT" "$RN" "$RH" "$RL" \
      2 "$STAGE2_ITERS" 0.5 0.20 0.05 0 0 0 "$ck" \
      || continue
    ck=$(latest_ckpt "v2_${name}_s${SEED}_stage2")

    run_stage "$name" "$B" "$D" "$G" "$Y" "$Q" "$V" "$O" "$I" "$L" "$H" "$YT" "$RN" "$RH" "$RL" \
      3 "$STAGE3_ITERS" 1.0 0.30 0.10 1 1 1 "$ck" \
      || continue
  done
done

echo "=== v2 ablation done $(date) ==="
