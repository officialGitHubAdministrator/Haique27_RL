#!/usr/bin/env bash
# Export a trained RSL-RL checkpoint + its config snapshots for teammates.
#
# Usage (run inside the IsaacLab directory or set ISAACLAB_DIR):
#   bash scripts/export_model.sh v2_G0_gru64_s0_stage3
#
# Produces: <project>/exports/<exp>.tar.gz containing
#   model_*.pt, params/agent.yaml, params/env.yaml

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ISAACLAB_DIR="${ISAACLAB_DIR:-/root/autodl-tmp/IsaacLab}"
EXP="${1:?usage: export_model.sh <experiment_name>}"

RUN_DIR="$(ls -td "$ISAACLAB_DIR"/logs/rsl_rl/"$EXP"/*/ | head -1)"
[ -n "$RUN_DIR" ] || { echo "no run dir for $EXP"; exit 1; }

MODEL="$(ls -t "$RUN_DIR"model_*.pt | head -1)"
[ -n "$MODEL" ] || { echo "no checkpoint in $RUN_DIR"; exit 1; }

OUT="$PROJECT_DIR/exports/$EXP"
mkdir -p "$OUT"
cp "$MODEL" "$OUT/model.pt"
cp "$RUN_DIR"params/agent.yaml "$OUT/agent.yaml" 2>/dev/null || true
cp "$RUN_DIR"params/env.yaml "$OUT/env.yaml" 2>/dev/null || true

tar czf "$PROJECT_DIR/exports/${EXP}.tar.gz" -C "$PROJECT_DIR/exports" "$EXP"
echo "exported: $PROJECT_DIR/exports/${EXP}.tar.gz"
ls -lh "$PROJECT_DIR/exports/${EXP}.tar.gz"
