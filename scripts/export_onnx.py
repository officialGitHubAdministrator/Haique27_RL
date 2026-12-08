#!/usr/bin/env python3
"""Export self-contained single-file ONNX policy and verify PyTorch vs ONNX Runtime parity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from haique27_rl.envs.config import HierarchicalConfig
from haique27_rl.models.onnx_export import export_and_verify_onnx


def main() -> None:
    p = argparse.ArgumentParser(description="Export single-file Haique27 RL policy (.onnx) and verify parity")
    p.add_argument("--checkpoint", type=str, default="logs/train_hierarchical_agile/model_final.pt")
    p.add_argument("--output", type=str, default="logs/train_hierarchical_agile/policy.onnx")
    p.add_argument("--action_history", type=int, default=2, choices=(0, 2))
    p.add_argument("--verify", action="store_true", help="Always verified; kept for CLI compatibility")
    args = p.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = _ROOT / ckpt
    out = Path(args.output)
    if not out.is_absolute():
        out = _ROOT / out

    h_cfg = HierarchicalConfig.for_stage(3, action_history=args.action_history)
    rep = export_and_verify_onnx(ckpt, h_cfg, out)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not rep["parity_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
