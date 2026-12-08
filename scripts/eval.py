#!/usr/bin/env python3
"""78-scenario deterministic evaluation & Markdown report generator (B1-B4 + F1-F5)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from haique27_rl.envs.config import HierarchicalConfig
from haique27_rl.utils.evaluator import evaluate_policy, generate_hierarchical_report


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Haique27 hierarchical RL policy or zero-residual baseline")
    p.add_argument("--checkpoint", type=str, default="logs/train_hierarchical_agile/model_final.pt")
    p.add_argument("--baseline", action="store_true", help="Evaluate zero-residual outer loop + 500 Hz FC PID baseline")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--clean", action="store_true", help="Disable EKF2 sensor noise")
    p.add_argument("--num_envs", type=int, default=32, help="Parallel eval batch size")
    p.add_argument("--output_dir", type=str, default="logs/eval_run")
    p.add_argument("--report", action="store_true", help="Generate report.md & figures from output_dir")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir

    h_cfg = HierarchicalConfig.from_yaml(args.config) if args.config else HierarchicalConfig.for_stage(3)
    tag = args.tag or ("baseline_zero_res" if args.baseline else "rl_stage3")
    ckpt = None
    if not args.baseline:
        ckpt = Path(args.checkpoint)
        if not ckpt.is_absolute():
            ckpt = _ROOT / ckpt

    evaluate_policy(
        h_cfg,
        checkpoint_path=ckpt,
        tag=tag,
        run_root=out_dir,
        enable_sensor_noise=not args.clean,
        batch_envs=args.num_envs,
    )
    if args.report:
        rep_path = generate_hierarchical_report(out_dir)
        print(f"[REPORT] {rep_path}")


if __name__ == "__main__":
    main()
