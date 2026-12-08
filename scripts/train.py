#!/usr/bin/env python3
"""PPO training entry point for Haique27 three-layer hierarchical decoupled RL control."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from haique27_rl.envs.agents.rsl_rl_ppo_cfg import run_smoke, train_stage
from haique27_rl.envs.config import HierarchicalConfig


def main() -> None:
    p = argparse.ArgumentParser(description="Train Haique27 hierarchical decoupled RL controller (RSL-RL PPO)")
    p.add_argument("--config", type=str, default=None, help="Path to YAML preset in configs/env/")
    p.add_argument("--stage", type=int, default=3, choices=(1, 2, 3), help="Curriculum stage (1=baseline, 2=DR, 3=full)")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--action_history", type=int, default=2, choices=(0, 2))
    p.add_argument("--init_checkpoint", type=str, default=None, help="Warm-start Actor/Critic checkpoint (.pt)")
    p.add_argument("--num_envs", type=int, default=None)
    p.add_argument("--max_iterations", type=int, default=None)
    p.add_argument("--log_dir", type=str, default="logs/train_hierarchical_run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Run fast Isaac Lab 3.0 + PPO + ONNX smoke verification")
    p.add_argument("--headless", action="store_true", help="Accepted for CLI compatibility (training always headless)")
    args = p.parse_args()

    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = _ROOT / log_dir

    if args.smoke:
        run_smoke(log_dir, seed=args.seed, num_envs=args.num_envs or 16)
        return

    h_cfg = None
    stage = args.stage
    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = _ROOT / cfg_path
        import yaml

        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        stage = int(raw.get("stage", args.stage))
        h_cfg = HierarchicalConfig.from_yaml(cfg_path)

    init_ckpt = None
    if args.init_checkpoint:
        init_ckpt = Path(args.init_checkpoint)
        if not init_ckpt.is_absolute():
            init_ckpt = _ROOT / init_ckpt

    train_stage(
        stage,
        run_root=log_dir,
        seed=args.seed,
        action_history=args.action_history,
        init_checkpoint=init_ckpt,
        max_iterations=args.max_iterations,
        num_envs=args.num_envs,
        resume=args.resume,
        h_cfg_override=h_cfg,
    )


if __name__ == "__main__":
    main()
