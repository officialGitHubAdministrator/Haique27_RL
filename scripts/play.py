#!/usr/bin/env python3
"""Interactive Isaac Sim 6.2 3D GUI point-to-point flight controller & preset scenario player."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from haique27_rl.envs.config import HierarchicalConfig
from haique27_rl.utils.interactive_gui import run_interactive_gui
from haique27_rl.utils.video_recorder import play_in_isaac_gui


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Haique27 Isaac Sim 6.2 GUI controller")
    p.add_argument("--checkpoint", type=str, default="logs/train_hierarchical_agile/model_final.pt")
    p.add_argument("--replay", action="store_true", help="Replay preset evaluation scenarios instead of interactive control")
    p.add_argument("--scenarios", nargs="*", default=None, help="Scenario IDs when using --replay")
    p.add_argument("--no_baseline", action="store_true", help="Hide cyan zero-residual baseline ghost")
    p.add_argument("--follow_cam", action="store_true", help="Enable smooth follow camera")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    args = p.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = _ROOT / ckpt
    h_cfg = HierarchicalConfig.for_stage(3)

    if args.replay:
        play_in_isaac_gui(
            h_cfg,
            checkpoint_path=ckpt,
            scenario_ids=args.scenarios or None,
            show_baseline=not args.no_baseline,
            follow_cam=args.follow_cam,
            speed=args.speed,
        )
    else:
        run_interactive_gui(
            h_cfg,
            checkpoint_path=ckpt,
            show_baseline=not args.no_baseline,
            follow_cam=args.follow_cam,
            speed=args.speed,
        )


if __name__ == "__main__":
    main()
