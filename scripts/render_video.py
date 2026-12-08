#!/usr/bin/env python3
"""Headless Isaac Sim RTX 3D dual-drone MP4 video renderer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from haique27_rl.envs.config import HierarchicalConfig
from haique27_rl.utils.video_recorder import record_evaluation_videos


def main() -> None:
    p = argparse.ArgumentParser(description="Render headless 3D Isaac Sim dual-drone evaluation MP4 videos")
    p.add_argument("--checkpoint", type=str, default="logs/train_hierarchical_agile/model_final.pt")
    p.add_argument("--output_dir", type=str, default="logs/train_hierarchical_agile")
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = _ROOT / ckpt
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir

    h_cfg = HierarchicalConfig.for_stage(3)
    record_evaluation_videos(
        h_cfg,
        checkpoint_path=ckpt,
        run_root=out_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        scenario_ids=args.scenarios or None,
    )


if __name__ == "__main__":
    main()
