#!/usr/bin/env python3
"""Portable Isaac Lab 3.0 + RSL-RL 5.5.1 training script for Haique27_RL.

Supports baseline, dr, and full Sim2Real modes, custom YAML configs (including
rtx5060_smoke.yaml and rtx4090_full.yaml), checkpoint resumption, TensorBoard
logging, and automatic non-interactive training curve PNG generation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import yaml


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate.resolve()
    return path


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data)}")
    return data


def apply_yaml_to_env_cfg(env_cfg: Any, yaml_data: dict[str, Any]) -> Any:
    """Apply YAML configuration keys onto Haique27EnvCfg, handling nested dicts and aliases."""
    alias_map = {
        "min_height": "ground_z_threshold",
    }

    for key, value in yaml_data.items():
        if key == "runner":
            continue
        if key == "sim_dt":
            if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "dt"):
                env_cfg.sim.dt = float(value)
            continue

        target_key = key if hasattr(env_cfg, key) else alias_map.get(key, key)
        if not hasattr(env_cfg, target_key):
            continue

        current = getattr(env_cfg, target_key)
        if isinstance(value, dict):
            if isinstance(current, dict):
                current.update(value)
            else:
                for sub_k, sub_v in value.items():
                    if hasattr(current, sub_k):
                        setattr(current, sub_k, sub_v)
        elif isinstance(value, list) and isinstance(current, tuple):
            setattr(env_cfg, target_key, tuple(value))
        else:
            setattr(env_cfg, target_key, value)

    if "num_envs" in yaml_data and hasattr(env_cfg, "scene"):
        env_cfg.scene.num_envs = int(yaml_data["num_envs"])

    # Resolve relative URDF paths against REPO_ROOT for outside-CWD portability
    urdf_val = getattr(env_cfg, "urdf_path", None)
    if urdf_val is not None:
        resolved_urdf = str(_resolve_repo_path(str(urdf_val)))
        env_cfg.urdf_path = resolved_urdf
        if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "drone"):
            spawn = getattr(env_cfg.scene.drone, "spawn", None)
            if spawn is not None and hasattr(spawn, "asset_path"):
                spawn.asset_path = resolved_urdf

    return env_cfg


def apply_runner_overrides(
    runner_cfg: dict[str, Any],
    yaml_runner: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Merge YAML runner section and CLI overrides into RSL-RL runner config dict."""
    cfg = dict(runner_cfg)

    top_keys = ("seed", "num_steps_per_env", "max_iterations", "save_interval", "experiment_name", "run_name")
    for k in top_keys:
        if k in yaml_runner and yaml_runner[k] is not None:
            cfg[k] = yaml_runner[k]

    if "learning_rate" in yaml_runner and "algorithm" in cfg and isinstance(cfg["algorithm"], dict):
        cfg["algorithm"]["learning_rate"] = float(yaml_runner["learning_rate"])

    if "init_std" in yaml_runner and "actor" in cfg and isinstance(cfg["actor"], dict):
        dist_cfg = cfg["actor"].get("distribution_cfg")
        if isinstance(dist_cfg, dict):
            dist_cfg["init_std"] = float(yaml_runner["init_std"])

    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.max_iterations is not None:
        cfg["max_iterations"] = int(args.max_iterations)
    if args.save_interval is not None:
        cfg["save_interval"] = int(args.save_interval)
    if args.experiment_name is not None:
        cfg["experiment_name"] = str(args.experiment_name)
    if args.run_name:
        cfg["run_name"] = str(args.run_name)

    max_iters = int(cfg.get("max_iterations", 300))
    save_int = int(cfg.get("save_interval", 50))
    cfg["save_interval"] = max(1, min(save_int, max_iters))
    return cfg


def extract_tfevents_scalars(log_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    """Read scalar histories from TensorBoard event files under log_dir."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    scalars: dict[str, tuple[list[int], list[float]]] = {}
    event_files = sorted(log_dir.rglob("events.out.tfevents*"), key=lambda p: p.stat().st_mtime)
    if not event_files:
        return scalars

    acc = EventAccumulator(str(event_files[-1].parent))
    acc.Reload()
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        if events:
            steps = [int(e.step) for e in events]
            vals = [float(e.value) for e in events]
            scalars[tag] = (steps, vals)
    return scalars


def _pick_scalar(
    scalars: dict[str, tuple[list[int], list[float]]],
    candidates: tuple[str, ...],
    substrings: tuple[str, ...],
) -> tuple[str, list[int], list[float]] | None:
    for key in candidates:
        if key in scalars:
            return key, scalars[key][0], scalars[key][1]
    for tag, (steps, vals) in scalars.items():
        low = tag.lower()
        if any(sub in low for sub in substrings):
            return tag, steps, vals
    return None


def save_training_curves_png(log_dir: Path, output_png: Path | None = None) -> Path:
    """Plot training curves (reward, episode length/timeout, pos error, yaw error) to PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scalars = extract_tfevents_scalars(log_dir)
    out_path = output_png or (log_dir / "training_curves.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    panels = [
        (
            "Mean Reward",
            ("Train/mean_reward", "Episode/reward"),
            ("mean_reward", "reward"),
            "Reward",
        ),
        (
            "Episode Length / Survival",
            ("Train/mean_episode_length", "Episode_Termination/time_out"),
            ("episode_length", "time_out", "timeout", "survival"),
            "Steps / Rate",
        ),
        (
            "Position Error",
            ("Metrics/pos_error", "Episode/pos_error", "Log/pos_error"),
            ("pos_err", "pos_error", "position_error"),
            "Meters (m)",
        ),
        (
            "Yaw Error / Value Loss",
            ("Metrics/yaw_error_deg", "Metrics/yaw_error", "Loss/value"),
            ("yaw_err", "yaw_error", "loss/value", "value_loss"),
            "Deg / Loss",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=120)
    for ax, (title, cands, subs, ylabel) in zip(axes.flat, panels):
        picked = _pick_scalar(scalars, cands, subs)
        if picked is not None:
            tag, steps, vals = picked
            ax.plot(steps, vals, linewidth=1.8, marker="o" if len(steps) <= 20 else None, markersize=3)
            ax.set_title(f"{title}\n({tag})", fontsize=10)
        else:
            ax.text(0.5, 0.5, "No scalar logged yet", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=10)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Haique27_RL Training Curves", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(str(out_path))
    plt.close(fig)
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Haique27 4-DoF CTBR quadrotor policy with Isaac Lab 3.0 and RSL-RL 5.5.1."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("baseline", "dr", "full"),
        default=None,
        help="Training physics/DR preset mode (baseline, dr, full).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to an environment YAML config (e.g. configs/env/rtx5060_smoke.yaml).",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=None,
        help="Number of parallel Isaac Lab environments (overrides YAML).",
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=None,
        help="Number of PPO training iterations (overrides YAML).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides YAML).",
    )
    parser.add_argument(
        "--log_dir",
        "--output_dir",
        dest="log_dir",
        type=Path,
        default=None,
        help="Directory to write checkpoints, TensorBoard events, and training curve PNGs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional .pt checkpoint path to resume training from.",
    )
    parser.add_argument(
        "--task_mode",
        type=str,
        choices=("hybrid", "static", "moving"),
        default=None,
        help="Override target task mode (hybrid, static, moving).",
    )
    parser.add_argument(
        "--dr_ramp_steps",
        type=int,
        default=None,
        help="Override DR curriculum ramp steps (>= 0).",
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=None,
        help="Checkpoint save interval in iterations.",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name for logging.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="",
        help="Optional run name suffix.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run Isaac Sim headless without GUI.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Simulation and training device (default: cuda:0).",
    )
    return parser.parse_args(argv)


def validate_cli_args(args: argparse.Namespace) -> tuple[str, Path]:
    """Validate CLI arguments strictly before launching Isaac Sim / Kit."""
    if args.num_envs is not None and args.num_envs <= 0:
        raise ValueError(f"--num_envs must be >= 1, got {args.num_envs}")
    if args.max_iterations is not None and args.max_iterations <= 0:
        raise ValueError(f"--max_iterations must be >= 1, got {args.max_iterations}")
    if args.dr_ramp_steps is not None and args.dr_ramp_steps < 0:
        raise ValueError(f"--dr_ramp_steps must be >= 0, got {args.dr_ramp_steps}")
    if args.save_interval is not None and args.save_interval <= 0:
        raise ValueError(f"--save_interval must be >= 1, got {args.save_interval}")
    if args.checkpoint is not None:
        ckpt_path = _resolve_repo_path(args.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.checkpoint}")

    if args.config is not None:
        cfg_path = _resolve_repo_path(args.config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config YAML not found: {args.config}")
        yaml_data = load_yaml_config(cfg_path)
        resolved_mode = args.mode or str(yaml_data.get("mode", "full"))
        if resolved_mode not in ("baseline", "dr", "full"):
            raise ValueError(f"Invalid mode '{resolved_mode}' in {cfg_path}")
        return resolved_mode, cfg_path

    resolved_mode = args.mode or "baseline"
    cfg_path = REPO_ROOT / "configs" / "env" / f"{resolved_mode}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Default config YAML not found: {cfg_path}")
    return resolved_mode, cfg_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        resolved_mode, cfg_path = validate_cli_args(args)
        yaml_data = load_yaml_config(cfg_path)
    except Exception as exc:
        print(f"[train] Argument/config error: {exc}", file=sys.stderr)
        return 1

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    # Launch Isaac Sim / Kit only after CLI and YAML validation succeed
    from isaaclab.app import AppLauncher

    saved_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]
        app_launcher = AppLauncher(headless=bool(args.headless), device=str(args.device))
    finally:
        sys.argv = saved_argv
    simulation_app = app_launcher.app

    env = None
    try:
        import torch
        from isaaclab.utils.dict import class_to_dict
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        from haique27_rl.envs import Haique27Env, Haique27EnvCfg
        from haique27_rl.envs.agents.rsl_rl_ppo_cfg import Haique27PPORunnerCfg

        if hasattr(Haique27EnvCfg, "from_mode"):
            env_cfg = Haique27EnvCfg.from_mode(resolved_mode)
        else:
            env_cfg = Haique27EnvCfg(mode=resolved_mode)

        apply_yaml_to_env_cfg(env_cfg, yaml_data)
        env_cfg.mode = resolved_mode

        if args.num_envs is not None:
            env_cfg.scene.num_envs = int(args.num_envs)
            if hasattr(env_cfg, "num_envs"):
                env_cfg.num_envs = int(args.num_envs)
        if args.task_mode is not None and hasattr(env_cfg, "task_mode"):
            env_cfg.task_mode = str(args.task_mode)
        if args.dr_ramp_steps is not None and hasattr(env_cfg, "dr_ramp_steps"):
            env_cfg.dr_ramp_steps = int(args.dr_ramp_steps)

        runner_cfg_obj = Haique27PPORunnerCfg()
        try:
            from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

            runner_cfg_obj = handle_deprecated_rsl_rl_cfg(runner_cfg_obj, check_rsl_rl_version())
        except ImportError:
            pass
        runner_cfg = (
            runner_cfg_obj.to_dict()
            if hasattr(runner_cfg_obj, "to_dict")
            else class_to_dict(runner_cfg_obj)
        )
        yaml_runner = yaml_data.get("runner", {}) if isinstance(yaml_data.get("runner"), dict) else {}
        runner_cfg = apply_runner_overrides(runner_cfg, yaml_runner, args)
        runner_cfg["device"] = str(args.device)

        seed = int(runner_cfg.get("seed", 42))
        if hasattr(env_cfg, "seed"):
            env_cfg.seed = seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if args.log_dir is not None:
            run_log_dir = args.log_dir.resolve()
        else:
            timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            exp_name = str(runner_cfg.get("experiment_name", "haique27_ctbr"))
            suffix = f"_{args.run_name}" if args.run_name else ""
            run_log_dir = REPO_ROOT / "logs" / "rsl_rl" / exp_name / f"{timestamp}_{resolved_mode}{suffix}"
        run_log_dir.mkdir(parents=True, exist_ok=True)

        env = Haique27Env(cfg=env_cfg)
        clip_actions = runner_cfg.get("clip_actions")
        wrapped_env = RslRlVecEnvWrapper(env, clip_actions=clip_actions)

        runner = OnPolicyRunner(wrapped_env, runner_cfg, log_dir=str(run_log_dir), device=str(env.device))

        if args.checkpoint is not None:
            resume_ckpt = _resolve_repo_path(args.checkpoint)
            print(f"[train] Resuming from checkpoint: {resume_ckpt}")
            runner.load(str(resume_ckpt))

        max_iterations = int(runner_cfg["max_iterations"])
        init_rand_ep = bool(runner_cfg.get("init_at_random_ep_len", True))

        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=init_rand_ep)
        elapsed_s = time.perf_counter() - t0

        final_ckpt = run_log_dir / f"model_{runner.current_learning_iteration}.pt"
        if not final_ckpt.is_file():
            runner.save(str(final_ckpt))

        curve_png = save_training_curves_png(run_log_dir)

        scalars = extract_tfevents_scalars(run_log_dir)
        final_scalars = {tag: vals[-1] for tag, (_, vals) in scalars.items() if vals}
        summary = {
            "mode": resolved_mode,
            "config": str(cfg_path),
            "num_envs": int(env_cfg.scene.num_envs),
            "max_iterations": max_iterations,
            "final_iteration": int(runner.current_learning_iteration),
            "seed": seed,
            "elapsed_s": round(elapsed_s, 3),
            "final_checkpoint": str(final_ckpt),
            "training_curves_png": str(curve_png),
            "final_scalars": final_scalars,
        }
        (run_log_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(
            f"[train] Finished {max_iterations} iters in {elapsed_s:.1f}s | "
            f"ckpt={final_ckpt} | curves={curve_png}"
        )
        return 0
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            simulation_app.close()
        except SystemExit:
            pass
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
