"""Evaluate a trained Haique 27 hover policy and report position error.

Usage (on the GPU host, inside the Isaac Lab environment):

    cd /root/autodl-tmp/IsaacLab
    uv run --no-sync python /root/autodl-tmp/Haique27_RL/scripts/eval_hover.py \
        --checkpoint /root/autodl-tmp/IsaacLab/logs/rsl_rl/haique27_hover/<run>/model_1000.pt

The script runs ``--episodes`` episodes with the deterministic policy and
prints mean / RMSE / max position error in metres.  It reads the error from
the live simulator state, not from the reward, so it is independent of the
reward weights.
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate Haique27 hover policy")
parser.add_argument("--task", type=str, default="Haique27-Quadrotor-Hover-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import haique27_rl.envs  # noqa: E402,F401  (registers the task)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


def main() -> None:
    env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device="cuda:0")

    raw_env = env.unwrapped if hasattr(env, "unwrapped") else env.env.unwrapped
    dt = raw_env.cfg.sim.dt * raw_env.cfg.decimation

    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    errors: list[float] = []
    steps = 0
    max_steps = int(raw_env.cfg.episode_length_s / dt) + 5

    while len(errors) < args.episodes and steps < max_steps * args.episodes:
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

        done_envs = dones.nonzero(as_tuple=False).flatten()
        if len(done_envs) > 0:
            pos = raw_env.drone.data.root_pos_w[done_envs]
            target = raw_env._target_pos[done_envs]
            err = torch.norm(pos - target, dim=-1)
            errors.extend(err.detach().cpu().tolist())

        steps += 1

    errors_t = torch.tensor(errors[: args.episodes])
    print(f"episodes          : {len(errors_t)}")
    print(f"mean position err : {errors_t.mean():.4f} m")
    print(f"rmse position err : {torch.sqrt((errors_t**2).mean()):.4f} m")
    print(f"max  position err : {errors_t.max():.4f} m")
    print(f"p95  position err : {torch.quantile(errors_t, 0.95):.4f} m")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
