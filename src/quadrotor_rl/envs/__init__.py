"""Isaac Lab 3.0 environments, task configs, and Gymnasium registration for Quadrotor_RL."""

from __future__ import annotations

import gymnasium as gym

from quadrotor_rl.envs.agents.rsl_rl_ppo_cfg import QuadrotorPPORunnerCfg
from quadrotor_rl.envs.quadrotor_env import QuadrotorEnv
from quadrotor_rl.envs.quadrotor_env_cfg import (
    QuadrotorEnvCfg,
    QuadrotorSceneCfg,
    ObsNoiseStdCfg,
)

TASK_ID: str = "Isaac-Quadrotor-Direct-v0"

if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="quadrotor_rl.envs.quadrotor_env:QuadrotorEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "quadrotor_rl.envs.quadrotor_env_cfg:QuadrotorEnvCfg",
            "rsl_rl_cfg_entry_point": "quadrotor_rl.envs.agents.rsl_rl_ppo_cfg:QuadrotorPPORunnerCfg",
        },
    )

__all__ = [
    "TASK_ID",
    "QuadrotorEnv",
    "QuadrotorEnvCfg",
    "QuadrotorPPORunnerCfg",
    "QuadrotorSceneCfg",
    "ObsNoiseStdCfg",
]
