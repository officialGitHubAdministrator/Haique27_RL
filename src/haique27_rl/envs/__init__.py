"""Isaac Lab 3.0 environments, task configs, and Gymnasium registration for Haique27_RL."""

from __future__ import annotations

import gymnasium as gym

from haique27_rl.envs.agents.rsl_rl_ppo_cfg import Haique27PPORunnerCfg
from haique27_rl.envs.haique27_env import Haique27Env
from haique27_rl.envs.haique27_env_cfg import (
    Haique27EnvCfg,
    Haique27SceneCfg,
    ObsNoiseStdCfg,
)

TASK_ID: str = "Isaac-Haique27-Direct-v0"

if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="haique27_rl.envs.haique27_env:Haique27Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "haique27_rl.envs.haique27_env_cfg:Haique27EnvCfg",
            "rsl_rl_cfg_entry_point": "haique27_rl.envs.agents.rsl_rl_ppo_cfg:Haique27PPORunnerCfg",
        },
    )

__all__ = [
    "TASK_ID",
    "Haique27Env",
    "Haique27EnvCfg",
    "Haique27PPORunnerCfg",
    "Haique27SceneCfg",
    "ObsNoiseStdCfg",
]
