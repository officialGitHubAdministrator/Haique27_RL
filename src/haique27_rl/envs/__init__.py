"""Task registration for the Haique 27 quadrotor environments."""

import gymnasium as gym

from . import quadrotor_env_cfg
from .agents import rsl_rl_ppo_cfg
from .quadrotor_env import QuadrotorHoverEnv

gym.register(
    id="Haique27-Quadrotor-Hover-v0",
    entry_point=f"{__name__}:QuadrotorHoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.quadrotor_env_cfg:QuadrotorHoverEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:QuadrotorPPORunnerCfg",
    },
)
