"""Gymnasium task registration for Haique27 three-layer hierarchical decoupled RL control."""

from __future__ import annotations

TASK_ID = "Haique27-Hierarchical-v0"

try:
    import gymnasium as gym

    if TASK_ID not in gym.registry:
        gym.register(
            id=TASK_ID,
            entry_point="haique27_rl.envs.haique27_env:HierarchicalFlightEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "haique27_rl.envs.haique27_env_cfg:HierarchicalEnvCfg",
            },
        )
except Exception:
    pass
