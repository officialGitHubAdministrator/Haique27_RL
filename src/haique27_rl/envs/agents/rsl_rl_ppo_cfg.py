"""RSL-RL PPO configuration for the Haique 27 quadrotor.

Mirrors the structure of Isaac Lab's Cartpole RSL-RL config.  If your Isaac
Lab 3.0 checkout renamed any of these classes, copy
``isaaclab_tasks/core/cartpole/agents/rsl_rl_ppo_cfg.py`` and adjust the
fields below accordingly.

Iteration budget and experiment name are taken from environment variables so
that the same registered task can be launched with any CLI version:

    HAIQUE_MAX_ITERS=1500 HAIQUE_EXP=haique27_baseline
"""

from __future__ import annotations

import os

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class QuadrotorPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 4096 envs x 24 steps = 98k samples per iteration
    num_steps_per_env = 24
    max_iterations = int(os.getenv("HAIQUE_MAX_ITERS", "1000"))
    save_interval = int(os.getenv("HAIQUE_SAVE_INTERVAL", "50"))

    experiment_name = os.getenv("HAIQUE_EXP", "haique27_hover")
    empirical_normalization = True

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=float(os.getenv("HAIQUE_NOISE_STD", "0.3")),
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
