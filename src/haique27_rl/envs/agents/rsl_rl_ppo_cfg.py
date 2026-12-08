"""RSL-RL 5.5.1 asymmetric Actor-Critic PPO configuration for Haique27_RL."""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Haique27PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Asymmetric Actor-Critic PPO runner config (54D actor policy, 75D privileged critic)."""

    seed: int = 42
    num_steps_per_env: int = 32
    max_iterations: int = 2000
    save_interval: int = 50
    experiment_name: str = "haique_v6_ctbr"
    run_name: str = ""
    obs_groups: dict[str, list[str]] = {"actor": ["policy"], "critic": ["critic"]}
    clip_actions: float | None = 1.0
    check_for_nan: bool = True
    init_at_random_ep_len: bool = True

    actor: RslRlMLPModelCfg = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=0.45,
            std_type="scalar",
            std_range=(0.05, 1.0),
        ),
    )

    critic: RslRlMLPModelCfg = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
    )

    algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0020,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
