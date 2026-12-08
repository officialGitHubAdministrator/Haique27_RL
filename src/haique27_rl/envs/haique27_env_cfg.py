"""Isaac Lab 3.0 DirectRLEnvCfg and RSL-RL 5.5.1 PPO runner config for Haique27 hierarchical control."""

from __future__ import annotations

from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

try:
    from isaaclab_physx.physics import PhysxCfg
except ImportError:
    from isaaclab.sim import PhysxCfg

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    check_rsl_rl_version,
    handle_deprecated_rsl_rl_cfg,
)

from haique27_rl.envs.config import ACTION_DIM, CRITIC_DIM, HierarchicalConfig, actor_obs_dim, urdf_path


@configclass
class HierarchicalSceneCfg(InteractiveSceneCfg):
    # Pure local collision ground slab at z=0 (fast 2.9s launch, zero S3 network dependency)
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.25)),
        spawn=sim_utils.CuboidCfg(
            size=(1000.0, 1000.0, 0.50),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )

    drone: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Drone",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(urdf_path()),
            fix_base=False,
            merge_fixed_joints=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 2.5), joint_pos={}, joint_vel={}
        ),
        actuators={},
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class HierarchicalEnvCfg(DirectRLEnvCfg):
    """Configurable DirectRLEnvCfg supporting Stages 1/2/3 training and deterministic evaluation."""

    h_cfg_dict: dict[str, Any] | None = None
    eval_mode: bool = False
    enable_sensor_noise: bool = True

    decimation: int = 5
    episode_length_s: float = 12.0
    action_space: int = ACTION_DIM
    observation_space: int = actor_obs_dim(2)
    state_space: int = CRITIC_DIM
    is_finite_horizon: bool = False

    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physics=PhysxCfg(),
    )

    scene: HierarchicalSceneCfg = HierarchicalSceneCfg(
        num_envs=512,
        env_spacing=8.0,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    def __post_init__(self):
        super().__post_init__()
        h_cfg = (
            HierarchicalConfig.from_dict(self.h_cfg_dict)
            if self.h_cfg_dict is not None
            else HierarchicalConfig()
        )
        self.decimation = h_cfg.timing.decimation
        self.episode_length_s = h_cfg.timing.episode_length_s
        self.sim.dt = h_cfg.timing.physics_dt
        self.action_space = ACTION_DIM
        self.observation_space = h_cfg.actor_dim
        self.state_space = CRITIC_DIM


def build_env_cfg(
    h_cfg: HierarchicalConfig,
    *,
    num_envs: int | None = None,
    eval_mode: bool = False,
    enable_sensor_noise: bool | None = None,
    seed: int = 11,
) -> HierarchicalEnvCfg:
    cfg = HierarchicalEnvCfg(
        h_cfg_dict=h_cfg.to_dict(),
        eval_mode=eval_mode,
        enable_sensor_noise=(
            h_cfg.sensor_noise.enable if enable_sensor_noise is None else enable_sensor_noise
        ),
    )
    cfg.seed = seed
    cfg.scene.num_envs = int(num_envs if num_envs is not None else h_cfg.ppo.num_envs)
    return cfg


def build_ppo_runner_cfg(
    h_cfg: HierarchicalConfig,
    *,
    experiment_name: str = "haique27_hierarchical",
    run_name: str = "stage1",
    seed: int = 11,
    max_iterations: int = 320,
    device: str = "cuda:0",
    init_std_override: float | None = None,
) -> RslRlOnPolicyRunnerCfg:
    p = h_cfg.ppo
    init_std = p.init_noise_std if init_std_override is None else float(init_std_override)
    cfg = RslRlOnPolicyRunnerCfg(
        seed=seed,
        device=device,
        num_steps_per_env=p.num_steps_per_env,
        max_iterations=int(max_iterations),
        save_interval=p.save_interval,
        init_at_random_ep_len=False,
        experiment_name=experiment_name,
        run_name=run_name,
        clip_actions=p.clip_actions,
        check_for_nan=True,
        logger="tensorboard",
        obs_groups={"actor": ["policy"], "critic": ["critic"]},
        actor=RslRlMLPModelCfg(
            hidden_dims=list(p.actor_hidden_dims),
            activation=p.activation,
            obs_normalization=p.obs_normalization,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
                init_std=init_std,
                std_type="scalar",
            ),
        ),
        critic=RslRlMLPModelCfg(
            hidden_dims=list(p.critic_hidden_dims),
            activation=p.activation,
            obs_normalization=p.obs_normalization,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=p.value_loss_coef,
            use_clipped_value_loss=p.use_clipped_value_loss,
            clip_param=p.clip_param,
            entropy_coef=p.entropy_coef,
            num_learning_epochs=p.num_learning_epochs,
            num_mini_batches=p.num_mini_batches,
            learning_rate=p.learning_rate,
            schedule=p.schedule,
            gamma=p.gamma,
            lam=p.lam,
            desired_kl=p.desired_kl,
            max_grad_norm=p.max_grad_norm,
        ),
    )
    return handle_deprecated_rsl_rl_cfg(cfg, check_rsl_rl_version())
