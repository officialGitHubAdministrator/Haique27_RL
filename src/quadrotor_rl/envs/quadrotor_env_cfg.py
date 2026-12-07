"""Configuration classes for the Quadrotor 4-DoF CTBR Isaac Lab 3.0 DirectRLEnv.

All asset and config paths are resolved dynamically relative to the repository root
(zero hardcoded user-home paths, zero Nucleus/cloud URIs).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from quadrotor_rl.dynamics.propulsion import GRAVITY_STD

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_URDF_REL_PATH: str = "assets/urdf/quadrotor.urdf"
DEFAULT_URDF_ABS_PATH: str = str((REPO_ROOT / DEFAULT_URDF_REL_PATH).resolve())

OBS_FRAME_DIM: int = 18
OBS_HISTORY_LEN: int = 4
POLICY_OBS_DIM: int = OBS_FRAME_DIM * OBS_HISTORY_LEN  # 72
CRITIC_OBS_DIM: int = 96
ACTION_DIM: int = 4
MAX_ACTION_DELAY_STEPS: int = 9  # 45 ms @ 200 Hz


def resolve_repo_path(path_str: str) -> Path:
    """Resolve a relative path against the repository root or return an absolute Path."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


@configclass
class ObsNoiseStdCfg:
    """Per-channel Gaussian sensor noise standard deviations applied to new 18D policy frames."""

    projected_gravity: float = 0.0
    lin_vel: float = 0.0
    ang_vel: float = 0.0
    rel_pos_err: float = 0.0
    yaw_rad: float = 0.0


@configclass
class QuadrotorSceneCfg(InteractiveSceneCfg):
    """Cloud-free InteractiveSceneCfg with local CuboidCfg ground, DistantLight, and local Quadrotor URDF."""

    num_envs: int = 1024
    env_spacing: float = 4.0

    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)),
        spawn=sim_utils.CuboidCfg(
            size=(1000.0, 1000.0, 0.2),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.14, 0.16, 0.18),
                roughness=0.85,
                metallic=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DistantLightCfg(
            intensity=2000.0,
            color=(0.95, 0.95, 0.95),
        ),
    )

    drone: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Drone",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=DEFAULT_URDF_ABS_PATH,
            fix_base=False,
            merge_fixed_joints=False,
            self_collision=False,
            joint_drive=None,
            rigid_props=PhysxRigidBodyCfg(
                disable_gravity=False,
                retain_accelerations=False,
                enable_gyroscopic_forces=True,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=3600.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=0,
                )
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.5),
            rot=(0.0, 0.0, 0.0, 1.0),  # XYZW identity
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            joint_pos={},
            joint_vel={},
        ),
        actuators={},
    )


def _as_float_pair(val: Any, name: str) -> tuple[float, float]:
    if not isinstance(val, (tuple, list)) or len(val) != 2:
        raise ValueError(f"{name} must be a 2-element (min, max) pair, got {val!r}.")
    lo, hi = float(val[0]), float(val[1])
    if lo > hi:
        raise ValueError(f"Inverted range for {name}: ({lo}, {hi}) has min > max.")
    return (lo, hi)


def _as_int_pair(val: Any, name: str) -> tuple[int, int]:
    if not isinstance(val, (tuple, list)) or len(val) != 2:
        raise ValueError(f"{name} must be a 2-element (min, max) int pair, got {val!r}.")
    lo, hi = int(val[0]), int(val[1])
    if lo > hi:
        raise ValueError(f"Inverted range for {name}: ({lo}, {hi}) has min > max.")
    return (lo, hi)


@configclass
class QuadrotorEnvCfg(DirectRLEnvCfg):
    """Configuration for Quadrotor 4-DoF CTBR quadrotor DirectRLEnv (50 Hz RL / 200 Hz inner loop)."""

    # Mode & asset selection
    mode: str = "baseline"
    task_mode: str = "hybrid"
    urdf_path: str = DEFAULT_URDF_REL_PATH

    # Simulation & RL loop timing (200 Hz physics / 50 Hz RL)
    sim_dt: float = 0.005
    decimation: int = 4
    episode_length_s: float = 12.0
    is_finite_horizon: bool = False
    compute_final_obs: bool = False
    ui_window_class_type: type | str | None = None

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        gravity=(0.0, 0.0, -GRAVITY_STD),
    )

    # Vectorized scene
    num_envs: int = 1024
    scene: QuadrotorSceneCfg = QuadrotorSceneCfg(num_envs=1024, env_spacing=4.0)

    # Gym spaces (72D actor policy, 96D privileged critic, 4D CTBR action)
    observation_space: int = POLICY_OBS_DIM
    state_space: int = CRITIC_OBS_DIM
    action_space: int = ACTION_DIM

    # Action & flight envelope contract
    max_rate: float = 3.0
    thrust_mapping: str = "cubic"
    carrot_radius_m: float = 5.0
    arena_radius: float = 12.0
    arena_z_max: float = 8.0
    min_height: float = 0.15
    max_tilt_deg: float = 85.0
    soft_tilt_deg: float = 45.0

    # Inner rate PID defaults (critically damped zeta~0.94 with 30 ms motor lag + 5 ms cmd_tau)
    rate_kp: tuple[float, float, float] = (0.10, 0.10, 0.14)
    rate_ki: tuple[float, float, float] = (0.05, 0.05, 0.04)
    rate_kd: tuple[float, float, float] = (0.0025, 0.0025, 0.0)
    rate_cmd_tau: float = 0.005

    # Domain randomization & disturbances
    enable_domain_randomization: bool = False
    dr_ramp_steps: int = 0
    dr_scale_min: float = 0.0
    enable_action_delay: bool = False
    baseline_action_delay_steps: int = 0
    enable_obs_noise: bool = False
    enable_wind: bool = False
    enable_ground_effect: bool = True

    mass_range: tuple[float, float] = (1.20, 1.20)
    inertia_scale_range: tuple[float, float] = (1.0, 1.0)
    thrust_gain_range: tuple[float, float] = (1.0, 1.0)
    com_offset_xy_range: tuple[float, float] = (0.0, 0.0)
    rate_gain_scale_range: tuple[float, float] = (1.0, 1.0)
    motor_tau_range: tuple[float, float] = (0.030, 0.030)
    action_delay_steps_range: tuple[int, int] = (0, 0)
    drag_scale_range: tuple[float, float] = (1.0, 1.0)
    wind_sigma_range: tuple[float, float] = (0.0, 0.0)
    wind_theta: float = 0.5

    obs_noise_std: ObsNoiseStdCfg = ObsNoiseStdCfg()

    # Hybrid 4-DoF task & initial state perturbations
    moving_target_prob: float = 0.5
    wp_xy_radius: float = 3.0
    wp_z_range: tuple[float, float] = (1.0, 3.0)
    switch_interval_s: tuple[float, float] = (4.5, 6.5)
    init_xy_range: float = 0.8
    init_z_range: float = 0.35
    init_tilt_deg: float = 10.0
    init_lin_vel_max: float = 0.2
    init_ang_vel_max: float = 0.0

    # Reward weights (rate terms scaled by dt_rl = 0.02 s; crash_penalty is terminal)
    rew_alive: float = 1.20
    rew_pos_coarse: float = 3.00
    rew_pos_coarse_sigma: float = 2.00
    rew_pos_fine: float = 7.50
    rew_pos_fine_sigma: float = 0.50
    rew_yaw: float = 2.40
    rew_vel_track: float = 2.00
    rew_attitude_level: float = 0.0
    rew_tilt_soft: float = -5.00
    rew_action_smooth: float = -1.20
    rew_thrust_smooth_mult: float = 4.00
    rew_action_jerk: float = -0.50
    rew_action_mag: float = 0.0
    rew_rail_hinge: float = -60.00
    rew_thrust_dev: float = -4.00
    rew_rate_reg: float = -0.12
    rew_yaw_rate_ratio: float = 0.10
    rew_crash: float = -5.0

    def __post_init__(self) -> None:
        if self.mode in {"dr", "full"} and not self.enable_domain_randomization and self.mass_range == (1.20, 1.20):
            self._apply_mode_defaults(self.mode)
        self.sim.dt = float(self.sim_dt)
        self.sim.render_interval = int(self.decimation)
        resolved = resolve_repo_path(self.urdf_path)
        self.scene.drone.spawn.asset_path = str(resolved)

    def _apply_mode_defaults(self, mode: str) -> None:
        if mode in {"dr", "full"}:
            self.enable_domain_randomization = True
            self.enable_action_delay = True
            self.dr_scale_min = 0.25
            if self.dr_ramp_steps == 0:
                self.dr_ramp_steps = 3600 if mode == "dr" else 12000
            self.mass_range = (1.05, 1.40)
            self.inertia_scale_range = (0.80, 1.25)
            self.thrust_gain_range = (0.82, 1.15)
            self.com_offset_xy_range = (-0.015, 0.015)
            self.rate_gain_scale_range = (0.75, 1.25)
            self.motor_tau_range = (0.020, 0.045)
            self.action_delay_steps_range = (1, 5)
            self.drag_scale_range = (0.70, 1.30)
            self.init_tilt_deg = 30.0
            self.init_lin_vel_max = 0.6
            self.init_ang_vel_max = 0.4
        if mode == "full":
            self.enable_obs_noise = True
            self.enable_wind = True
            self.wind_sigma_range = (0.3, 1.5)
            self.obs_noise_std = ObsNoiseStdCfg(
                projected_gravity=0.015,
                lin_vel=0.04,
                ang_vel=0.02,
                rel_pos_err=0.025,
                yaw_rad=0.02,
            )

    def apply_dict(self, data: dict[str, Any]) -> None:
        """Apply parsed YAML dictionary onto this config instance, ignoring non-env sections like 'runner'."""
        for key, val in data.items():
            if key == "runner":
                continue
            if key == "scene" and isinstance(val, dict):
                for sk, sv in val.items():
                    if hasattr(self.scene, sk):
                        setattr(self.scene, sk, sv)
            elif key == "obs_noise_std" and isinstance(val, dict):
                for nk, nv in val.items():
                    if hasattr(self.obs_noise_std, nk):
                        setattr(self.obs_noise_std, nk, float(nv))
            elif hasattr(self, key):
                setattr(self, key, val)

        if "num_envs" in data and "scene" not in data:
            self.scene.num_envs = int(data["num_envs"])
        elif "scene" in data and isinstance(data["scene"], dict) and "num_envs" in data["scene"]:
            self.num_envs = int(data["scene"]["num_envs"])

        self.sim.dt = float(self.sim_dt)
        self.sim.render_interval = int(self.decimation)
        self.scene.drone.spawn.asset_path = str(resolve_repo_path(self.urdf_path))

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> QuadrotorEnvCfg:
        """Load a QuadrotorEnvCfg from a YAML file path (relative to repo root or absolute)."""
        path = resolve_repo_path(str(yaml_path))
        if not path.is_file():
            raise FileNotFoundError(f"Environment config YAML not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}.")
        cfg = cls()
        cfg.apply_dict(data)
        return cfg

    @classmethod
    def from_mode(cls, mode: str = "baseline") -> QuadrotorEnvCfg:
        """Construct a QuadrotorEnvCfg preset for 'baseline', 'dr', or 'full' mode."""
        if mode not in {"baseline", "dr", "full"}:
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'baseline', 'dr', or 'full'.")
        yaml_path = REPO_ROOT / "configs" / "env" / f"{mode}.yaml"
        if yaml_path.is_file():
            return cls.from_yaml(yaml_path)

        cfg = cls(mode=mode)
        if mode in {"dr", "full"}:
            cfg.enable_domain_randomization = True
            cfg.enable_action_delay = True
            cfg.dr_scale_min = 0.25
            cfg.dr_ramp_steps = 3600 if mode == "dr" else 12000
            cfg.mass_range = (1.05, 1.40)
            cfg.inertia_scale_range = (0.80, 1.25)
            cfg.thrust_gain_range = (0.82, 1.15)
            cfg.com_offset_xy_range = (-0.015, 0.015)
            cfg.rate_gain_scale_range = (0.75, 1.25)
            cfg.motor_tau_range = (0.020, 0.045)
            cfg.action_delay_steps_range = (4, 9)
            cfg.drag_scale_range = (0.70, 1.30)
            cfg.init_tilt_deg = 30.0
            cfg.init_lin_vel_max = 0.6
            cfg.init_ang_vel_max = 0.4
        if mode == "full":
            cfg.enable_obs_noise = True
            cfg.enable_wind = True
            cfg.wind_sigma_range = (0.3, 1.5)
            cfg.obs_noise_std = ObsNoiseStdCfg(
                projected_gravity=0.015,
                lin_vel=0.04,
                ang_vel=0.02,
                rel_pos_err=0.025,
                yaw_rad=0.02,
            )
        return cfg

    def validate_config(self) -> None:
        """Validate URDF existence/XML, mode/task names, timing, and DR bounds (called by @configclass validate)."""
        if self.mode not in {"baseline", "dr", "full"}:
            raise ValueError(f"Invalid mode '{self.mode}'. Expected 'baseline', 'dr', or 'full'.")
        if self.task_mode not in {"hybrid", "static", "moving"}:
            raise ValueError(f"Invalid task_mode '{self.task_mode}'. Expected 'hybrid', 'static', or 'moving'.")
        if self.thrust_mapping not in {"cubic", "quadratic", "linear"}:
            raise ValueError(f"Invalid thrust_mapping '{self.thrust_mapping}'.")

        # Keep num_envs synced with scene.num_envs (scene.num_envs is authoritative when modified directly)
        if self.scene.num_envs <= 0:
            raise ValueError(f"scene.num_envs must be positive, got {self.scene.num_envs}.")
        self.num_envs = int(self.scene.num_envs)

        # Sync simulation dt & render interval
        if self.sim.dt <= 0.0 or self.decimation <= 0:
            raise ValueError(f"Invalid timing: sim.dt={self.sim.dt}, decimation={self.decimation}.")
        self.sim_dt = float(self.sim.dt)
        self.sim.render_interval = int(self.decimation)

        # Resolve and validate URDF file (no silent fallback)
        urdf_candidate = self.urdf_path
        if urdf_candidate is None or str(urdf_candidate).strip() == "":
            urdf_candidate = str(self.scene.drone.spawn.asset_path)
        resolved_urdf = resolve_repo_path(str(urdf_candidate))
        self.scene.drone.spawn.asset_path = str(resolved_urdf)
        if not resolved_urdf.is_file():
            raise FileNotFoundError(f"URDF file not found: {resolved_urdf}")
        ET.parse(resolved_urdf)

        # Validate curriculum & DR ranges
        if self.dr_ramp_steps < 0:
            raise ValueError(f"dr_ramp_steps must be >= 0, got {self.dr_ramp_steps}.")
        if not (0.0 <= self.dr_scale_min <= 1.0):
            raise ValueError(f"dr_scale_min must be in [0.0, 1.0], got {self.dr_scale_min}.")

        self.mass_range = _as_float_pair(self.mass_range, "mass_range")
        self.inertia_scale_range = _as_float_pair(self.inertia_scale_range, "inertia_scale_range")
        self.thrust_gain_range = _as_float_pair(self.thrust_gain_range, "thrust_gain_range")
        self.com_offset_xy_range = _as_float_pair(self.com_offset_xy_range, "com_offset_xy_range")
        self.rate_gain_scale_range = _as_float_pair(self.rate_gain_scale_range, "rate_gain_scale_range")
        self.motor_tau_range = _as_float_pair(self.motor_tau_range, "motor_tau_range")
        self.action_delay_steps_range = _as_int_pair(self.action_delay_steps_range, "action_delay_steps_range")
        self.drag_scale_range = _as_float_pair(self.drag_scale_range, "drag_scale_range")
        self.wind_sigma_range = _as_float_pair(self.wind_sigma_range, "wind_sigma_range")
        self.wp_z_range = _as_float_pair(self.wp_z_range, "wp_z_range")
        self.switch_interval_s = _as_float_pair(self.switch_interval_s, "switch_interval_s")

        if self.mass_range[0] <= 0.0:
            raise ValueError(f"mass_range lower bound must be > 0, got {self.mass_range}.")
        if self.inertia_scale_range[0] <= 0.0:
            raise ValueError(f"inertia_scale_range lower bound must be > 0, got {self.inertia_scale_range}.")
        if self.thrust_gain_range[0] <= 0.0:
            raise ValueError(f"thrust_gain_range lower bound must be > 0, got {self.thrust_gain_range}.")
        if self.rate_gain_scale_range[0] <= 0.0:
            raise ValueError(f"rate_gain_scale_range lower bound must be > 0, got {self.rate_gain_scale_range}.")
        if self.motor_tau_range[0] < 0.0:
            raise ValueError(f"motor_tau_range lower bound must be >= 0, got {self.motor_tau_range}.")
        if self.drag_scale_range[0] < 0.0:
            raise ValueError(f"drag_scale_range lower bound must be >= 0, got {self.drag_scale_range}.")
        if self.wind_sigma_range[0] < 0.0:
            raise ValueError(f"wind_sigma_range lower bound must be >= 0, got {self.wind_sigma_range}.")
        if self.action_delay_steps_range[0] < 0 or self.action_delay_steps_range[1] > MAX_ACTION_DELAY_STEPS:
            raise ValueError(
                f"action_delay_steps_range must lie in [0, {MAX_ACTION_DELAY_STEPS}], "
                f"got {self.action_delay_steps_range}."
            )
        if not (0 <= self.baseline_action_delay_steps <= MAX_ACTION_DELAY_STEPS):
            raise ValueError(
                f"baseline_action_delay_steps must lie in [0, {MAX_ACTION_DELAY_STEPS}], "
                f"got {self.baseline_action_delay_steps}."
            )
        if self.max_rate <= 0.0:
            raise ValueError(f"max_rate must be > 0, got {self.max_rate}.")
        if self.carrot_radius_m <= 0.0:
            raise ValueError(f"carrot_radius_m must be > 0, got {self.carrot_radius_m}.")
        if self.arena_radius <= 0.0:
            raise ValueError(f"arena_radius must be > 0, got {self.arena_radius}.")
