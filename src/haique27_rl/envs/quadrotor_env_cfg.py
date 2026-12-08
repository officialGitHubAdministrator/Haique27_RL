"""MDP configuration: CTBR (collective thrust + body rates) quadrotor.

Follows Dionigi et al., "The Power of Input" (arXiv:2410.07686):

* observation (19) : position error in body frame (3)
                     + rotation matrix world<-body (9, row major)
                     + body angular velocity (3)
                     + previous action (4: df, omega_cmd / rate_scale)
* action (4)       : [df, omega_x_cmd, omega_y_cmd, omega_z_cmd]
                     f_cmd <- clip(f_cmd + df * m * g * dt, 0, tw * m * g)
* thrust is integral, which rejects constant disturbances.
"""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

try:
    from isaaclab_physx.physics import PhysxCfg
except ImportError:
    from isaaclab.sim import PhysxCfg

from isaaclab_tasks.utils import PresetCfg


def _flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# Observation ablation switches.  Defaults reproduce the v2 19-D body-frame input
# without the integral term:
#   e_b(3), d_feat(1), g_b(3), [cos dpsi, sin dpsi](2), omega_b(3), v_b(3), u_cmd_prev(4)
_HISTORY_LEN = max(1, int(os.getenv("HAIQUE_HISTORY_LEN", "1")))
_USE_BODY = _flag("HAIQUE_OBS_BODY", "1")
_USE_DFEAT = _flag("HAIQUE_OBS_DFEAT", "1")
_USE_GRAV_YAW = _flag("HAIQUE_OBS_GRAV_YAW", "1")
_USE_QUAT = _flag("HAIQUE_OBS_QUAT", "0")
_USE_YAW = _flag("HAIQUE_OBS_YAW", "1")
_USE_VEL = _flag("HAIQUE_OBS_VEL", "1")
_USE_OMEGA = _flag("HAIQUE_OBS_OMEGA", "1")
_USE_INTEGRAL = _flag("HAIQUE_OBS_INTEGRAL", "0")
_USE_LEAK = _flag("HAIQUE_OBS_LEAK", "0")


def _frame_obs_dim() -> int:
    n = 3  # position error vector
    if _USE_DFEAT:
        n += 1
    if _USE_INTEGRAL:
        n += 3
    if _USE_QUAT:
        n += 4
    elif _USE_BODY and _USE_GRAV_YAW:
        n += 3
        if _USE_YAW:
            n += 2
    else:
        n += 9  # rotation matrix
    if _USE_OMEGA:
        n += 3
    if _USE_VEL:
        n += 3
    n += 4  # previous command
    return n


_FRAME_OBS_DIM = _frame_obs_dim()


@configclass
class QuadrotorPhysicsCfg(PresetCfg):
    default: PhysxCfg = PhysxCfg()


_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets"
_QUAD_URDF = str(_ASSET_DIR / "haique27.urdf")


@configclass
class QuadrotorSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    drone: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Drone",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=_QUAD_URDF,
            fix_base=False,
            merge_fixed_joints=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.2), joint_pos={}, joint_vel={}
        ),
        actuators={},
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class QuadrotorHoverEnvCfg(DirectRLEnvCfg):
    # ---------------------------------------------------------------- timing
    decimation = 4                     # 200 Hz physics -> 50 Hz control
    episode_length_s = 10.0
    action_space = 4
    # history_len: stack the last H frames; frame_obs_dim is the per-frame size.
    history_len: int = _HISTORY_LEN
    use_body: bool = _USE_BODY
    use_dfeat: bool = _USE_DFEAT
    use_grav_yaw: bool = _USE_GRAV_YAW
    use_quat: bool = _USE_QUAT
    use_yaw: bool = _USE_YAW
    use_velocity: bool = _USE_VEL
    use_omega: bool = _USE_OMEGA
    use_integral: bool = _USE_INTEGRAL
    use_leak: bool = _USE_LEAK
    frame_obs_dim: int = _FRAME_OBS_DIM
    observation_space = _HISTORY_LEN * _FRAME_OBS_DIM
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 200.0,
        render_interval=4,
        physics=QuadrotorPhysicsCfg(),
    )

    scene: QuadrotorSceneCfg = QuadrotorSceneCfg(
        num_envs=int(os.getenv("HAIQUE_NUM_ENVS", "4096")),
        env_spacing=3.0,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    # ---------------------------------------------------------------- vehicle
    mass: float = 1.2
    # Haique27 7-inch airframe (295 mm diagonal, 7-inch props)
    inertia_xx: float = 0.004102
    inertia_yy: float = 0.005349
    inertia_zz: float = 0.007406
    arm_length: float = 0.1475
    rotor_radius: float = 0.0889
    thrust_to_weight: float = 3.0      # max thrust / weight
    thrust_exponent: float = 2.0       # deployment only: tau = (f / f_max) ** (1/exp)

    # action scaling
    thrust_action_gain: float = 0.5    # n = 1 + gain * a0 (hover at a0 = 0)
    rate_action_scale: float = 1.0     # rad/s per unit action
    max_body_rate: float = 3.0         # rad/s clip

    # PX4-like body-rate loop
    rate_kp: float = 0.06
    rate_ki: float = 0.003
    rate_kd: float = 0.0
    rate_i_limit: float = 0.10
    rate_cmd_tau: float = 0.020
    gyro_tau: float = 0.005
    max_torque: float = 2.0

    # ---------------------------------------------------------------- motor / aero
    motor_tau: float = 0.030
    drag_linear: float = 0.12
    drag_quadratic: float = 0.02
    # divide thrust by cos(tilt) so horizontal manoeuvres do not lose altitude
    enable_tilt_compensation: bool = True
    # pure-policy mode: no low-level altitude / position assistance
    enable_altitude_trim: bool = False
    alt_kp: float = 4.0           # N per metre
    alt_kd: float = 2.0           # N per (m/s)
    trim_ki: float = 1.0          # 1/s
    trim_limit: float = 0.60      # fraction of m*g
    # low-level horizontal position hold (disabled for pure policy)
    enable_pos_hold: bool = False
    pos_hold_kp: float = 2.5      # N per metre
    pos_hold_kd: float = 3.0      # N per (m/s)
    pos_hold_limit: float = 0.40  # fraction of m*g
    # integral of position error fed to the policy (pure-policy integral action)
    integral_limit: float = 0.50  # metres * second

    # ---------------------------------------------------------------- ground effect
    enable_ground_effect: bool = True
    rotor_radius: float = 0.0889
    ground_effect_max: float = 1.5

    # ---------------------------------------------------------------- mission
    hover_height: float = 1.2
    init_xy_range: float = float(os.getenv("HAIQUE_INIT_XY", "0.3"))
    init_z_range: float = float(os.getenv("HAIQUE_INIT_Z", "0.10"))
    waypoint_radius: float = float(os.getenv("HAIQUE_WAYPOINT", "0.0"))
    # when waypoint tracking, aim the nose at the target; otherwise hold yaw 0
    yaw_to_target: bool = _flag("HAIQUE_YAW_TO_TARGET", "1")

    # ---------------------------------------------------------------- reward
    w_pos: float = 5.0
    w_progress: float = 60.0
    w_pos_lin: float = 0.8
    w_z: float = 3.0
    w_vz: float = 1.0
    w_vel: float = 0.5
    w_att: float = 0.2
    w_rate: float = 0.02
    w_yaw: float = 0.2
    w_yaw_track: float = float(os.getenv("HAIQUE_YAW_TRACK", "0.5"))  # 1 - cos(dpsi)
    w_smooth: float = 0.10
    # damping terms to suppress hover attitude oscillation
    w_tilt: float = 0.8
    w_body_rate: float = 0.03
    w_cmd: float = 0.01
    r_alive: float = 0.005
    crash_penalty: float = 10.0
    reward_scale: float = 0.1
    sigma_pos: float = 0.15
    sigma_vel: float = 0.25
    sigma_att: float = 0.10

    # ---------------------------------------------------------------- safety
    min_height: float = 0.15
    max_height: float = 3.0
    max_tilt: float = 1.047
    max_xy: float = 5.0
    max_body_rate_guard: float = 12.0

    # ---------------------------------------------------------------- domain randomization
    enable_dr: bool = _flag("HAIQUE_DR")
    randomize_mass: bool = True
    randomize_inertia: bool = True
    mass_lo: float = 0.5
    mass_hi: float = 2.0
    inertia_lo: float = 0.5
    inertia_hi: float = 2.0
    tw_lo: float = 2.0
    tw_hi: float = 4.5
    # actual thrust produced per command (motor/prop/battery variation)
    thrust_gain_lo: float = 0.8
    thrust_gain_hi: float = 1.2
    rate_gain_range: float = 0.30
    dr_scale: float = float(os.getenv("HAIQUE_DR_SCALE", "1.0"))
    dr_scale_min: float = 0.25
    dr_ramp_steps: int = int(os.getenv("HAIQUE_DR_RAMP", "0"))

    enable_delay: bool = _flag("HAIQUE_DELAY")
    max_delay_steps: int = 2

    # ---------------------------------------------------------------- wind (OU)
    enable_wind: bool = _flag("HAIQUE_WIND")
    wind_sigma: float = 1.5
    wind_theta: float = 0.5

    # ---------------------------------------------------------------- sensors
    enable_obs_noise: bool = _flag("HAIQUE_NOISE")
    noise_pos: float = 0.010
    noise_vel: float = 0.020
    noise_rate: float = 0.010
    noise_quat: float = 0.005
    enable_sensor_delay: bool = _flag("HAIQUE_SENSOR_DELAY")
    max_obs_delay_steps: int = 2
