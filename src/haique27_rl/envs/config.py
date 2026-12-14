"""Frozen configuration for the Haique27 3-layer hierarchical decoupled RL flight controller."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEG2RAD: float = math.pi / 180.0
RAD2DEG: float = 180.0 / math.pi

ACTION_DIM: int = 4  # [delta_p_n, delta_q_n, delta_r_n, delta_T_n] in [-1, 1]
STATE_HISTORY_FRAMES: int = 4  # 4 frames spanning 30 ms (proven in report.md)
ACTOR_FRAME_DIM: int = 12  # [g_body(3), omega(3), e_omega(3), T_ref_norm(1), e_z(1), v_z(1)]
CRITIC_ACTION_HISTORY: int = 4
CRITIC_FRAME_DIM: int = 19  # [q(4), g(3), omega(3), v_body(3), e_omega(3), e_p_body(3)]
# 4*19 (76) + 4*4 (16) + a_exec(4) + [F_ext_b(3), tau_ext_b(3)] (6) + DR(10) = 112
CRITIC_DIM: int = (
    STATE_HISTORY_FRAMES * CRITIC_FRAME_DIM
    + CRITIC_ACTION_HISTORY * ACTION_DIM
    + ACTION_DIM
    + 6
    + 10
)


def actor_obs_dim(action_history: int = 2) -> int:
    return STATE_HISTORY_FRAMES * ACTOR_FRAME_DIM + ACTION_DIM * int(action_history)


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def urdf_path() -> Path:
    return project_root() / "assets" / "urdf" / "haique27.urdf"


@dataclass
class PowertrainConfig:
    """Haique27 URDF rigid-body & nonlinear throttle-to-thrust powertrain parameters."""

    mass_nom: float = 0.974  # kg (haique27.urdf: 450g airframe + 278g bottom Jetson + 246g top battery)
    inertia_nom: tuple[float, float, float] = (0.003889, 0.004482, 0.006726)  # kg*m^2 (Steiner composite at CoM)
    gravity: float = 9.81
    motor_lx: float = 0.104298  # m
    motor_ly: float = 0.104298  # m
    yaw_torque_coeff: float = 0.022  # m
    motor_f_min: float = 0.05  # N
    motor_f_max: float = 7.50  # N -> T_max_nom = 30.0 N (T/W = 3.14 on 0.974 kg)
    # Nonlinear throttle-thrust mapping f = f_min + (f_max - f_min) * u^gamma (Proposal 2.1a)
    thrust_exponent_nom: float = 1.90
    motor_tau_nom: float = 0.025  # s (25 ms ESC/motor first-order lag)
    # Optional path to bench-measured calibration JSON overriding nominal powertrain curves
    calibration_table_path: str | None = None
    # Aerodynamic drag & rotor blade-flapping coupling
    drag_linear: float = 0.15
    drag_quadratic: float = 0.04
    flap_torque_coeff: float = 0.008
    rot_damping_xy: float = 0.0012
    rot_damping_z: float = 0.0020
    cross_aero_coeff: float = 0.0015


@dataclass
class OuterLoopConfig:
    """Agile PX4-style Sqrt-P cascade SE(3) outer controller + unprivileged Velocity DOB (100 Hz)."""

    # Sqrt-P position -> velocity cascade (eliminates linear-PD exponential crawl & overshoot)
    kp_pos_xy: float = 2.7  # 1/s -> linear near-target pos->vel gain
    kv_xy: float = 7.2  # 1/s -> high-damping velocity loop (0-2 cm overshoot on hard sprints!)
    v_max_xy: float = 6.0  # m/s -> agile horizontal cruise speed
    a_brake_xy: float = 4.5  # m/s^2 -> accounts for 45-deg attitude flip-around time -> dead-stop braking!
    # Unprivileged 3D Velocity Disturbance Observer (XY wind+drag + Z mass/battery-sag, outdoor-tuned LPF)
    dob_gain_xy: float = 2.0  # 1/s -> 0.50 s time constant (smooth against outdoor GPS/baro noise)
    dob_limit_m_s2: float = 5.0  # m/s^2 -> cancels up to ~5 N steady horizontal wind
    dob_gain_z: float = 2.0  # 1/s -> 0.50 s vertical sag/mass observer (zero Z droop under battery sag!)
    dob_limit_z_m_s2: float = 5.0  # m/s^2 -> cancels up to +/-50% vertical mass/battery mismatch
    dob_lpf_alpha: float = 0.12  # 100 Hz output LPF (tau ~ 0.08 s) rejecting outdoor GPS/baro velocity noise
    # Gentle near-target residual integral (clears sub-deg EKF2 tilt-bias droop)
    ki_xy: float = 1.60  # 1/s^3
    int_xy_limit_m_s2: float = 2.0  # m/s^2
    # Vertical Sqrt-P cascade
    kp_pos_z: float = 2.6  # 1/s
    kv_z: float = 6.2  # 1/s -> near-target omega_n=4.01 rad/s, zeta=0.77
    v_max_z: float = 3.5  # m/s
    a_brake_z: float = 4.8  # m/s^2
    # Agile attitude & acceleration envelope (Haique27 T/W = 2.55 -> 45 deg hover uses only 55.5% thrust!)
    max_tilt_deg: float = 45.0
    acc_z_min: float = -5.5  # m/s^2
    acc_z_max: float = 8.5  # m/s^2
    kr_att: tuple[float, float, float] = (9.5, 9.5, 4.5)  # rad/s per rad (tau_att = 0.105 s)
    omega_ref_clip_rad_s: tuple[float, float, float] = (4.0, 4.0, 2.2)  # 229 deg/s RP, 126 deg/s Yaw


@dataclass
class FlightControllerConfig:
    """500 Hz inner body-rate PID + bounded CTBR residual interface + safety clamps."""

    # RL residual authority around outer-loop nominal (omega_ref, T_ref)
    residual_rate_deg_s: tuple[float, float, float] = (45.0, 45.0, 30.0)
    residual_thrust_frac: float = 0.35  # +/-35% of m_nom * g (handles +/-15% mass + +/-10% thrust DR + gusts)
    # Flight-controller hard safety gates (Proposal Innovation 1)
    rate_cmd_clip_deg_s: float = 240.0
    action_lpf_cutoff_hz: float = 0.0  # disabled: CAPS + 2nd-order jerk achieves smooth output with zero phase lag
    thrust_min_frac: float = 0.20  # fraction of m_nom * g
    thrust_max_frac: float = 0.85  # fraction of 4 * motor_f_max (keeps 15% torque authority)
    max_delay_steps: int = 4  # supports 0, 1, 2, 3 steps (0-30 ms)

    # 500 Hz body-rate PID (verified in rate ablation)
    rate_kp: tuple[float, float, float] = (0.082, 0.107, 0.104)
    rate_ki: tuple[float, float, float] = (0.200, 0.260, 0.200)
    rate_kd: tuple[float, float, float] = (0.0010, 0.0013, 0.0005)
    rate_i_limit: tuple[float, float, float] = (0.25, 0.25, 0.20)
    rate_d_tau: float = 0.008


@dataclass
class SensorNoiseConfig:
    """PX4/EKF2 realistic sensor noise & bias model (inherited from report.md)."""

    enable: bool = True
    gyro_white_deg_s: float = 0.50
    gyro_bias_init_deg_s: float = 0.50
    gyro_bias_rw_deg_s_sqrt_s: float = 0.05
    tilt_white_deg: float = 0.60
    tilt_bias_deg: float = 0.50
    yaw_bias_init_deg: float = 5.0
    yaw_drift_rate_deg_s: float = 0.80
    yaw_white_deg: float = 0.80
    pos_white_m: float = 0.035  # outdoor GPS + baro/rangefinder noise
    pos_bias_m: float = 0.030
    vel_white_m_s: float = 0.10
    vel_bias_m_s: float = 0.06


@dataclass
class ScalingConfig:
    """Fixed physical scaling constants (no RunningMeanStd drift)."""

    omega_scale_rad_s: float = 1.5
    vel_scale_m_s: float = 3.0
    vz_scale_m_s: float = 2.0
    pos_scale_m: float = 2.0
    ez_scale_m: float = 1.0
    force_scale_n: float = 5.0
    torque_scale_nm: float = 0.2
    mass_dr_scale: float = 0.20
    inertia_dr_scale: float = 0.25
    thrust_dr_scale: float = 0.15
    com_dr_scale_m: float = 0.012
    tau_dr_scale: float = 0.40
    delay_dr_scale: float = 3.0


@dataclass
class DomainRandAndDisturbanceConfig:
    """Full DR & composite disturbance ranges (Proposal Pages 6, 9)."""

    enable_dr: bool = True
    dr_scale_start: float = 1.0
    dr_ramp_steps: int = 0  # env steps to ramp dr_scale from dr_scale_start -> 1.0

    # Physical parameter DR (full scale = 1.0)
    mass_scale_range: tuple[float, float] = (0.85, 1.15)  # +/-15%
    inertia_scale_range: tuple[float, float] = (0.80, 1.20)  # +/-20%
    thrust_coeff_range: tuple[float, float] = (0.90, 1.10)  # +/-10%
    motor_asym_range: tuple[float, float] = (0.94, 1.06)  # +/-6% independent per-motor efficiency asymmetry
    battery_sag_rate_range: tuple[float, float] = (0.0, 0.0167)  # up to ~20% slow voltage sag (->0.80x) over 12s
    thrust_exp_range: tuple[float, float] = (1.75, 2.05)  # nonlinear thrust curve variation
    motor_tau_range_s: tuple[float, float] = (0.020, 0.035)  # 20-35 ms
    com_offset_xy_m: float = 0.012  # +/-12 mm (real velcro battery strap offset tolerance)
    com_offset_z_m: float = 0.006  # +/-6 mm
    aero_scale_range: tuple[float, float] = (0.70, 1.30)  # +/-30% drag & flapping
    delay_steps_choices: tuple[int, ...] = (0, 1, 2, 3)  # 0, 10, 20, 30 ms real UART/DDS jitter

    # Composite external disturbances (stronger outdoor wind + gusts + force pushes + torque impulses)
    enable_disturbances: bool = True
    wind_const_max_n: float = 3.5  # outdoor steady crosswind up to 3.5 N (~36% of 0.974 kg weight)
    wind_ou_sigma_n: float = 1.2  # outdoor OU gust intensity
    wind_ou_theta: float = 1.5  # 1/s mean reversion
    force_push_prob: float = 0.50  # 50% episodes get 1-2 force pushes
    force_push_range_n: tuple[float, float] = (3.0, 5.5)  # 0.25-0.46g push
    force_push_dur_range_s: tuple[float, float] = (0.20, 0.40)
    torque_pulse_prob: float = 0.60
    torque_pulse_accel_base_deg_s2: float = 800.0  # matches Proposal S6 / report.md
    torque_pulse_scale_range: tuple[float, float] = (0.50, 1.00)
    torque_pulse_dur_s: float = 0.10


@dataclass
class RewardConfig:
    """Multi-scale rate tracking + multi-scale vertical/hover settling + smoothness reward."""

    w_rate_fine: float = 0.60
    s_rate_fine_deg_s: float = 8.0
    w_rate_coarse: float = 0.40
    s_rate_coarse_deg_s: float = 35.0
    w_rate_lin: float = 0.30
    # Flight-mode multi-scale vertical tracking & tight dead-stop hover settling (balanced 1:1 with rate tracking!)
    w_z_fine: float = 0.65
    s_z_fine_m: float = 0.07
    w_z_coarse: float = 0.55
    s_z_coarse_m: float = 0.80
    w_z_lin: float = 0.60
    w_hover_settle: float = 0.65
    s_settle_pos_m: float = 0.12
    s_settle_vel_m_s: float = 0.12
    w_pos_coarse: float = 0.25
    s_pos_coarse_m: float = 1.50
    # Regularization & safety (enhanced 1st+2nd order smoothness for quiet/cool 7-inch motors; a_3 exempt from mag)
    w_action_smooth: float = 0.30
    w_action_jerk: float = 0.15
    w_action_mag: float = 0.008
    w_ang_acc: float = 0.020
    s_ang_acc_deg_s2: float = 800.0
    w_motor_sat: float = 0.05
    r_alive: float = 0.10
    early_termination_penalty: float = 10.0


@dataclass
class TimingAndSafetyConfig:
    physics_dt: float = 0.002  # 500 Hz
    decimation: int = 5  # 100 Hz policy
    episode_length_s: float = 12.0  # 1200 policy steps
    init_z_m: float = 2.5
    init_rp_deg: float = 3.0
    init_yaw_deg: float = 180.0
    min_z_m: float = 0.20
    max_z_m: float = 15.0
    max_xy_m: float = 15.0  # relative to min(dist to target, dist to origin)
    max_tilt_deg: float = 78.0
    diverge_rate_deg_s: float = 280.0
    diverge_hold_s: float = 0.20


@dataclass
class TaskMixConfig:
    """Per-episode task mix probabilities across stages 1/2/3."""

    # Mode weights: [hover_dist, p2p_waypoints, smooth_traj_dwell, bench_rate]
    prob_hover_dist: float = 0.20
    prob_p2p_waypoints: float = 0.45
    prob_smooth_traj: float = 0.25
    prob_bench_rate: float = 0.10
    # Waypoint & trajectory bounds (agile high-speed P2P & trajectories)
    wp_xy_radius_m: float = 4.5
    wp_z_range_m: tuple[float, float] = (0.9, 3.8)
    wp_dwell_range_s: tuple[float, float] = (2.8, 3.8)
    traj_radius_range_m: tuple[float, float] = (1.2, 2.8)
    traj_speed_range_m_s: tuple[float, float] = (1.2, 4.5)
    traj_move_s: float = 4.0
    traj_dwell_s: float = 3.0
    bench_max_rate_deg_s: float = 60.0
    bench_max_tilt_deg: float = 50.0


@dataclass
class PPOConfig:
    actor_hidden_dims: tuple[int, ...] = (256, 128)
    critic_hidden_dims: tuple[int, ...] = (256, 128)
    activation: str = "elu"
    obs_normalization: bool = False
    init_noise_std: float = 0.25
    learning_rate: float = 3.0e-4
    schedule: str = "fixed"  # prevents adaptive LR from exploding 33x to 0.01 on large 512-env batches
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.20
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    entropy_coef: float = 0.001
    desired_kl: float = 0.01
    max_grad_norm: float = 0.5
    num_envs: int = 512
    num_steps_per_env: int = 32  # proven high-update-rate rollout (16,384 steps/iter)
    clip_actions: float = 1.0
    save_interval: int = 100
    # CAPS (Conditioning for Action Policy Smoothness) + exact FLU Left-Right & Front-Back mirror symmetry
    caps_temporal_coef: float = 0.40
    caps_spatial_coef: float = 0.25
    caps_spatial_std: float = 0.03
    caps_symmetry_coef: float = 0.25
    # Stage iteration budgets (512 * 32 = 16,384 transitions/iter)
    stage1_iters: int = 300  # 4.92M steps (Baseline: zero wind/DR stable hover + P2P + bench)
    stage2_iters: int = 520  # 8.52M steps (DR + Disturbance Rejection)
    stage3_iters: int = 450  # 7.37M steps (Random Waypoints + Smooth Traj + P2P Stable Hover)


@dataclass
class HierarchicalConfig:
    """Complete frozen configuration for Haique27 three-layer hierarchical RL system."""

    spec_version: str = "hierarchical_v3.3_real974g_sym_caps"
    action_history: int = 2  # inherited from report.md A4_B2 (lowest RMSE & variance, OOD delay robust)
    powertrain: PowertrainConfig = field(default_factory=PowertrainConfig)
    outer_loop: OuterLoopConfig = field(default_factory=OuterLoopConfig)
    fc: FlightControllerConfig = field(default_factory=FlightControllerConfig)
    sensor_noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    dr: DomainRandAndDisturbanceConfig = field(default_factory=DomainRandAndDisturbanceConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    timing: TimingAndSafetyConfig = field(default_factory=TimingAndSafetyConfig)
    task_mix: TaskMixConfig = field(default_factory=TaskMixConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    @property
    def policy_dt(self) -> float:
        return self.timing.physics_dt * self.timing.decimation

    @property
    def episode_steps(self) -> int:
        return int(round(self.timing.episode_length_s / self.policy_dt))

    @property
    def actor_dim(self) -> int:
        return actor_obs_dim(self.action_history)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        s = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def for_stage(cls, stage: int, action_history: int = 2) -> HierarchicalConfig:
        """Build preset config for training stage 1 (baseline), 2 (DR+dist), or 3 (waypoints+traj)."""
        cfg = cls(action_history=action_history)
        if stage == 1:
            # Baseline: zero wind, zero DR/disturbance/noise — first learn stable hover + nominal P2P & bench rate
            cfg.dr.enable_dr = False
            cfg.dr.enable_disturbances = False
            cfg.sensor_noise.enable = False
            cfg.task_mix.prob_hover_dist = 0.30
            cfg.task_mix.prob_p2p_waypoints = 0.35
            cfg.task_mix.prob_smooth_traj = 0.10
            cfg.task_mix.prob_bench_rate = 0.25
        elif stage == 2:
            # DR + strong disturbance rejection with smooth ramp from 0.25 -> 1.0 over 3M env steps
            cfg.dr.enable_dr = True
            cfg.dr.enable_disturbances = True
            cfg.dr.dr_scale_start = 0.25
            cfg.dr.dr_ramp_steps = 3_000_000
            cfg.sensor_noise.enable = True
            cfg.task_mix.prob_hover_dist = 0.35
            cfg.task_mix.prob_p2p_waypoints = 0.35
            cfg.task_mix.prob_smooth_traj = 0.10
            cfg.task_mix.prob_bench_rate = 0.20
        elif stage == 3:
            # Full random waypoints + smooth trajectories + hover + bench at full DR & disturbance
            cfg.dr.enable_dr = True
            cfg.dr.enable_disturbances = True
            cfg.dr.dr_scale_start = 1.0
            cfg.dr.dr_ramp_steps = 0
            cfg.sensor_noise.enable = True
            cfg.task_mix.prob_hover_dist = 0.20
            cfg.task_mix.prob_p2p_waypoints = 0.35
            cfg.task_mix.prob_smooth_traj = 0.25
            cfg.task_mix.prob_bench_rate = 0.20
        else:
            raise ValueError(f"Unknown stage={stage}; expected 1, 2, or 3.")
        return cfg

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HierarchicalConfig:
        def _build(dc_cls, sub):
            if sub is None:
                return dc_cls()
            kwargs = {}
            for f in dataclasses.fields(dc_cls):
                if f.name in sub:
                    val = sub[f.name]
                    if isinstance(val, list) and "tuple" in str(f.type):
                        val = tuple(val)
                    kwargs[f.name] = val
            return dc_cls(**kwargs)

        return cls(
            spec_version=data.get("spec_version", "hierarchical_v1.0"),
            action_history=int(data.get("action_history", 2)),
            powertrain=_build(PowertrainConfig, data.get("powertrain")),
            outer_loop=_build(OuterLoopConfig, data.get("outer_loop")),
            fc=_build(FlightControllerConfig, data.get("fc")),
            sensor_noise=_build(SensorNoiseConfig, data.get("sensor_noise")),
            scaling=_build(ScalingConfig, data.get("scaling")),
            dr=_build(DomainRandAndDisturbanceConfig, data.get("dr")),
            reward=_build(RewardConfig, data.get("reward")),
            timing=_build(TimingAndSafetyConfig, data.get("timing")),
            task_mix=_build(TaskMixConfig, data.get("task_mix")),
            ppo=_build(PPOConfig, data.get("ppo")),
        )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "HierarchicalConfig":
        """Load stage preset & override fields cleanly from a YAML file in configs/env/."""
        import yaml

        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        stage = int(raw.get("stage", 3))
        action_history = int(raw.get("action_history", 2))
        cfg = cls.for_stage(stage, action_history=action_history)
        merged = cfg.to_dict()
        for k, v in raw.items():
            if k in ("stage",):
                continue
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            elif k in merged:
                merged[k] = v
        return cls.from_dict(merged)
