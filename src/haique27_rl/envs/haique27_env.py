"""Isaac Lab 3.0 DirectRLEnv for Haique27 three-layer hierarchical decoupled RL control."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv

from haique27_rl.utils.math_utils import (
    quat_from_euler_xyz_wxyz,
    rot_matrix_from_quat_wxyz,
    rotate_body_to_world,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

from haique27_rl.envs.config import ACTION_DIM, DEG2RAD, RAD2DEG, HierarchicalConfig
from haique27_rl.dynamics.rate_controller import HierarchicalFlightController
from haique27_rl.envs.haique27_env_cfg import HierarchicalEnvCfg
from haique27_rl.utils.obs_adapter import HierarchicalObsAdapter
from haique27_rl.dynamics.outer_loop import GeometricOuterLoop
from haique27_rl.dynamics.trajectory import (
    MODE_BENCH_RATE,
    MODE_HOVER_DIST,
    MODE_P2P_WAYPOINTS,
    MODE_SMOOTH_TRAJ,
    MultiTaskReferenceGenerator,
)


@dataclass
class EvalScenarioSpec:
    """Deterministic replay specification for bench (Proposal Page-9 KPIs) & flight evaluation."""

    scenario_id: str
    group: str  # "B1".."B4", "F1".."F5"
    label: str
    is_bench: bool
    duration_s: float
    init_pos: tuple[float, float, float]
    init_rpy_deg: tuple[float, float, float]
    mass_scale: float = 1.0
    inertia_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    thrust_coeff: float = 1.0
    thrust_exp: float = 1.90
    motor_tau: float = 0.025
    com_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    aero_scale: float = 1.0
    delay_steps: int = 0
    # Precomputed per-step trajectories (T, 3) / (T,) attached at runtime
    pos_ref_traj: np.ndarray | None = None
    vel_ref_traj: np.ndarray | None = None
    acc_ref_traj: np.ndarray | None = None
    yaw_ref_traj: np.ndarray | None = None
    bench_omega_traj: np.ndarray | None = None
    ext_force_w_traj: np.ndarray | None = None
    ext_torque_b_traj: np.ndarray | None = None
    noise_seed: int = 1001
    meta: dict[str, Any] | None = None


class HierarchicalFlightEnv(DirectRLEnv):
    """Three-layer decoupled environment: Geometric Outer Loop -> 100 Hz RL CTBR -> 500 Hz FC & Powertrain."""

    cfg: HierarchicalEnvCfg

    def __init__(self, cfg: HierarchicalEnvCfg, render_mode: str | None = None, **kwargs):
        self.h_cfg = (
            HierarchicalConfig.from_dict(cfg.h_cfg_dict)
            if cfg.h_cfg_dict is not None
            else HierarchicalConfig()
        )
        super().__init__(cfg, render_mode, **kwargs)

        self.drone: Articulation = self.scene["drone"]
        self.policy_dt = self.h_cfg.policy_dt
        self.phys_dt = self.h_cfg.timing.physics_dt
        self.t_nom = self.h_cfg.powertrain.mass_nom * self.h_cfg.powertrain.gravity
        self.t_max_nom = 4.0 * self.h_cfg.powertrain.motor_f_max

        base_seed = int(cfg.seed if cfg.seed is not None else 11)
        self._dr_gen = torch.Generator(device=self.device).manual_seed(base_seed * 2027 + 31)
        self._noise_gen = torch.Generator(device=self.device).manual_seed(base_seed * 3037 + 53)

        self.ref_gen = MultiTaskReferenceGenerator(self.h_cfg, self.num_envs, self.device, seed=base_seed)
        self.outer_loop = GeometricOuterLoop(self.h_cfg, self.num_envs, self.device)
        self.fc = HierarchicalFlightController(self.h_cfg, self.num_envs, self.device)
        self.obs_adapter = HierarchicalObsAdapter(
            self.h_cfg,
            self.num_envs,
            self.device,
            enable_sensor_noise=cfg.enable_sensor_noise,
        )

        self._ext_force_buf = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._ext_torque_buf = torch.zeros(self.num_envs, 1, 3, device=self.device)

        # Active step nominal commands from outer loop (or bench mode)
        self.omega_ref = torch.zeros(self.num_envs, 3, device=self.device)
        self.thrust_ref = torch.full((self.num_envs,), self.t_nom, device=self.device)
        self._omega_ref_active = torch.zeros(self.num_envs, 3, device=self.device)

        # Shared altitude hold integral used ONLY in bench mode (pure rate testing)
        self._bench_alt_int = torch.zeros(self.num_envs, device=self.device)
        self._bench_z_ref = torch.full((self.num_envs,), self.h_cfg.timing.init_z_m, device=self.device)

        # Per-episode DR tensors
        self.mass_scale = torch.ones(self.num_envs, device=self.device)
        self.inertia_scale = torch.ones(self.num_envs, 3, device=self.device)
        self.thrust_coeff = torch.ones(self.num_envs, device=self.device)
        self.motor_asym = torch.ones(self.num_envs, 4, device=self.device)
        self.battery_sag_rate = torch.zeros(self.num_envs, device=self.device)
        self.thrust_exp = torch.full((self.num_envs,), self.h_cfg.powertrain.thrust_exponent_nom, device=self.device)
        self.motor_tau = torch.full((self.num_envs,), self.h_cfg.powertrain.motor_tau_nom, device=self.device)
        self.com_offset = torch.zeros(self.num_envs, 3, device=self.device)
        self.aero_scale = torch.ones(self.num_envs, device=self.device)
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._mass_nominal: torch.Tensor | None = None
        self._inertia_nominal: torch.Tensor | None = None
        self._torque_scale_fallback: bool = False

        # Composite external disturbances (wind + OU gust + force push + torque impulse)
        self._wind_const = torch.zeros(self.num_envs, 3, device=self.device)
        self._wind_ou = torch.zeros(self.num_envs, 3, device=self.device)
        self._fpush_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._fpush_t0 = torch.zeros(self.num_envs, device=self.device)
        self._fpush_t1 = torch.zeros(self.num_envs, device=self.device)
        self._fpush_vec = torch.zeros(self.num_envs, 3, device=self.device)

        self._tpulse_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._tpulse_t0 = torch.zeros(self.num_envs, device=self.device)
        self._tpulse_t1 = torch.zeros(self.num_envs, device=self.device)
        self._tpulse_vec = torch.zeros(self.num_envs, 3, device=self.device)

        self.ext_force_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.ext_torque_body = torch.zeros(self.num_envs, 3, device=self.device)

        # Reward / termination trackers
        self._prev2_action = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self._prev_action = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self._curr_action = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self._has_prev_step = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._has_prev2_step = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_omega_true = torch.zeros(self.num_envs, 3, device=self.device)
        self._diverge_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._diverge_limit = max(1, int(round(self.h_cfg.timing.diverge_hold_s / self.policy_dt)))
        self._diverge_rad = self.h_cfg.timing.diverge_rate_deg_s * DEG2RAD
        self._min_cos_tilt = math.cos(self.h_cfg.timing.max_tilt_deg * DEG2RAD)

        self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reset_q_wxyz = torch.zeros(self.num_envs, 4, device=self.device)
        self._reset_q_wxyz[:, 0] = 1.0
        self._reset_pos_local = torch.zeros(self.num_envs, 3, device=self.device)

        self._substep_counter = 0
        self._substep_motor_sat_sum = torch.zeros(self.num_envs, device=self.device)
        self.last_motor_sat_frac = torch.zeros(self.num_envs, device=self.device)
        self.last_failure_code = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_telemetry: dict[str, torch.Tensor] = {}

        self._total_env_steps = 0
        self._ep_sums = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in ("rate", "pos_settle", "smooth", "ang_acc", "motor_sat", "alive", "crash", "total")
        }
        # Episode-level physical tracking error accumulators logged to TensorBoard (Metrics/*)
        self._ep_steps = torch.zeros(self.num_envs, device=self.device)
        self._ep_rate_err_sum = torch.zeros(self.num_envs, device=self.device)
        self._ep_flight_steps = torch.zeros(self.num_envs, device=self.device)
        self._ep_flight_pos_err_sum = torch.zeros(self.num_envs, device=self.device)
        self._ep_flight_z_err_sum = torch.zeros(self.num_envs, device=self.device)
        self._ep_hover_steps = torch.zeros(self.num_envs, device=self.device)
        self._ep_hover_pos_err_sum = torch.zeros(self.num_envs, device=self.device)
        self._ep_hover_z_err_sum = torch.zeros(self.num_envs, device=self.device)
        self._last_hover_pos_err = 0.0
        self._last_hover_z_err = 0.0
        self._last_flight_pos_err = 0.0
        self._last_flight_z_err = 0.0

        # Deterministic evaluation replay storage
        self._eval_specs: list[EvalScenarioSpec] | None = None
        self._eval_pos_ref: torch.Tensor | None = None
        self._eval_vel_ref: torch.Tensor | None = None
        self._eval_acc_ref: torch.Tensor | None = None
        self._eval_yaw_ref: torch.Tensor | None = None
        self._eval_bench_omega: torch.Tensor | None = None
        self._eval_ext_force_w: torch.Tensor | None = None
        self._eval_ext_torque_b: torch.Tensor | None = None

    @staticmethod
    def _t(v: Any) -> torch.Tensor:
        return v.torch if hasattr(v, "torch") else v

    @staticmethod
    def failure_code_to_str(code: int) -> str:
        return {
            0: "none",
            1: "ground_contact",
            2: "ceiling_oob",
            3: "xy_oob",
            4: "excessive_tilt",
            5: "rate_divergence",
            6: "non_finite",
        }.get(int(code), f"unknown_{code}")

    def _current_dr_scale(self) -> float:
        dr = self.h_cfg.dr
        if not dr.enable_dr:
            return 0.0
        if dr.dr_ramp_steps <= 0:
            return 1.0
        frac = min(1.0, self._total_env_steps / float(dr.dr_ramp_steps))
        return dr.dr_scale_start + (1.0 - dr.dr_scale_start) * frac

    def set_eval_specs(self, specs: list[EvalScenarioSpec]) -> None:
        if len(specs) > self.num_envs:
            raise ValueError(f"Got {len(specs)} specs > num_envs={self.num_envs}")
        padded = list(specs)
        while len(padded) < self.num_envs:
            padded.append(specs[-1])
        self._eval_specs = padded

        max_t = self.h_cfg.episode_steps
        pos_r = torch.zeros(self.num_envs, max_t, 3, device=self.device)
        vel_r = torch.zeros(self.num_envs, max_t, 3, device=self.device)
        acc_r = torch.zeros(self.num_envs, max_t, 3, device=self.device)
        yaw_r = torch.zeros(self.num_envs, max_t, device=self.device)
        bom_r = torch.zeros(self.num_envs, max_t, 3, device=self.device)
        ef_r = torch.zeros(self.num_envs, max_t, 3, device=self.device)
        et_r = torch.zeros(self.num_envs, max_t, 3, device=self.device)

        for i, sp in enumerate(padded):
            pos_r[i, :, 0] = sp.init_pos[0]
            pos_r[i, :, 1] = sp.init_pos[1]
            pos_r[i, :, 2] = sp.init_pos[2]
            if sp.pos_ref_traj is not None:
                L = min(max_t, len(sp.pos_ref_traj))
                pos_r[i, :L] = torch.from_numpy(sp.pos_ref_traj[:L]).to(self.device)
                if L < max_t:
                    pos_r[i, L:] = pos_r[i, L - 1]
            if sp.vel_ref_traj is not None:
                L = min(max_t, len(sp.vel_ref_traj))
                vel_r[i, :L] = torch.from_numpy(sp.vel_ref_traj[:L]).to(self.device)
            if sp.acc_ref_traj is not None:
                L = min(max_t, len(sp.acc_ref_traj))
                acc_r[i, :L] = torch.from_numpy(sp.acc_ref_traj[:L]).to(self.device)
            if sp.yaw_ref_traj is not None:
                L = min(max_t, len(sp.yaw_ref_traj))
                yaw_r[i, :L] = torch.from_numpy(sp.yaw_ref_traj[:L]).to(self.device)
                if L < max_t:
                    yaw_r[i, L:] = yaw_r[i, L - 1]
            if sp.bench_omega_traj is not None:
                L = min(max_t, len(sp.bench_omega_traj))
                bom_r[i, :L] = torch.from_numpy(sp.bench_omega_traj[:L]).to(self.device)
            if sp.ext_force_w_traj is not None:
                L = min(max_t, len(sp.ext_force_w_traj))
                ef_r[i, :L] = torch.from_numpy(sp.ext_force_w_traj[:L]).to(self.device)
            if sp.ext_torque_b_traj is not None:
                L = min(max_t, len(sp.ext_torque_b_traj))
                et_r[i, :L] = torch.from_numpy(sp.ext_torque_b_traj[:L]).to(self.device)

        self._eval_pos_ref = pos_r
        self._eval_vel_ref = vel_r
        self._eval_acc_ref = acc_r
        self._eval_yaw_ref = yaw_r
        self._eval_bench_omega = bom_r
        self._eval_ext_force_w = ef_r
        self._eval_ext_torque_b = et_r
        self._noise_gen.manual_seed(int(specs[0].noise_seed) ^ 0x5A5A5A5A)

    def _read_sim_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_wxyz = xyzw_to_wxyz(self._t(self.drone.data.root_quat_w))
        pos_local = self._t(self.drone.data.root_pos_w) - self.scene.env_origins
        vel_w = self._t(self.drone.data.root_lin_vel_w)
        vel_b = self._t(self.drone.data.root_lin_vel_b)
        omega_b = self._t(self.drone.data.root_ang_vel_b)
        return q_wxyz, pos_local, vel_w, vel_b, omega_b

    def _update_disturbances_for_step(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if self.cfg.eval_mode and self._eval_ext_force_w is not None and self._eval_ext_torque_b is not None:
            st = self.episode_length_buf[env_ids].long().clamp(0, self.h_cfg.episode_steps - 1)
            self.ext_force_world[env_ids] = self._eval_ext_force_w[env_ids, st]
            self.ext_torque_body[env_ids] = self._eval_ext_torque_b[env_ids, st]
            return

        dr = self.h_cfg.dr
        s = self._current_dr_scale()
        if not dr.enable_disturbances or s <= 0.0:
            self.ext_force_world[env_ids] = 0.0
            self.ext_torque_body[env_ids] = 0.0
            return

        # Advance OU wind gust
        noise = torch.randn((env_ids.numel(), 3), device=self.device, generator=self._dr_gen)
        ou_cur = self._wind_ou[env_ids]
        ou_next = (
            ou_cur
            - dr.wind_ou_theta * ou_cur * self.policy_dt
            + (dr.wind_ou_sigma_n * s) * math.sqrt(2.0 * dr.wind_ou_theta * self.policy_dt) * noise
        )
        ou_next[:, 2] *= 0.4  # vertical gusts milder than horizontal wind
        self._wind_ou[env_ids] = ou_next

        t_now = self.episode_length_buf[env_ids].float() * self.policy_dt
        in_push = (
            self._fpush_active[env_ids]
            & (t_now >= self._fpush_t0[env_ids] - 1e-6)
            & (t_now < self._fpush_t1[env_ids] - 1e-6)
        )
        f_push = torch.where(in_push.unsqueeze(-1), self._fpush_vec[env_ids], torch.zeros_like(ou_next))
        # No wind force in bench mode (bench tests pure rotational disturbance)
        flight_mask = (~self.ref_gen.is_bench[env_ids]).float().unsqueeze(-1)
        self.ext_force_world[env_ids] = (self._wind_const[env_ids] + ou_next + f_push) * flight_mask

        in_tp = (
            self._tpulse_active[env_ids]
            & (t_now >= self._tpulse_t0[env_ids] - 1e-6)
            & (t_now < self._tpulse_t1[env_ids] - 1e-6)
        )
        self.ext_torque_body[env_ids] = torch.where(
            in_tp.unsqueeze(-1), self._tpulse_vec[env_ids], torch.zeros_like(ou_next)
        )

    # ------------------------------------------------------------------ step hooks
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._total_env_steps += self.num_envs
        a_clip = torch.clamp(actions, -1.0, 1.0)
        _, _, _, _, omega_true = self._read_sim_state()
        self._prev_omega_true.copy_(omega_true)
        self._omega_ref_active.copy_(self.omega_ref)

        self._prev2_action.copy_(self._prev_action)
        self._prev_action.copy_(self._curr_action)
        self._curr_action.copy_(a_clip)

        self.fc.push_ctbr_command(
            omega_ref=self.omega_ref,
            thrust_ref=self.thrust_ref,
            action_clipped=a_clip,
            is_bench=self.ref_gen.is_bench,
        )
        self.obs_adapter.record_issued_action(a_clip)
        self._substep_counter = 0
        self._substep_motor_sat_sum.zero_()

    def _apply_action(self) -> None:
        self._substep_counter += 1
        q_wxyz, pos_local, vel_w, vel_b, omega_true = self._read_sim_state()
        s = 1.0 if self.cfg.eval_mode else self._current_dr_scale()
        omega_meas = self.obs_adapter.sample_gyro(
            omega_true, dt=self.phys_dt, generator=self._noise_gen, dr_scale=s
        )

        # Bench-mode shared altitude hold so pure rotational tests stay airborne under +/-15% mass
        bench_t = None
        if bool(self.ref_gen.is_bench.any()):
            e_z = self._bench_z_ref - pos_local[:, 2]
            i_lim = 0.50 * self.t_nom
            self._bench_alt_int.copy_(
                torch.where(
                    self.ref_gen.is_bench,
                    torch.clamp(self._bench_alt_int + 2.5 * e_z * self.phys_dt, -i_lim, i_lim),
                    self._bench_alt_int,
                )
            )
            t_v = self.t_nom + 8.0 * e_z - 5.0 * vel_w[:, 2] + self._bench_alt_int
            R_wb = rot_matrix_from_quat_wxyz(q_wxyz)
            cos_t = torch.clamp(R_wb[:, 2, 2], min=0.35)
            bench_t = torch.clamp(t_v / cos_t, min=0.20 * self.t_nom, max=0.85 * self.t_max_nom)

        wrench = self.fc.step_substep(
            q_wb_wxyz=q_wxyz,
            vel_body_true=vel_b,
            omega_true=omega_true,
            omega_meas=omega_meas,
            ext_force_world=self.ext_force_world,
            ext_torque_body=self.ext_torque_body,
            bench_thrust_override=bench_t,
            is_bench=self.ref_gen.is_bench,
        )
        torque_w = wrench.torque_world
        if self._torque_scale_fallback:
            torque_w = rotate_body_to_world(q_wxyz, wrench.torque_body / self.inertia_scale.clamp(min=0.2))

        self._ext_force_buf[:, 0, :].copy_(wrench.force_world)
        self._ext_torque_buf[:, 0, :].copy_(torque_w)
        self.drone.set_external_force_and_torque(
            self._ext_force_buf, self._ext_torque_buf, body_ids=[0], is_global=True
        )
        self._substep_motor_sat_sum.add_(wrench.motor_saturated.float())

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.last_motor_sat_frac.copy_(self._substep_motor_sat_sum / max(self._substep_counter, 1))
        q_wxyz, pos_local, vel_w, vel_b, omega_true = self._read_sim_state()
        R_wb = rot_matrix_from_quat_wxyz(q_wxyz)
        tm = self.h_cfg.timing

        non_finite = (
            (~torch.isfinite(q_wxyz).all(dim=-1))
            | (~torch.isfinite(pos_local).all(dim=-1))
            | (~torch.isfinite(vel_w).all(dim=-1))
            | (~torch.isfinite(omega_true).all(dim=-1))
        )
        over_rate = torch.max(torch.abs(omega_true), dim=-1).values > self._diverge_rad
        self._diverge_steps.copy_(
            torch.where(over_rate, self._diverge_steps + 1, torch.zeros_like(self._diverge_steps))
        )
        diverged = self._diverge_steps >= self._diverge_limit
        low_z = pos_local[:, 2] < tm.min_z_m
        high_z = pos_local[:, 2] > tm.max_z_m

        # Relative XY bound (generous in bench mode for +/-50 deg/s steps)
        d_origin = torch.linalg.norm(pos_local[:, :2], dim=-1)
        d_target = torch.linalg.norm(pos_local[:, :2] - self.ref_gen.pos_ref[:, :2], dim=-1)
        xy_limit = torch.where(self.ref_gen.is_bench, torch.full_like(d_origin, 200.0), torch.full_like(d_origin, tm.max_xy_m))
        xy_oob = torch.minimum(d_origin, d_target) > xy_limit

        # Tilt safety bound (70 deg in flight, 85 deg in bench)
        min_cos = torch.where(
            self.ref_gen.is_bench,
            torch.full_like(d_origin, math.cos(85.0 * DEG2RAD)),
            torch.full_like(d_origin, self._min_cos_tilt),
        )
        bad_tilt = R_wb[:, 2, 2] < min_cos

        code = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        code = torch.where(xy_oob, torch.full_like(code, 3), code)
        code = torch.where(high_z, torch.full_like(code, 2), code)
        code = torch.where(low_z, torch.full_like(code, 1), code)
        code = torch.where(bad_tilt, torch.full_like(code, 4), code)
        code = torch.where(diverged, torch.full_like(code, 5), code)
        code = torch.where(non_finite, torch.full_like(code, 6), code)
        self.last_failure_code.copy_(code)

        terminated = non_finite | diverged | bad_tilt | low_z | high_z | xy_oob
        truncated = self.episode_length_buf >= self.max_episode_length

        self.last_telemetry = {
            "time_s": (self.episode_length_buf.float() - 1.0) * self.policy_dt,
            "pos_local": pos_local.clone(),
            "pos_ref": self.ref_gen.pos_ref.clone(),
            "vel_w": vel_w.clone(),
            "vel_ref": self.ref_gen.vel_ref.clone(),
            "omega_ref": self._omega_ref_active.clone(),
            "omega_true": omega_true.clone(),
            "action_issued": self.fc.action_issued.clone(),
            "ctbr_exec": self.fc.ctbr_exec.clone(),
            "ext_force_w": self.ext_force_world.clone(),
            "ext_torque_b": self.ext_torque_body.clone(),
            "motor_sat_frac": self.last_motor_sat_frac.clone(),
            "failure_code": code.clone(),
            "terminated": terminated.clone(),
            "truncated": truncated.clone(),
        }
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        _, pos_local, vel_w, _, omega_true = self._read_sim_state()
        rw = self.h_cfg.reward

        # 1. Multi-scale body-rate tracking (active in ALL modes)
        err_w = self._omega_ref_active - omega_true
        e_rms = torch.sqrt(torch.mean(err_w * err_w, dim=-1).clamp(min=1.0e-12))
        r_rate_pos = (
            rw.w_rate_fine * torch.exp(-((e_rms / (rw.s_rate_fine_deg_s * DEG2RAD)) ** 2))
            + rw.w_rate_coarse * torch.exp(-((e_rms / (rw.s_rate_coarse_deg_s * DEG2RAD)) ** 2))
        )
        r_rate = r_rate_pos - rw.w_rate_lin * e_rms

        # 2. Flight-mode multi-scale vertical thrust alignment + hover settling
        #    (In bench mode, grant value-scale-matched rate bonus so Critic V(s) stays unimodal!)
        flight_f = (~self.ref_gen.is_bench).float()
        e_z = torch.abs(self.ref_gen.pos_ref[:, 2] - pos_local[:, 2])
        d_pos = torch.linalg.norm(self.ref_gen.pos_ref - pos_local, dim=-1)
        d_vel = torch.linalg.norm(self.ref_gen.vel_ref - vel_w, dim=-1)
        r_flight_pos = (
            rw.w_z_fine * torch.exp(-((e_z / rw.s_z_fine_m) ** 2))
            + rw.w_z_coarse * torch.exp(-((e_z / rw.s_z_coarse_m) ** 2))
            - rw.w_z_lin * e_z
            + rw.w_pos_coarse * torch.exp(-((d_pos / rw.s_pos_coarse_m) ** 2))
            + rw.w_hover_settle
            * torch.exp(-((d_pos / rw.s_settle_pos_m) ** 2))
            * torch.exp(-((d_vel / rw.s_settle_vel_m_s) ** 2))
        )
        r_bench_equiv = 1.50 * r_rate
        r_pos_settle = flight_f * r_flight_pos + (1.0 - flight_f) * r_bench_equiv

        # 3. Smoothness (1st-order delta + 2nd-order jerk), angular acc, motor sat, safety (a_3 exempt from mag penalty!)
        valid_diff = self._has_prev_step.float()
        valid_diff2 = self._has_prev2_step.float()
        da = self._curr_action - self._prev_action
        dda = self._curr_action - 2.0 * self._prev_action + self._prev2_action
        r_smooth = (
            -rw.w_action_smooth * torch.mean(da * da, dim=-1) * valid_diff
            - rw.w_action_jerk * torch.mean(dda * dda, dim=-1) * valid_diff2
            - rw.w_action_mag * torch.mean(self._curr_action[:, 0:3] * self._curr_action[:, 0:3], dim=-1)
        )
        ang_acc = (omega_true - self._prev_omega_true) / self.policy_dt
        r_acc = -rw.w_ang_acc * torch.mean((ang_acc / (rw.s_ang_acc_deg_s2 * DEG2RAD)) ** 2, dim=-1) * valid_diff
        r_sat = -rw.w_motor_sat * self.last_motor_sat_frac
        r_alive = torch.full_like(r_rate, rw.r_alive)
        r_crash = -rw.early_termination_penalty * self.reset_terminated.float()

        self._has_prev2_step.copy_(self._has_prev_step)
        self._has_prev_step.fill_(True)
        total = torch.nan_to_num(
            r_rate + r_pos_settle + r_smooth + r_acc + r_sat + r_alive + r_crash,
            nan=-rw.early_termination_penalty,
            posinf=5.0,
            neginf=-20.0,
        )

        self._ep_sums["rate"] += r_rate
        self._ep_sums["pos_settle"] += r_pos_settle
        self._ep_sums["smooth"] += r_smooth
        self._ep_sums["ang_acc"] += r_acc
        self._ep_sums["motor_sat"] += r_sat
        self._ep_sums["alive"] += r_alive
        self._ep_sums["crash"] += r_crash
        self._ep_sums["total"] += total

        # Accumulate physical tracking errors (hover position error recorded explicitly for TensorBoard)
        is_hover_f = (self.ref_gen.mode == MODE_HOVER_DIST).float()
        self._ep_steps += 1.0
        self._ep_rate_err_sum += e_rms * RAD2DEG
        self._ep_flight_steps += flight_f
        self._ep_flight_pos_err_sum += d_pos * flight_f
        self._ep_flight_z_err_sum += e_z * flight_f
        self._ep_hover_steps += is_hover_f
        self._ep_hover_pos_err_sum += d_pos * is_hover_f
        self._ep_hover_z_err_sum += e_z * is_hover_f
        return total

    def _get_observations(self) -> dict[str, torch.Tensor]:
        q_wxyz, pos_local, vel_w, vel_b, omega_true = self._read_sim_state()
        if bool(self._just_reset.any()):
            q_wxyz = torch.where(self._just_reset.unsqueeze(-1), self._reset_q_wxyz, q_wxyz)
            pos_local = torch.where(self._just_reset.unsqueeze(-1), self._reset_pos_local, pos_local)
            vel_w = torch.where(self._just_reset.unsqueeze(-1), torch.zeros_like(vel_w), vel_w)
            vel_b = torch.where(self._just_reset.unsqueeze(-1), torch.zeros_like(vel_b), vel_b)
            omega_true = torch.where(self._just_reset.unsqueeze(-1), torch.zeros_like(omega_true), omega_true)

        # Advance references & disturbances for continuing envs
        cont_ids = (~self._just_reset).nonzero(as_tuple=False).flatten()
        if cont_ids.numel() > 0:
            if self.cfg.eval_mode and self._eval_pos_ref is not None:
                st = self.episode_length_buf[cont_ids].long().clamp(0, self.h_cfg.episode_steps - 1)
                self.ref_gen.pos_ref[cont_ids] = self._eval_pos_ref[cont_ids, st]
                self.ref_gen.vel_ref[cont_ids] = self._eval_vel_ref[cont_ids, st]
                self.ref_gen.acc_ref[cont_ids] = self._eval_acc_ref[cont_ids, st]
                self.ref_gen.yaw_ref[cont_ids] = self._eval_yaw_ref[cont_ids, st]
                self.ref_gen.bench_omega_ref[cont_ids] = self._eval_bench_omega[cont_ids, st]
            else:
                self.ref_gen.step_update(cont_ids, current_pos=pos_local, q_wb_wxyz=q_wxyz)
                self.outer_loop.reset_integral_on_waypoint_switch(self.ref_gen.switched_this_step)
            self._update_disturbances_for_step(cont_ids)
        self._just_reset.zero_()

        # Sample EKF2 noisy pose/vel -> run outer SE(3) loop -> produce (T_ref, omega_ref)
        s = 1.0 if self.cfg.eval_mode else self._current_dr_scale()
        q_meas, pos_meas, vel_w_meas = self.obs_adapter.sample_pose_and_vel_measurements(
            q_true_wxyz=q_wxyz,
            pos_local_true=pos_local,
            vel_world_true=vel_w,
            generator=self._noise_gen,
            dr_scale=s,
        )
        t_out, w_out = self.outer_loop.compute(
            pos_local_meas=pos_meas,
            vel_world_meas=vel_w_meas,
            q_wb_meas_wxyz=q_meas,
            pos_ref=self.ref_gen.pos_ref,
            vel_ref=self.ref_gen.vel_ref,
            acc_ref=self.ref_gen.acc_ref,
            yaw_ref=self.ref_gen.yaw_ref,
            active_mask=~self.ref_gen.is_bench,
        )
        is_b = self.ref_gen.is_bench
        self.thrust_ref.copy_(torch.where(is_b, torch.full_like(t_out, self.t_nom), t_out))
        self.omega_ref.copy_(torch.where(is_b.unsqueeze(-1), self.ref_gen.bench_omega_ref, w_out))

        return self.obs_adapter.build_observations(
            omega_true=omega_true,
            v_body_true=vel_b,
            pos_local_true=pos_local,
            pos_ref=self.ref_gen.pos_ref,
            omega_ref=self.omega_ref,
            thrust_ref=self.thrust_ref,
            is_bench=is_b,
            action_exec=self.fc.action_exec,
            ext_force_world=self.ext_force_world,
            ext_torque_body=self.ext_torque_body,
            mass_scale=self.mass_scale,
            inertia_scale=self.inertia_scale,
            thrust_coeff=self.thrust_coeff,
            com_offset=self.com_offset,
            motor_tau=self.motor_tau,
            delay_steps=self.delay_steps,
            generator=self._noise_gen,
            dr_scale=s,
        )

    def _apply_mass_inertia(self, env_ids: torch.Tensor) -> None:
        try:
            masses = self._t(self.drone.data.body_mass)
            if self._mass_nominal is None:
                self._mass_nominal = masses.clone()
            self.drone.set_masses_index(
                masses=self._mass_nominal[env_ids] * self.mass_scale[env_ids].unsqueeze(-1),
                env_ids=env_ids,
            )
        except Exception:
            pass
        try:
            inertias = self._t(self.drone.data.body_inertia)
            if self._inertia_nominal is None:
                self._inertia_nominal = inertias.clone()
            base_i = self._inertia_nominal[env_ids].clone()
            base_i[:, :, 0] *= self.inertia_scale[env_ids, 0:1]
            base_i[:, :, 4] *= self.inertia_scale[env_ids, 1:2]
            base_i[:, :, 8] *= self.inertia_scale[env_ids, 2:3]
            self.drone.set_inertias_index(inertias=base_i, env_ids=env_ids)
            self._torque_scale_fallback = False
        except Exception:
            self._torque_scale_fallback = True

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None or len(env_ids) == 0:
            return
        env_ids = env_ids.to(device=self.device, dtype=torch.long)

        extras: dict[str, Any] = {}
        for k, buf in self._ep_sums.items():
            extras[f"Episode_Reward/{k}"] = torch.mean(buf[env_ids]) / self.h_cfg.timing.episode_length_s
            buf[env_ids] = 0.0

        # Physical error metrics logged to TensorBoard (hover pos/Z error, flight pos/Z error, rate error)
        valid_ep = self._ep_steps[env_ids] > 0.5
        if bool(valid_ep.any()):
            v_ids = env_ids[valid_ep]
            extras["Metrics/rate_err_deg_s"] = torch.mean(self._ep_rate_err_sum[v_ids] / self._ep_steps[v_ids])
        else:
            extras["Metrics/rate_err_deg_s"] = torch.tensor(0.0, device=self.device)

        fl_ep = self._ep_flight_steps[env_ids] >= 200.0
        if bool(fl_ep.any()):
            f_ids = env_ids[fl_ep]
            self._last_flight_pos_err = float(torch.mean(self._ep_flight_pos_err_sum[f_ids] / self._ep_flight_steps[f_ids]).item())
            self._last_flight_z_err = float(torch.mean(self._ep_flight_z_err_sum[f_ids] / self._ep_flight_steps[f_ids]).item())
        extras["Metrics/flight_pos_err_m"] = torch.tensor(self._last_flight_pos_err, device=self.device)
        extras["Metrics/flight_z_err_m"] = torch.tensor(self._last_flight_z_err, device=self.device)

        hv_ep = self._ep_hover_steps[env_ids] >= 200.0
        if bool(hv_ep.any()):
            h_ids = env_ids[hv_ep]
            self._last_hover_pos_err = float(torch.mean(self._ep_hover_pos_err_sum[h_ids] / self._ep_hover_steps[h_ids]).item())
            self._last_hover_z_err = float(torch.mean(self._ep_hover_z_err_sum[h_ids] / self._ep_hover_steps[h_ids]).item())
        extras["Metrics/hover_pos_err_m"] = torch.tensor(self._last_hover_pos_err, device=self.device)
        extras["Metrics/hover_z_err_m"] = torch.tensor(self._last_hover_z_err, device=self.device)

        self._ep_steps[env_ids] = 0.0
        self._ep_rate_err_sum[env_ids] = 0.0
        self._ep_flight_steps[env_ids] = 0.0
        self._ep_flight_pos_err_sum[env_ids] = 0.0
        self._ep_flight_z_err_sum[env_ids] = 0.0
        self._ep_hover_steps[env_ids] = 0.0
        self._ep_hover_pos_err_sum[env_ids] = 0.0
        self._ep_hover_z_err_sum[env_ids] = 0.0

        extras["Metrics/dr_scale"] = torch.tensor(self._current_dr_scale(), device=self.device)
        self.extras["log"] = extras

        try:
            self.drone.reset(env_ids)
        except Exception:
            pass
        super()._reset_idx(env_ids)

        n = int(env_ids.numel())
        tm = self.h_cfg.timing
        dr = self.h_cfg.dr
        pt = self.h_cfg.powertrain
        s = 1.0 if self.cfg.eval_mode else self._current_dr_scale()

        if self.cfg.eval_mode and self._eval_specs is not None:
            ids_cpu = env_ids.detach().cpu().tolist()
            local_pos = torch.tensor([self._eval_specs[i].init_pos for i in ids_cpu], dtype=torch.float32, device=self.device)
            rolls = torch.tensor([self._eval_specs[i].init_rpy_deg[0] * DEG2RAD for i in ids_cpu], device=self.device)
            pitches = torch.tensor([self._eval_specs[i].init_rpy_deg[1] * DEG2RAD for i in ids_cpu], device=self.device)
            yaws = torch.tensor([self._eval_specs[i].init_rpy_deg[2] * DEG2RAD for i in ids_cpu], device=self.device)

            self.mass_scale[env_ids] = torch.tensor([self._eval_specs[i].mass_scale for i in ids_cpu], device=self.device)
            self.inertia_scale[env_ids] = torch.tensor([self._eval_specs[i].inertia_scale for i in ids_cpu], device=self.device)
            self.thrust_coeff[env_ids] = torch.tensor([self._eval_specs[i].thrust_coeff for i in ids_cpu], device=self.device)
            self.motor_asym[env_ids] = 1.0
            self.battery_sag_rate[env_ids] = 0.0
            self.thrust_exp[env_ids] = torch.tensor([self._eval_specs[i].thrust_exp for i in ids_cpu], device=self.device)
            self.motor_tau[env_ids] = torch.tensor([self._eval_specs[i].motor_tau for i in ids_cpu], device=self.device)
            self.com_offset[env_ids] = torch.tensor([self._eval_specs[i].com_offset for i in ids_cpu], device=self.device)
            self.aero_scale[env_ids] = torch.tensor([self._eval_specs[i].aero_scale for i in ids_cpu], device=self.device)
            self.delay_steps[env_ids] = torch.tensor([self._eval_specs[i].delay_steps for i in ids_cpu], dtype=torch.long, device=self.device)

            modes = [MODE_BENCH_RATE if self._eval_specs[i].is_bench else MODE_P2P_WAYPOINTS for i in ids_cpu]
            self.ref_gen.mode[env_ids] = torch.tensor(modes, dtype=torch.long, device=self.device)
            self.ref_gen.pos_ref[env_ids] = self._eval_pos_ref[env_ids, 0]
            self.ref_gen.vel_ref[env_ids] = self._eval_vel_ref[env_ids, 0]
            self.ref_gen.acc_ref[env_ids] = self._eval_acc_ref[env_ids, 0]
            self.ref_gen.yaw_ref[env_ids] = self._eval_yaw_ref[env_ids, 0]
            self.ref_gen.bench_omega_ref[env_ids] = self._eval_bench_omega[env_ids, 0]
            self.ext_force_world[env_ids] = self._eval_ext_force_w[env_ids, 0]
            self.ext_torque_body[env_ids] = self._eval_ext_torque_b[env_ids, 0]
        else:
            def _u(shape, lo, hi):
                return lo + (hi - lo) * torch.rand(shape, device=self.device, generator=self._dr_gen)

            def _blend(shape, lo, hi, nom):
                raw = _u(shape, lo, hi)
                return nom + (raw - nom) * s

            local_pos = torch.zeros(n, 3, device=self.device)
            local_pos[:, 0:2] = _u((n, 2), -0.4, 0.4)
            local_pos[:, 2] = tm.init_z_m + _u((n,), -0.3, 0.3)
            rolls = _u((n,), -tm.init_rp_deg * DEG2RAD, tm.init_rp_deg * DEG2RAD)
            pitches = _u((n,), -tm.init_rp_deg * DEG2RAD, tm.init_rp_deg * DEG2RAD)
            yaws = _u((n,), -tm.init_yaw_deg * DEG2RAD, tm.init_yaw_deg * DEG2RAD)

            if dr.enable_dr and s > 0.0:
                self.mass_scale[env_ids] = _blend((n,), *dr.mass_scale_range, 1.0)
                self.inertia_scale[env_ids] = _blend((n, 3), *dr.inertia_scale_range, 1.0)
                self.thrust_coeff[env_ids] = _blend((n,), *dr.thrust_coeff_range, 1.0)
                self.motor_asym[env_ids] = _blend((n, 4), *dr.motor_asym_range, 1.0)
                self.battery_sag_rate[env_ids] = _u((n,), *dr.battery_sag_rate_range) * s
                self.thrust_exp[env_ids] = _blend((n,), *dr.thrust_exp_range, pt.thrust_exponent_nom)
                self.motor_tau[env_ids] = _blend((n,), *dr.motor_tau_range_s, pt.motor_tau_nom)
                com_xy = _u((n, 2), -dr.com_offset_xy_m * s, dr.com_offset_xy_m * s)
                com_z = _u((n, 1), -dr.com_offset_z_m * s, dr.com_offset_z_m * s)
                self.com_offset[env_ids] = torch.cat([com_xy, com_z], dim=-1)
                self.aero_scale[env_ids] = _blend((n,), *dr.aero_scale_range, 1.0)
                d_choices = torch.tensor(dr.delay_steps_choices, dtype=torch.long, device=self.device)
                d_idx = torch.randint(0, len(d_choices), (n,), device=self.device, generator=self._dr_gen)
                self.delay_steps[env_ids] = d_choices[d_idx]
            else:
                self.mass_scale[env_ids] = 1.0
                self.inertia_scale[env_ids] = 1.0
                self.thrust_coeff[env_ids] = 1.0
                self.motor_asym[env_ids] = 1.0
                self.battery_sag_rate[env_ids] = 0.0
                self.thrust_exp[env_ids] = pt.thrust_exponent_nom
                self.motor_tau[env_ids] = pt.motor_tau_nom
                self.com_offset[env_ids] = 0.0
                self.aero_scale[env_ids] = 1.0
                self.delay_steps[env_ids] = 0

            # Sample composite external disturbances
            self._wind_ou[env_ids] = 0.0
            if dr.enable_disturbances and s > 0.0:
                ang = _u((n,), 0.0, 2.0 * math.pi)
                wmag = _u((n,), 0.0, dr.wind_const_max_n * s)
                self._wind_const[env_ids] = torch.stack(
                    [wmag * torch.cos(ang), wmag * torch.sin(ang), _u((n,), -0.4 * s, 0.4 * s)], dim=-1
                )
                # Force push pulse
                f_act = torch.rand((n,), device=self.device, generator=self._dr_gen) < dr.force_push_prob
                f_t0 = _u((n,), 2.0, tm.episode_length_s - 2.0)
                f_dur = _u((n,), *dr.force_push_dur_range_s)
                f_dir = torch.randn((n, 3), device=self.device, generator=self._dr_gen)
                f_dir[:, 2] *= 0.4
                f_dir = f_dir / torch.linalg.norm(f_dir, dim=-1, keepdim=True).clamp(min=1e-5)
                f_mag = _u((n,), *dr.force_push_range_n) * s
                self._fpush_active[env_ids] = f_act
                self._fpush_t0[env_ids] = f_t0
                self._fpush_t1[env_ids] = f_t0 + f_dur
                self._fpush_vec[env_ids] = f_dir * f_mag.unsqueeze(-1)

                # Torque impulse pulse
                t_act = torch.rand((n,), device=self.device, generator=self._dr_gen) < dr.torque_pulse_prob
                t_t0 = _u((n,), 1.5, tm.episode_length_s - 1.5)
                axes = torch.randint(0, 3, (n,), device=self.device, generator=self._dr_gen)
                signs = torch.where(
                    torch.rand((n,), device=self.device, generator=self._dr_gen) < 0.5,
                    -torch.ones(n, device=self.device),
                    torch.ones(n, device=self.device),
                )
                t_sc = _u((n,), *dr.torque_pulse_scale_range) * s
                j_nom = torch.tensor(pt.inertia_nom, device=self.device)
                t_vec = torch.zeros(n, 3, device=self.device)
                t_vec[torch.arange(n, device=self.device), axes] = (
                    j_nom[axes] * (dr.torque_pulse_accel_base_deg_s2 * DEG2RAD) * t_sc * signs
                )
                self._tpulse_active[env_ids] = t_act
                self._tpulse_t0[env_ids] = t_t0
                self._tpulse_t1[env_ids] = t_t0 + dr.torque_pulse_dur_s
                self._tpulse_vec[env_ids] = t_vec
            else:
                self._wind_const[env_ids] = 0.0
                self._fpush_active[env_ids] = False
                self._tpulse_active[env_ids] = False
            self.ext_force_world[env_ids] = 0.0
            self.ext_torque_body[env_ids] = 0.0

            self.ref_gen.reset_idx(env_ids, init_pos=local_pos, init_yaw=yaws)

        self._apply_mass_inertia(env_ids)

        q_wxyz = quat_from_euler_xyz_wxyz(rolls, pitches, yaws)
        root_pose = torch.cat([local_pos + self.scene.env_origins[env_ids], wxyz_to_xyzw(q_wxyz)], dim=-1)
        root_vel = torch.zeros(n, 6, device=self.device)
        try:
            self.drone.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            self.drone.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        except AttributeError:
            self.drone.write_root_pose_to_sim(root_pose, env_ids)
            self.drone.write_root_velocity_to_sim(root_vel, env_ids)

        self._reset_q_wxyz[env_ids] = q_wxyz
        self._reset_pos_local[env_ids] = local_pos
        self._bench_z_ref[env_ids] = local_pos[:, 2]
        self._bench_alt_int[env_ids] = 0.0
        self._just_reset[env_ids] = True

        self.outer_loop.reset_idx(env_ids)
        self.fc.reset_idx(
            env_ids,
            thrust_coeff=self.thrust_coeff[env_ids],
            motor_asym=self.motor_asym[env_ids],
            battery_sag_rate=self.battery_sag_rate[env_ids],
            thrust_exp=self.thrust_exp[env_ids],
            motor_tau=self.motor_tau[env_ids],
            com_offset=self.com_offset[env_ids],
            aero_scale=self.aero_scale[env_ids],
            delay_steps=self.delay_steps[env_ids],
        )
        self.obs_adapter.reset_idx(env_ids, generator=self._noise_gen, dr_scale=s)
        if self.cfg.eval_mode and self._eval_specs is not None and self.obs_adapter.enable_sensor_noise:
            sn = self.h_cfg.sensor_noise
            for env_i in env_ids.detach().cpu().tolist():
                crng = np.random.default_rng(self._eval_specs[env_i].noise_seed)
                self.obs_adapter.gyro_bias[env_i] = torch.tensor(
                    crng.uniform(-sn.gyro_bias_init_deg_s, sn.gyro_bias_init_deg_s, size=3) * DEG2RAD,
                    dtype=torch.float32, device=self.device,
                )
                self.obs_adapter.tilt_bias[env_i] = torch.tensor(
                    crng.uniform(-sn.tilt_bias_deg, sn.tilt_bias_deg, size=2) * DEG2RAD,
                    dtype=torch.float32, device=self.device,
                )
                self.obs_adapter.yaw_bias[env_i] = float(crng.uniform(-sn.yaw_bias_init_deg, sn.yaw_bias_init_deg) * DEG2RAD)
                self.obs_adapter.yaw_drift_rate[env_i] = float(
                    crng.uniform(-sn.yaw_drift_rate_deg_s, sn.yaw_drift_rate_deg_s) * DEG2RAD
                )
                self.obs_adapter.pos_bias[env_i] = torch.tensor(
                    crng.uniform(-sn.pos_bias_m, sn.pos_bias_m, size=3), dtype=torch.float32, device=self.device
                )
                self.obs_adapter.vel_bias[env_i] = torch.tensor(
                    crng.uniform(-sn.vel_bias_m_s, sn.vel_bias_m_s, size=3), dtype=torch.float32, device=self.device
                )

        self._prev2_action[env_ids] = 0.0
        self._prev_action[env_ids] = 0.0
        self._curr_action[env_ids] = 0.0
        self._has_prev_step[env_ids] = False
        self._has_prev2_step[env_ids] = False
        self._prev_omega_true[env_ids] = 0.0
        self._diverge_steps[env_ids] = 0
        self.last_failure_code[env_ids] = 0
