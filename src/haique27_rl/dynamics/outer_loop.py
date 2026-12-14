"""Agile PX4-style Sqrt-P cascade SE(3) outer controller + unprivileged Velocity DOB (100 Hz, FLU/ENU)."""

from __future__ import annotations

import math

import torch

from haique27_rl.utils.math_utils import rot_matrix_from_quat_wxyz

from haique27_rl.envs.config import DEG2RAD, HierarchicalConfig


def _sqrt_velocity_law_2d(
    e_xy: torch.Tensor, *, kp: float, a_brake: float, v_max: float
) -> torch.Tensor:
    """C^1-smooth PX4/ArduPilot square-root braking velocity law for 2D horizontal error."""
    dist = torch.linalg.norm(e_xy, dim=-1, keepdim=True)
    d_lin = a_brake / max(kp * kp, 1.0e-6)
    v_lin = kp * dist
    v_sqrt = torch.sqrt((2.0 * a_brake * (dist - 0.5 * d_lin)).clamp(min=0.0))
    v_mag = torch.where(dist <= d_lin, v_lin, v_sqrt).clamp(max=v_max)
    return e_xy * (v_mag / dist.clamp(min=1.0e-6))


def _sqrt_velocity_law_1d(
    e_z: torch.Tensor, *, kp: float, a_brake: float, v_max: float
) -> torch.Tensor:
    """C^1-smooth square-root braking velocity law for 1D vertical error."""
    dist = torch.abs(e_z)
    d_lin = a_brake / max(kp * kp, 1.0e-6)
    v_lin = kp * dist
    v_sqrt = torch.sqrt((2.0 * a_brake * (dist - 0.5 * d_lin)).clamp(min=0.0))
    v_mag = torch.where(dist <= d_lin, v_lin, v_sqrt).clamp(max=v_max)
    return torch.sign(e_z) * v_mag


AGILITY_PROFILES: dict[str, dict[str, float]] = {
    "smooth": {
        "kp_pos_xy": 2.0,
        "kv_xy": 5.5,
        "v_max_xy": 3.2,
        "a_brake_xy": 3.5,
        "kp_pos_z": 2.0,
        "kv_z": 5.2,
        "v_max_z": 2.2,
        "a_brake_z": 3.2,
        "max_tilt_deg": 32.0,
    },
    "normal": {
        "kp_pos_xy": 2.7,
        "kv_xy": 7.2,
        "v_max_xy": 6.0,
        "a_brake_xy": 4.5,
        "kp_pos_z": 2.6,
        "kv_z": 6.5,
        "v_max_z": 3.5,
        "a_brake_z": 4.5,
        "max_tilt_deg": 45.0,
    },
    "sport": {
        "kp_pos_xy": 3.0,
        "kv_xy": 7.8,
        "v_max_xy": 7.5,
        "a_brake_xy": 4.8,
        "kp_pos_z": 3.0,
        "kv_z": 7.2,
        "v_max_z": 4.5,
        "a_brake_z": 5.2,
        "max_tilt_deg": 50.0,
    },
}


class GeometricOuterLoop:
    """Converts (p_ref, v_ref, a_ref, yaw_ref) -> nominal (T_ref, omega_ref) using nominal vehicle mass.

    Design invariants:
      - Uses ONLY nominal mass m_nom & EKF2 measurements (zero privileged DR/wind cheating) so it deploys on real PX4.
      - Uses C^1 Sqrt-P position->velocity braking cascade for rapid sprint + crisp dead-stop settling (<5% overshoot).
      - Uses an unprivileged 1st-order Velocity Momentum Disturbance Observer (DOB) that estimates steady crosswind + drag
        in ~0.33 s even while moving at full speed, plus a small near-target residual integral for sub-deg tilt bias.
      - All internal buffers update in-place via .copy_() for torch.inference_mode() compatibility.
    """

    def __init__(self, cfg: HierarchicalConfig, num_envs: int, device: torch.device | str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        ol = cfg.outer_loop
        pt = cfg.powertrain

        self.dt = cfg.policy_dt
        self.m_nom = pt.mass_nom
        self.g = pt.gravity
        self.t_nom = self.m_nom * self.g
        self.t_max_nom = 4.0 * pt.motor_f_max

        # Runtime-tunable agility parameters (initialized from OuterLoopConfig)
        self.kp_pos_xy = float(ol.kp_pos_xy)
        self.kv_xy = float(ol.kv_xy)
        self.v_max_xy = float(ol.v_max_xy)
        self.a_brake_xy = float(ol.a_brake_xy)
        self.kp_pos_z = float(ol.kp_pos_z)
        self.kv_z = float(ol.kv_z)
        self.v_max_z = float(ol.v_max_z)
        self.a_brake_z = float(ol.a_brake_z)
        self.a_xy_max = self.g * math.tan(ol.max_tilt_deg * DEG2RAD)

        self.kr = torch.tensor(ol.kr_att, dtype=torch.float32, device=self.device)
        self.omega_clip = torch.tensor(ol.omega_ref_clip_rad_s, dtype=torch.float32, device=self.device)

        # Unprivileged 3D Velocity DOB state (XY wind+drag + Z mass/battery-sag) & small near-target XY integral
        self.dob_z = torch.zeros(num_envs, 3, device=self.device)
        self.dob_d_raw = torch.zeros(num_envs, 3, device=self.device)
        self.dob_d_hat = torch.zeros(num_envs, 3, device=self.device)
        self.last_a_model = torch.zeros(num_envs, 3, device=self.device)
        self.dob_initialized = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.dob_gain_vec = torch.tensor(
            [float(ol.dob_gain_xy), float(ol.dob_gain_xy), float(ol.dob_gain_z)],
            dtype=torch.float32,
            device=self.device,
        )
        self.dob_lim_vec = torch.tensor(
            [float(ol.dob_limit_m_s2), float(ol.dob_limit_m_s2), float(ol.dob_limit_z_m_s2)],
            dtype=torch.float32,
            device=self.device,
        )
        self.dob_lpf_alpha = float(ol.dob_lpf_alpha)
        self.g_vec = torch.tensor([0.0, 0.0, self.g], dtype=torch.float32, device=self.device)
        self.int_xy = torch.zeros(num_envs, 2, device=self.device)

    def set_agility_profile(self, name: str) -> None:
        """Switch runtime agility preset ('smooth', 'normal', or 'sport') for interactive GUI."""
        prof = AGILITY_PROFILES[name.lower()]
        self.kp_pos_xy = prof["kp_pos_xy"]
        self.kv_xy = prof["kv_xy"]
        self.v_max_xy = prof["v_max_xy"]
        self.a_brake_xy = prof["a_brake_xy"]
        self.kp_pos_z = prof["kp_pos_z"]
        self.kv_z = prof["kv_z"]
        self.v_max_z = prof["v_max_z"]
        self.a_brake_z = prof["a_brake_z"]
        self.a_xy_max = self.g * math.tan(prof["max_tilt_deg"] * DEG2RAD)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.dob_z[env_ids] = 0.0
        self.dob_d_raw[env_ids] = 0.0
        self.dob_d_hat[env_ids] = 0.0
        self.last_a_model[env_ids] = 0.0
        self.dob_initialized[env_ids] = False
        self.int_xy[env_ids] = 0.0

    def reset_integral_on_waypoint_switch(self, switched_mask: torch.Tensor) -> None:
        """Keep Velocity DOB intact across waypoints (wind persists!), gently trim tiny residual int_xy."""
        if bool(switched_mask.any()):
            self.int_xy.copy_(
                torch.where(switched_mask.unsqueeze(-1), 0.7 * self.int_xy, self.int_xy)
            )

    def compute(
        self,
        *,
        pos_local_meas: torch.Tensor,
        vel_world_meas: torch.Tensor,
        q_wb_meas_wxyz: torch.Tensor,
        pos_ref: torch.Tensor,
        vel_ref: torch.Tensor,
        acc_ref: torch.Tensor,
        yaw_ref: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute nominal (T_ref [N], omega_ref [N, 3]) in Newtons and rad/s."""
        ol = self.cfg.outer_loop
        p_err = pos_ref - pos_local_meas
        R_wb = rot_matrix_from_quat_wxyz(q_wb_meas_wxyz)
        b3_cur = R_wb[:, :, 2]

        # 1. Unprivileged 3D Velocity Momentum DOB (XY steady wind+drag + Z mass/battery-sag in ~0.5 s)
        l_dob = self.dob_gain_vec
        d_lim = self.dob_lim_vec
        v_w = vel_world_meas
        v_xy = v_w[:, :2]
        init_now = (~self.dob_initialized) & active_mask
        if bool(init_now.any()):
            m3_init = init_now.unsqueeze(-1)
            self.dob_z.copy_(torch.where(m3_init, l_dob * v_w, self.dob_z))
            self.dob_d_raw.copy_(torch.where(m3_init, torch.zeros_like(self.dob_d_raw), self.dob_d_raw))
            self.dob_d_hat.copy_(torch.where(m3_init, torch.zeros_like(self.dob_d_hat), self.dob_d_hat))
            self.dob_initialized.copy_(self.dob_initialized | init_now)

        upd_dob = active_mask & (~init_now)
        if bool(upd_dob.any()):
            z_pred = self.dob_z + l_dob * (self.last_a_model + self.dob_d_raw) * self.dt
            d_raw = l_dob * v_w - z_pred
            d_clamped = torch.clamp(d_raw, -d_lim, d_lim)
            # Back-calculate z on saturation for zero observer windup; smooth d_hat to reject outdoor GPS/baro noise
            z_anti = l_dob * v_w - d_clamped
            a_lpf = self.dob_lpf_alpha
            d_filt = (1.0 - a_lpf) * self.dob_d_hat + a_lpf * d_clamped
            m3 = upd_dob.unsqueeze(-1)
            self.dob_z.copy_(torch.where(m3, z_anti, self.dob_z))
            self.dob_d_raw.copy_(torch.where(m3, d_clamped, self.dob_d_raw))
            self.dob_d_hat.copy_(torch.where(m3, d_filt, self.dob_d_hat))

        # 2. Gentle near-target residual integral (eliminates tiny EKF2 tilt-bias droop without windup)
        near_xy = (
            (torch.linalg.norm(p_err[:, :2], dim=-1) < 0.75)
            & (torch.linalg.norm(vel_ref[:, :2] - v_xy, dim=-1) < 1.2)
            & active_mask
        )
        int_next = torch.clamp(
            self.int_xy + ol.ki_xy * p_err[:, :2] * self.dt,
            -ol.int_xy_limit_m_s2,
            ol.int_xy_limit_m_s2,
        )
        self.int_xy.copy_(torch.where(near_xy.unsqueeze(-1), int_next, self.int_xy))

        # 3. PX4-style Sqrt-P Position -> Velocity Cascade (XY and Z, with 3D DOB feed-forward!)
        v_cmd_xy = _sqrt_velocity_law_2d(
            p_err[:, :2], kp=self.kp_pos_xy, a_brake=self.a_brake_xy, v_max=self.v_max_xy
        ) + vel_ref[:, :2]
        a_xy = self.kv_xy * (v_cmd_xy - v_xy) - self.dob_d_hat[:, :2] + self.int_xy + acc_ref[:, :2]
        a_xy_norm = torch.linalg.norm(a_xy, dim=-1, keepdim=True)
        a_xy_scale = torch.clamp(self.a_xy_max / a_xy_norm.clamp(min=1.0e-6), max=1.0)
        a_xy = a_xy * a_xy_scale

        v_cmd_z = _sqrt_velocity_law_1d(
            p_err[:, 2], kp=self.kp_pos_z, a_brake=self.a_brake_z, v_max=self.v_max_z
        ) + vel_ref[:, 2]
        a_z = torch.clamp(
            self.kv_z * (v_cmd_z - v_w[:, 2]) - self.dob_d_hat[:, 2] + acc_ref[:, 2],
            ol.acc_z_min,
            ol.acc_z_max,
        )

        # 4. Lee SE(3) desired thrust & FLU attitude orientation
        f_des = self.m_nom * torch.stack([a_xy[:, 0], a_xy[:, 1], a_z + self.g], dim=-1)
        f_des_norm = torch.linalg.norm(f_des, dim=-1, keepdim=True).clamp(min=1.0e-5)
        b3_des = f_des / f_des_norm

        h_c = torch.stack([torch.cos(yaw_ref), torch.sin(yaw_ref), torch.zeros_like(yaw_ref)], dim=-1)
        b2_raw = torch.linalg.cross(b3_des, h_c, dim=-1)
        b2_norm = torch.linalg.norm(b2_raw, dim=-1, keepdim=True)
        b2_des = b2_raw / b2_norm.clamp(min=1.0e-5)
        b1_des = torch.linalg.cross(b2_des, b3_des, dim=-1)
        R_des = torch.stack([b1_des, b2_des, b3_des], dim=-1)  # (N, 3, 3)

        # Thrust projection: T_ref = F_des . b3_cur
        t_ref = torch.sum(f_des * b3_cur, dim=-1)
        t_ref = torch.clamp(t_ref, min=0.25 * self.t_nom, max=0.82 * self.t_max_nom)

        # Store nominal 3D thrust-projected acceleration (a_model = (T_ref/m_nom)*b3_cur - [0,0,g]) for next DOB step
        a_model = (t_ref / self.m_nom).unsqueeze(-1) * b3_cur - self.g_vec
        self.last_a_model.copy_(torch.where(active_mask.unsqueeze(-1), a_model, torch.zeros_like(a_model)))

        # SO(3) attitude error e_R = 0.5 * vee(R_des^T R_wb - R_wb^T R_des)
        r_err = torch.matmul(R_des.transpose(-1, -2), R_wb)
        skew = 0.5 * (r_err - r_err.transpose(-1, -2))
        e_r = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], dim=-1)

        omega_ref = torch.clamp(-self.kr * e_r, -self.omega_clip, self.omega_clip)
        return t_ref, omega_ref
