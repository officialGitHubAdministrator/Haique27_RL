"""Observation adapter for 56D Actor (A4_B2 + thrust/z) and 112D Fixed Privileged Critic with PX4 noise."""

from __future__ import annotations

import math

import torch

from haique27_rl.utils.math_utils import (
    gravity_body_from_quat_wxyz,
    quat_align_continuity,
    quat_canonical_sign,
    quat_from_axis_angle_wxyz,
    quat_from_euler_xyz_wxyz,
    quat_mul_wxyz,
    rotate_world_to_body,
)

from haique27_rl.envs.config import (
    ACTION_DIM,
    ACTOR_FRAME_DIM,
    CRITIC_ACTION_HISTORY,
    CRITIC_DIM,
    CRITIC_FRAME_DIM,
    DEG2RAD,
    STATE_HISTORY_FRAMES,
    HierarchicalConfig,
)


class HierarchicalObsAdapter:
    """Builds Actor (policy) and Fixed Privileged Critic tensors with exact cloning and per-env isolation."""

    def __init__(
        self,
        cfg: HierarchicalConfig,
        num_envs: int,
        device: torch.device | str,
        *,
        enable_sensor_noise: bool | None = None,
    ):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.action_history = int(cfg.action_history)
        self.enable_sensor_noise = (
            cfg.sensor_noise.enable if enable_sensor_noise is None else enable_sensor_noise
        )
        self.actor_dim = cfg.actor_dim
        self.critic_dim = CRITIC_DIM
        self.t_nom = cfg.powertrain.mass_nom * cfg.powertrain.gravity

        self.actor_state_hist = torch.zeros(num_envs, STATE_HISTORY_FRAMES, ACTOR_FRAME_DIM, device=self.device)
        self.critic_state_hist = torch.zeros(num_envs, STATE_HISTORY_FRAMES, CRITIC_FRAME_DIM, device=self.device)
        self.max_act_hist = max(CRITIC_ACTION_HISTORY, self.action_history)
        self.action_hist = torch.zeros(num_envs, self.max_act_hist, ACTION_DIM, device=self.device)

        self.prev_q_true = torch.zeros(num_envs, 4, device=self.device)
        self.prev_q_true[:, 0] = 1.0
        self.prev_q_meas = torch.zeros(num_envs, 4, device=self.device)
        self.prev_q_meas[:, 0] = 1.0
        self.has_prev_frame = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.sim_time_s = torch.zeros(num_envs, device=self.device)

        # Persistent per-episode sensor biases
        self.gyro_bias = torch.zeros(num_envs, 3, device=self.device)
        self.tilt_bias = torch.zeros(num_envs, 2, device=self.device)
        self.yaw_bias = torch.zeros(num_envs, device=self.device)
        self.yaw_drift_rate = torch.zeros(num_envs, device=self.device)
        self.pos_bias = torch.zeros(num_envs, 3, device=self.device)
        self.vel_bias = torch.zeros(num_envs, 3, device=self.device)

        # Latest sensor measurements cached for outer loop & PID
        self.last_omega_meas = torch.zeros(num_envs, 3, device=self.device)
        self.last_q_meas = torch.zeros(num_envs, 4, device=self.device)
        self.last_q_meas[:, 0] = 1.0
        self.last_pos_meas = torch.zeros(num_envs, 3, device=self.device)
        self.last_vel_w_meas = torch.zeros(num_envs, 3, device=self.device)

    def reset_idx(self, env_ids: torch.Tensor, *, generator: torch.Generator | None = None, dr_scale: float = 1.0) -> None:
        if env_ids.numel() == 0:
            return
        n = int(env_ids.numel())
        self.actor_state_hist[env_ids] = 0.0
        self.critic_state_hist[env_ids] = 0.0
        self.action_hist[env_ids] = 0.0
        self.has_prev_frame[env_ids] = False
        self.prev_q_true[env_ids] = 0.0
        self.prev_q_true[env_ids, 0] = 1.0
        self.prev_q_meas[env_ids] = 0.0
        self.prev_q_meas[env_ids, 0] = 1.0
        self.last_q_meas[env_ids] = 0.0
        self.last_q_meas[env_ids, 0] = 1.0
        self.sim_time_s[env_ids] = 0.0
        self.last_omega_meas[env_ids] = 0.0

        sn = self.cfg.sensor_noise
        if self.enable_sensor_noise and dr_scale > 0.0:
            def _u(shape, bound):
                return (2.0 * torch.rand(shape, device=self.device, generator=generator) - 1.0) * (bound * dr_scale)

            self.gyro_bias[env_ids] = _u((n, 3), sn.gyro_bias_init_deg_s * DEG2RAD)
            self.tilt_bias[env_ids] = _u((n, 2), sn.tilt_bias_deg * DEG2RAD)
            self.yaw_bias[env_ids] = _u((n,), sn.yaw_bias_init_deg * DEG2RAD)
            self.yaw_drift_rate[env_ids] = _u((n,), sn.yaw_drift_rate_deg_s * DEG2RAD)
            self.pos_bias[env_ids] = _u((n, 3), sn.pos_bias_m)
            self.vel_bias[env_ids] = _u((n, 3), sn.vel_bias_m_s)
        else:
            self.gyro_bias[env_ids] = 0.0
            self.tilt_bias[env_ids] = 0.0
            self.yaw_bias[env_ids] = 0.0
            self.yaw_drift_rate[env_ids] = 0.0
            self.pos_bias[env_ids] = 0.0
            self.vel_bias[env_ids] = 0.0

    def sample_gyro(
        self, omega_true: torch.Tensor, dt: float, *, generator: torch.Generator | None = None, dr_scale: float = 1.0
    ) -> torch.Tensor:
        if not self.enable_sensor_noise or dr_scale <= 0.0:
            self.last_omega_meas.copy_(omega_true)
            return self.last_omega_meas
        sn = self.cfg.sensor_noise
        rw = sn.gyro_bias_rw_deg_s_sqrt_s * DEG2RAD * math.sqrt(max(dt, 1e-6)) * dr_scale
        if rw > 0.0:
            self.gyro_bias.add_(rw * torch.randn(self.gyro_bias.shape, device=self.device, generator=generator))
        white = sn.gyro_white_deg_s * DEG2RAD * math.sqrt(self.cfg.policy_dt / max(dt, 1e-6)) * dr_scale
        noise = white * torch.randn(omega_true.shape, device=self.device, generator=generator)
        self.last_omega_meas.copy_(omega_true + self.gyro_bias + noise)
        return self.last_omega_meas

    def sample_pose_and_vel_measurements(
        self,
        *,
        q_true_wxyz: torch.Tensor,
        pos_local_true: torch.Tensor,
        vel_world_true: torch.Tensor,
        generator: torch.Generator | None = None,
        dr_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample noisy EKF2 attitude, position, and world velocity for the outer loop & Actor."""
        first = ~self.has_prev_frame
        self.sim_time_s.copy_(torch.where(first, torch.zeros_like(self.sim_time_s), self.sim_time_s + self.cfg.policy_dt))

        q_canon = quat_canonical_sign(q_true_wxyz)
        q_cont = quat_align_continuity(q_true_wxyz, self.prev_q_true)
        q_true = torch.where(first.unsqueeze(-1), q_canon, q_cont)
        self.prev_q_true.copy_(q_true)

        if not self.enable_sensor_noise or dr_scale <= 0.0:
            self.prev_q_meas.copy_(q_true)
            self.last_q_meas.copy_(q_true)
            self.last_pos_meas.copy_(pos_local_true)
            self.last_vel_w_meas.copy_(vel_world_true)
            return self.last_q_meas, self.last_pos_meas, self.last_vel_w_meas

        sn = self.cfg.sensor_noise
        yaw_err = (
            self.yaw_bias
            + self.yaw_drift_rate * self.sim_time_s
            + (sn.yaw_white_deg * DEG2RAD * dr_scale) * torch.randn((self.num_envs,), device=self.device, generator=generator)
        )
        zeros = torch.zeros_like(yaw_err)
        q_yaw = quat_from_euler_xyz_wxyz(zeros, zeros, yaw_err)
        rp_err = self.tilt_bias + (sn.tilt_white_deg * DEG2RAD * dr_scale) * torch.randn(
            (self.num_envs, 2), device=self.device, generator=generator
        )
        q_rp = quat_from_axis_angle_wxyz(torch.cat([rp_err, zeros.unsqueeze(-1)], dim=-1))
        q_raw = quat_mul_wxyz(quat_mul_wxyz(q_yaw, q_true), q_rp)
        q_meas = torch.where(first.unsqueeze(-1), quat_canonical_sign(q_raw), quat_align_continuity(q_raw, self.prev_q_meas))
        self.prev_q_meas.copy_(q_meas)
        self.last_q_meas.copy_(q_meas)

        pos_m = pos_local_true + self.pos_bias + (sn.pos_white_m * dr_scale) * torch.randn(
            pos_local_true.shape, device=self.device, generator=generator
        )
        vel_m = vel_world_true + self.vel_bias + (sn.vel_white_m_s * dr_scale) * torch.randn(
            vel_world_true.shape, device=self.device, generator=generator
        )
        self.last_pos_meas.copy_(pos_m)
        self.last_vel_w_meas.copy_(vel_m)
        return self.last_q_meas, self.last_pos_meas, self.last_vel_w_meas

    def record_issued_action(self, action_clipped: torch.Tensor) -> None:
        # Append after inference. The next observation reads issued actions oldest first.
        a = torch.clamp(action_clipped, -1.0, 1.0)
        self.action_hist.copy_(torch.roll(self.action_hist, shifts=-1, dims=1))
        self.action_hist[:, -1, :].copy_(a)

    def build_observations(
        self,
        *,
        omega_true: torch.Tensor,
        v_body_true: torch.Tensor,
        pos_local_true: torch.Tensor,
        pos_ref: torch.Tensor,
        omega_ref: torch.Tensor,
        thrust_ref: torch.Tensor,
        is_bench: torch.Tensor,
        action_exec: torch.Tensor,
        ext_force_world: torch.Tensor,
        ext_torque_body: torch.Tensor,
        mass_scale: torch.Tensor,
        inertia_scale: torch.Tensor,
        thrust_coeff: torch.Tensor,
        com_offset: torch.Tensor,
        motor_tau: torch.Tensor,
        delay_steps: torch.Tensor,
        generator: torch.Generator | None = None,
        dr_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Construct cloned {"policy": (N, 56), "critic": (N, 112)} tensors."""
        sc = self.cfg.scaling
        first = ~self.has_prev_frame

        omega_meas = self.sample_gyro(omega_true, dt=self.cfg.policy_dt, generator=generator, dr_scale=dr_scale)
        g_meas = gravity_body_from_quat_wxyz(self.last_q_meas)
        e_omega_meas = omega_ref - omega_meas

        # Flight-only thrust & vertical channels (masked to 0 in bench mode!)
        flight_mask = (~is_bench).float().unsqueeze(-1)
        t_ref_norm = ((thrust_ref - self.t_nom) / self.t_nom).clamp(-2.0, 3.0).unsqueeze(-1) * flight_mask
        e_z_norm = ((pos_ref[:, 2] - self.last_pos_meas[:, 2]) / sc.ez_scale_m).clamp(-3.0, 3.0).unsqueeze(-1) * flight_mask
        v_z_norm = (self.last_vel_w_meas[:, 2] / sc.vz_scale_m_s).clamp(-3.0, 3.0).unsqueeze(-1) * flight_mask

        actor_frame = torch.cat(
            [
                g_meas,
                omega_meas / sc.omega_scale_rad_s,
                e_omega_meas / sc.omega_scale_rad_s,
                t_ref_norm,
                e_z_norm,
                v_z_norm,
            ],
            dim=-1,
        )

        # Clean ground-truth critic frame (19D)
        q_true = self.prev_q_true
        g_true = gravity_body_from_quat_wxyz(q_true)
        e_p_body_true = rotate_world_to_body(q_true, pos_ref - pos_local_true) * flight_mask
        e_omega_true = omega_ref - omega_true
        critic_frame = torch.cat(
            [
                q_true,
                g_true,
                omega_true / sc.omega_scale_rad_s,
                v_body_true / sc.vel_scale_m_s,
                e_omega_true / sc.omega_scale_rad_s,
                (e_p_body_true / sc.pos_scale_m).clamp(-3.0, 3.0),
            ],
            dim=-1,
        )

        # State frames are newest first. On reset, fill every slot with the first measurement.
        if bool(first.any()):
            self.actor_state_hist[first] = actor_frame[first].unsqueeze(1).expand(-1, STATE_HISTORY_FRAMES, -1)
            self.critic_state_hist[first] = critic_frame[first].unsqueeze(1).expand(-1, STATE_HISTORY_FRAMES, -1)
        not_first = ~first
        if bool(not_first.any()):
            a_s = torch.roll(self.actor_state_hist[not_first], shifts=1, dims=1)
            a_s[:, 0, :] = actor_frame[not_first]
            self.actor_state_hist[not_first] = a_s

            c_s = torch.roll(self.critic_state_hist[not_first], shifts=1, dims=1)
            c_s[:, 0, :] = critic_frame[not_first]
            self.critic_state_hist[not_first] = c_s

        self.has_prev_frame.fill_(True)

        # V3.3 (K=2): [F(t), F(t-1), F(t-2), F(t-3), a(t-2), a(t-1)].
        actor_flat = self.actor_state_hist.reshape(self.num_envs, -1)
        if self.action_history > 0:
            act_tail = self.action_hist[:, -self.action_history :, :].reshape(self.num_envs, -1)
            actor_obs = torch.cat([actor_flat, act_tail], dim=-1)
        else:
            actor_obs = actor_flat

        ext_force_body = rotate_world_to_body(q_true, ext_force_world)
        tau_nom = self.cfg.powertrain.motor_tau_nom
        dr_vec = torch.cat(
            [
                ((mass_scale - 1.0) / sc.mass_dr_scale).unsqueeze(-1),
                (inertia_scale - 1.0) / sc.inertia_dr_scale,
                ((thrust_coeff - 1.0) / sc.thrust_dr_scale).unsqueeze(-1),
                com_offset / sc.com_dr_scale_m,
                (((motor_tau / tau_nom) - 1.0) / sc.tau_dr_scale).unsqueeze(-1),
                (delay_steps.float() / sc.delay_dr_scale).unsqueeze(-1),
            ],
            dim=-1,
        )
        critic_obs = torch.cat(
            [
                self.critic_state_hist.reshape(self.num_envs, -1),  # [0:76]
                self.action_hist[:, -CRITIC_ACTION_HISTORY:, :].reshape(self.num_envs, -1),  # [76:92]
                action_exec,  # [92:96]
                ext_force_body / sc.force_scale_n,  # [96:99]
                ext_torque_body / sc.torque_scale_nm,  # [99:102]
                dr_vec,  # [102:112]
            ],
            dim=-1,
        )
        return {"policy": actor_obs.clone(), "critic": critic_obs.clone()}
