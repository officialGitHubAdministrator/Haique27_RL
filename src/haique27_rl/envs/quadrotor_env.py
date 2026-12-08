"""CTBR quadrotor environment (Isaac Lab 3.0).

Observation (19):
    e_b (3)  | R (9, world<-body, row major) | omega_b (3) | u_prev (4)

Action (4):
    [df, omega_x_cmd, omega_y_cmd, omega_z_cmd]
    f_cmd <- clip(f_cmd + df * m * g * dt, 0, tw * m * g)

The integral thrust rejects constant disturbances; the body-rate loop is a
PX4-like PID evaluated at the physics rate.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, sample_uniform

from .quadrotor_env_cfg import QuadrotorHoverEnvCfg


class QuadrotorHoverEnv(DirectRLEnv):
    cfg: QuadrotorHoverEnvCfg

    def __init__(self, cfg: QuadrotorHoverEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.drone: Articulation = self.scene["drone"]
        self.num_actions = 4

        self._actions = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self._executed = torch.zeros_like(self._actions)
        self._prev_executed = torch.zeros_like(self._actions)

        self._force_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._force_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._torque_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._torque_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        self._target_local = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_local[:, 2] = self.cfg.hover_height
        self._target_w = torch.zeros(self.num_envs, 3, device=self.device)

        self._quat = torch.zeros(self.num_envs, 4, device=self.device)
        # [FIX 1/6] Isaac Lab 3.0 uses xyzw quaternions; identity is [0, 0, 0, 1]
        self._quat[:, 3] = 1.0
        self._rot = torch.zeros(self.num_envs, 9, device=self.device)
        self._rot[:, 0] = 1.0
        self._rot[:, 4] = 1.0
        self._rot[:, 8] = 1.0

        self._pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._vel_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._ang_vel_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._pos_err_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._pos_err_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._tilt = torch.zeros(self.num_envs, device=self.device)
        self._d_feat = torch.zeros(self.num_envs, 1, device=self.device)
        self._g_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._g_b[:, 2] = 1.0
        self._yaw_cos = torch.ones(self.num_envs, 1, device=self.device)
        self._yaw_sin = torch.zeros(self.num_envs, 1, device=self.device)
        self._target_yaw = torch.zeros(self.num_envs, device=self.device)
        self._cmd_prev = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self._prev_cmd = torch.zeros(self.num_envs, self.num_actions, device=self.device)

        self._delay_steps = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self._act_hist = torch.zeros(
            self.num_envs, max(self.cfg.max_delay_steps, 1), self.num_actions, device=self.device
        )
        self._thrust_cmd = torch.zeros(self.num_envs, device=self.device)
        self._thrust_actual = torch.zeros(self.num_envs, device=self.device)
        self._thrust_trim = torch.zeros(self.num_envs, device=self.device)

        self._rate_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self._rate_cmd_filt = torch.zeros(self.num_envs, 3, device=self.device)
        self._rate_integral = torch.zeros(self.num_envs, 3, device=self.device)
        self._rate_prev_meas = torch.zeros(self.num_envs, 3, device=self.device)
        self._rate_d_filt = torch.zeros(self.num_envs, 3, device=self.device)
        self._rate_gain_scale = torch.ones(self.num_envs, 1, device=self.device)

        self._obs_delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._obs_hist = torch.zeros(
            self.num_envs,
            self.cfg.max_obs_delay_steps + 1,
            self.cfg.frame_obs_dim,
            device=self.device,
        )
        self._policy_hist = torch.zeros(
            self.num_envs,
            self.cfg.history_len,
            self.cfg.frame_obs_dim,
            device=self.device,
        )

        self._mass_scale = torch.ones(self.num_envs, device=self.device)
        self._inertia_scale = torch.ones(self.num_envs, device=self.device)
        self._thrust_gain = torch.ones(self.num_envs, device=self.device)
        self._thrust_to_weight = torch.full(
            (self.num_envs,), self.cfg.thrust_to_weight, device=self.device
        )
        self._torque_scale_fallback = False
        self._mass_warned = False
        self._mass_nominal = None
        self._inertia_nominal = None
        self._wind_vec = torch.zeros(self.num_envs, 3, device=self.device)

        self._dt = self.cfg.sim.dt * self.cfg.decimation
        noise_parts = [self.cfg.noise_pos] * 3
        if self.cfg.use_dfeat:
            noise_parts += [0.0]
        if self.cfg.use_integral:
            noise_parts += [0.0] * 3
        if self.cfg.use_quat:
            noise_parts += [self.cfg.noise_quat] * 4
        elif self.cfg.use_body and self.cfg.use_grav_yaw:
            noise_parts += [0.0] * 3
            if self.cfg.use_yaw:
                noise_parts += [self.cfg.noise_quat] * 2
        else:
            noise_parts += [0.0] * 9
        if self.cfg.use_omega:
            noise_parts += [self.cfg.noise_rate] * 3
        if self.cfg.use_velocity:
            noise_parts += [self.cfg.noise_vel] * 3
        noise_parts += [0.0] * 4
        self._noise_scale = torch.tensor(noise_parts, device=self.device)

        self._episode_sums = {
            key: torch.zeros(self.num_envs, device=self.device)
            for key in (
                "pos",
                "pos_lin",
                "z",
                "vz",
                "vel",
                "att",
                "rate",
                "smooth",
                "alive",
                "crash",
            )
        }
        self._pos_err_sq = torch.zeros(self.num_envs, device=self.device)
        self._pos_err_cnt = torch.zeros(self.num_envs, device=self.device)
        self._yaw_err_sq = torch.zeros(self.num_envs, device=self.device)
        self._yaw_err_cnt = torch.zeros(self.num_envs, device=self.device)
        self._e_int = torch.zeros(self.num_envs, 3, device=self.device)
        self._prev_dist = torch.zeros(self.num_envs, device=self.device)
        self._term_counts = torch.zeros(5, device=self.device)
        self._dr_env_steps = 0
        self._trace = os.getenv("HAIQUE_TRACE", "0") == "1"
        self._trace_step = 0

    # ------------------------------------------------------------------ util
    @staticmethod
    def _t(value):
        return value.torch if hasattr(value, "torch") else value

    @staticmethod
    def _xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
        # [FIX 2/6] Isaac Lab 3.0 root_quat_w is already xyzw; do not permute [1, 2, 3, 0]
        return quat_xyzw

    @staticmethod
    def _rot_from_quat(quat_xyzw: torch.Tensor) -> torch.Tensor:
        """Row-major world<-body rotation matrix from an xyzw quaternion."""
        # [FIX 2/6] Unpack as (x, y, z, w) instead of (w, x, y, z)
        x, y, z, w = quat_xyzw.unbind(-1)
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return torch.stack(
            [
                1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
                2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
                2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
            ],
            dim=-1,
        )

    @staticmethod
    def _yaw_from_quat(quat_xyzw: torch.Tensor) -> torch.Tensor:
        """Yaw angle from an xyzw quaternion (world<-body)."""
        x, y, z, w = quat_xyzw.unbind(-1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _dr_scale(self) -> float:
        if self.cfg.dr_ramp_steps <= 0:
            return float(self.cfg.dr_scale)
        frac = min(1.0, self._dr_env_steps / float(self.cfg.dr_ramp_steps))
        return self.cfg.dr_scale_min + (1.0 - self.cfg.dr_scale_min) * frac

    # ------------------------------------------------------------------ step
    def _pre_physics_step(self, actions: torch.Tensor):
        self._dr_env_steps += self.num_envs

        if self._trace and self._trace_step % 30 == 0:
            p = self._t(self.drone.data.root_pos_w) - self.scene.env_origins
            v = self._t(self.drone.data.root_lin_vel_b)
            q = self._t(self.drone.data.root_quat_w)
            # [FIX 3/6] Compute true pitch from xyzw quaternion (x, y, z, w) without yaw branch-cut
            pitch = math.asin(max(-1.0, min(1.0, 2.0 * float(q[0, 3] * q[0, 1] - q[0, 2] * q[0, 0]))))
            print(
                f"[TRACE] {self._trace_step:4d} p0={[round(x,2) for x in p[0].tolist()]}"
                f" v0={[round(x,2) for x in v[0].tolist()]}"
                f" a={[round(x,2) for x in actions[0].tolist()]}"
                f" pitch={pitch:+.2f}",
                flush=True,
            )
        self._trace_step += 1

        self._actions.copy_(actions)
        # commanded-action history for the observation (no leak)
        self._prev_cmd.copy_(self._cmd_prev)
        self._cmd_prev = actions.clone()

        self._act_hist = torch.roll(self._act_hist, shifts=1, dims=1)
        self._act_hist[:, 0, :] = actions
        idx = (self._delay_steps - 1).clamp(0, self.cfg.max_delay_steps - 1)
        env_idx = torch.arange(self.num_envs, device=self.device)
        self._prev_executed.copy_(self._executed)
        self._executed = self._act_hist[env_idx, idx]

        mass = self.cfg.mass * self._mass_scale
        weight = mass * 9.81
        f_max = self._thrust_to_weight * weight

        # --- action -> rate command + absolute hover-normalised thrust ----
        rate_cmd = (self._executed[:, 1:4] * self.cfg.rate_action_scale).clamp(
            -self.cfg.max_body_rate, self.cfg.max_body_rate
        )
        base_thrust = (
            1.0 + self.cfg.thrust_action_gain * self._executed[:, 0]
        ) * weight * self._thrust_gain

        # --- low-level altitude hold (PX4-like PID), scaled with mass -----
        if self.cfg.enable_altitude_trim:
            pos_w = self._t(self.drone.data.root_pos_w)
            vel_w = self._t(self.drone.data.root_lin_vel_w)
            err_z = self._target_w[:, 2] - pos_w[:, 2]
            m_ratio = mass / max(self.cfg.mass, 1.0e-3)
            self._thrust_trim += self.cfg.trim_ki * m_ratio * err_z * self._dt
            limit = self.cfg.trim_limit * weight
            self._thrust_trim.clamp_(-limit, limit)
            alt_assist = (
                self.cfg.alt_kp * m_ratio * err_z
                - self.cfg.alt_kd * m_ratio * vel_w[:, 2]
                + self._thrust_trim
            )
        else:
            alt_assist = torch.zeros_like(base_thrust)

        thrust_cmd = (base_thrust + alt_assist).clamp(min=0.0)
        thrust_cmd = torch.minimum(thrust_cmd, f_max * 1.2)

        # --- tilt compensation on the command, before the actuator lag ----
        quat = self._t(self.drone.data.root_quat_w)
        if self.cfg.enable_tilt_compensation:
            # [FIX 4/6] In xyzw, x and y are indices 0 and 1 (not 1 and 2)
            cos_tilt = torch.clamp(
                1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2), min=0.30
            )
            thrust_cmd = thrust_cmd / cos_tilt
            thrust_cmd = torch.minimum(thrust_cmd, f_max * 1.2)

        self._thrust_cmd = thrust_cmd

        # normalised command actually sent (for obs / smoothness)
        self._executed = torch.cat(
            [self._executed[:, 0:1], rate_cmd / max(self.cfg.rate_action_scale, 1.0e-3)],
            dim=-1,
        )

        # --- first-order motor lag (applies to the total command) ---------
        alpha = min(1.0, self._dt / max(self.cfg.motor_tau, 1.0e-4))
        self._thrust_actual = self._thrust_actual + alpha * (
            self._thrust_cmd - self._thrust_actual
        )
        thrust = self._thrust_actual.clamp(min=0.0)

        if self.cfg.enable_ground_effect:
            z = self._t(self.drone.data.root_pos_w)[:, 2].clamp(min=0.02)
            ratio = (self.cfg.rotor_radius / (4.0 * z)) ** 2
            ge = (1.0 / (1.0 - ratio)).clamp(1.0, self.cfg.ground_effect_max)
            thrust = thrust * ge

        vel_b = self._t(self.drone.data.root_lin_vel_b)
        speed = torch.norm(vel_b, dim=-1, keepdim=True)

        force_b = torch.zeros(self.num_envs, 3, device=self.device)
        force_b[:, 2] = thrust
        force_b -= self.cfg.drag_linear * vel_b
        force_b -= self.cfg.drag_quadratic * speed * vel_b

        self._rate_cmd.copy_(rate_cmd)
        self._torque_b.zero_()

        force_w = quat_apply(self._xyzw(quat), force_b)

        if self.cfg.enable_pos_hold:
            pos_w_all = self._t(self.drone.data.root_pos_w)
            vel_w_all = self._t(self.drone.data.root_lin_vel_w)
            err_xy = self._target_w[:, :2] - pos_w_all[:, :2]
            vel_xy = vel_w_all[:, :2]
            f_xy = (
                self.cfg.pos_hold_kp * err_xy
                - self.cfg.pos_hold_kd * vel_xy
            )
            limit = (self.cfg.pos_hold_limit * weight).unsqueeze(-1)
            f_norm = f_xy.norm(dim=-1, keepdim=True)
            f_xy = f_xy * (limit / f_norm.clamp(min=1.0e-6)).clamp(max=1.0)
            force_w[:, :2] = force_w[:, :2] + f_xy

        if self.cfg.enable_wind:
            noise = torch.randn(self.num_envs, 3, device=self.device)
            self._wind_vec = (
                self._wind_vec
                - self.cfg.wind_theta * self._wind_vec * self._dt
                + self.cfg.wind_sigma
                * math.sqrt(2.0 * self.cfg.wind_theta * self._dt)
                * noise
            )
            force_w = force_w + self._wind_vec

        self._force_w = force_w

    def _apply_action(self):
        quat = self._t(self.drone.data.root_quat_w)
        ang_vel = self._t(self.drone.data.root_ang_vel_b)

        dt = self.cfg.sim.dt
        a = min(1.0, dt / max(self.cfg.rate_cmd_tau, 1.0e-5))
        self._rate_cmd_filt += a * (self._rate_cmd - self._rate_cmd_filt)

        err = self._rate_cmd_filt - ang_vel
        self._rate_integral += err * dt
        self._rate_integral = self._rate_integral.clamp(
            -self.cfg.rate_i_limit, self.cfg.rate_i_limit
        )

        deriv = -(ang_vel - self._rate_prev_meas) / dt
        self._rate_prev_meas.copy_(ang_vel)
        b = min(1.0, dt / max(self.cfg.gyro_tau, 1.0e-5))
        self._rate_d_filt += b * (deriv - self._rate_d_filt)

        torque = (
            self.cfg.rate_kp * err
            + self.cfg.rate_ki * self._rate_integral
            + self.cfg.rate_kd * self._rate_d_filt
        ) * self._rate_gain_scale
        torque = torque.clamp(-self.cfg.max_torque, self.cfg.max_torque)

        if self._torque_scale_fallback:
            torque = torque / self._inertia_scale.unsqueeze(-1)

        self._torque_w = quat_apply(self._xyzw(quat), torque)

        self._thrust[:, 0, :] = self._force_w
        self._moment[:, 0, :] = self._torque_w

        body_id = 0
        self.drone.set_external_force_and_torque(
            self._thrust, self._moment, body_ids=[body_id], is_global=True
        )

    # ------------------------------------------------------------------ state
    def _update_state(self):
        self._quat = self._t(self.drone.data.root_quat_w)
        self._rot = self._rot_from_quat(self._quat)
        self._pos_w = self._t(self.drone.data.root_pos_w)
        self._vel_b = self._t(self.drone.data.root_lin_vel_b)
        self._vel_w = self._t(self.drone.data.root_lin_vel_w)
        self._ang_vel_b = self._t(self.drone.data.root_ang_vel_b)
        self._pos_err_w = self._target_w - self._pos_w
        self._pos_err_b = quat_apply_inverse(self._xyzw(self._quat), self._pos_err_w)
        # [FIX 5/6] In xyzw, x and y are indices 0 and 1 (not 1 and 2)
        self._tilt = torch.acos(
            torch.clamp(
                1.0 - 2.0 * (self._quat[:, 0] ** 2 + self._quat[:, 1] ** 2), -1.0, 1.0
            )
        )
        # compressed distance feature: log1p(norm(e_w)), shape (N, 1)
        dist = torch.norm(self._pos_err_w, dim=-1, keepdim=True)
        self._d_feat = torch.log1p(dist)
        # gravity direction in body frame = third row of R (world<-body)
        self._g_b = self._rot[:, 6:9]
        yaw = self._yaw_from_quat(self._quat)
        dpsi = self._target_yaw - yaw
        self._yaw_cos = torch.cos(dpsi).unsqueeze(-1)
        self._yaw_sin = torch.sin(dpsi).unsqueeze(-1)

    def _compute_terminated(self) -> torch.Tensor:
        local = self._pos_w - self.scene.env_origins
        z = local[:, 2]
        xy = torch.norm(local[:, :2], dim=-1)
        spin = torch.norm(self._ang_vel_b, dim=-1)
        return (
            (z < self.cfg.min_height)
            | (z > self.cfg.max_height)
            | (self._tilt > self.cfg.max_tilt)
            | (xy > self.cfg.max_xy)
            | (spin > self.cfg.max_body_rate_guard)
        )

    def _get_observations(self) -> dict:
        self._update_state()
        self._e_int = (self._e_int + self._pos_err_w * self._dt).clamp(
            -self.cfg.integral_limit, self.cfg.integral_limit
        )
        if self.cfg.use_body:
            e_vec = self._pos_err_b
        else:
            e_vec = self._pos_err_w
        parts = [e_vec]
        if self.cfg.use_dfeat:
            parts.append(self._d_feat)
        if self.cfg.use_integral:
            if self.cfg.use_body:
                parts.append(
                    quat_apply_inverse(self._xyzw(self._quat), self._e_int)
                )
            else:
                parts.append(self._e_int)
        if self.cfg.use_quat:
            parts.append(self._quat)
        elif self.cfg.use_body and self.cfg.use_grav_yaw:
            parts.append(self._g_b)
            if self.cfg.use_yaw:
                parts.append(self._yaw_cos)
                parts.append(self._yaw_sin)
        else:
            parts.append(self._rot)
        if self.cfg.use_omega:
            parts.append(self._ang_vel_b)
        if self.cfg.use_velocity:
            parts.append(self._vel_b if self.cfg.use_body else self._vel_w)
        # previous command the policy actually sent; use executed only for the
        # deliberate leak-ablation (HAIQUE_OBS_LEAK=1)
        parts.append(self._executed if self.cfg.use_leak else self._cmd_prev)
        obs = torch.cat(parts, dim=-1)

        if self.cfg.enable_obs_noise:
            obs = obs + self._noise_scale * torch.randn_like(obs)

        self._obs_hist = torch.roll(self._obs_hist, shifts=1, dims=1)
        self._obs_hist[:, 0, :] = obs
        delay = torch.where(
            self.episode_length_buf.long() < self._obs_delay,
            torch.zeros_like(self._obs_delay),
            self._obs_delay,
        ).clamp(0, self.cfg.max_obs_delay_steps)
        idx = torch.arange(self.num_envs, device=self.device)
        frame = self._obs_hist[idx, delay]

        if self.cfg.history_len > 1:
            just_reset = self.episode_length_buf <= 1
            if just_reset.any():
                self._policy_hist[just_reset] = frame[just_reset].unsqueeze(1).expand(
                    -1, self.cfg.history_len, -1
                )
            self._policy_hist = torch.roll(self._policy_hist, shifts=1, dims=1)
            self._policy_hist[:, 0, :] = frame
            out = self._policy_hist.reshape(self.num_envs, -1)
        else:
            out = frame
        return {"policy": out}

    # ------------------------------------------------------------------ reward
    def _get_rewards(self) -> torch.Tensor:
        self._update_state()
        pos_err = torch.norm(self._pos_err_b, dim=-1)
        vel_err = torch.norm(self._vel_b, dim=-1)
        rate_track = torch.norm(self._ang_vel_b - self._rate_cmd, dim=-1)
        smooth = torch.norm(self._cmd_prev - self._prev_cmd, dim=-1)
        terminated = self._compute_terminated()

        terms = {
            "pos": self.cfg.w_pos * torch.exp(-(pos_err**2) / self.cfg.sigma_pos),
            "progress": self.cfg.w_progress * (self._prev_dist - pos_err),
            "pos_lin": -self.cfg.w_pos_lin * pos_err,
            "z": -self.cfg.w_z * torch.abs(self._pos_err_w[:, 2]),
            "vz": -self.cfg.w_vz * torch.abs(self._vel_b[:, 2]),
            "vel": self.cfg.w_vel * torch.exp(-(vel_err**2) / self.cfg.sigma_vel),
            "att": self.cfg.w_att * torch.exp(-(self._tilt**2) / self.cfg.sigma_att),
            "tilt": -self.cfg.w_tilt * self._tilt**2,
            "body_rate": -self.cfg.w_body_rate
            * (self._ang_vel_b[:, 0] ** 2 + self._ang_vel_b[:, 1] ** 2),
            "cmd": -self.cfg.w_cmd
            * (self._rate_cmd[:, 0] ** 2 + self._rate_cmd[:, 1] ** 2),
            "rate": -self.cfg.w_rate * rate_track**2,
            "yaw": -self.cfg.w_yaw * self._ang_vel_b[:, 2] ** 2,
            "yaw_track": -self.cfg.w_yaw_track * (1.0 - self._yaw_cos[:, 0]),
            "smooth": -self.cfg.w_smooth * smooth**2,
            "alive": self.cfg.r_alive * torch.ones_like(pos_err),
            "crash": -self.cfg.crash_penalty * terminated.float(),
        }
        reward = torch.stack(list(terms.values()), dim=0).sum(dim=0)
        reward = reward * self.cfg.reward_scale

        for key, value in terms.items():
            if key not in self._episode_sums:
                self._episode_sums[key] = torch.zeros_like(value)
            self._episode_sums[key] += value
        self._pos_err_sq += pos_err**2
        self._pos_err_cnt += 1.0
        yaw_err = torch.atan2(self._yaw_sin[:, 0], self._yaw_cos[:, 0]).abs()
        self._yaw_err_sq += yaw_err**2
        self._yaw_err_cnt += 1.0
        self._prev_dist.copy_(pos_err)
        return reward

    # ------------------------------------------------------------------ done
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._update_state()
        return self._compute_terminated(), self.episode_length_buf >= self.max_episode_length - 1

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == 0:
            return

        full_reset = len(env_ids) == self.num_envs

        extras = {}
        for key in self._episode_sums:
            extras[f"Episode_Reward/{key}"] = (
                torch.mean(self._episode_sums[key][env_ids]) / self.max_episode_length_s
            )
            self._episode_sums[key][env_ids] = 0.0

        pos_now = self._pos_w[env_ids]
        extras["Metrics/final_distance_to_goal"] = torch.norm(
            self._target_w[env_ids] - pos_now, dim=-1
        ).mean()
        extras["Metrics/hover_rmse"] = torch.sqrt(
            self._pos_err_sq[env_ids] / self._pos_err_cnt[env_ids].clamp(min=1.0)
        ).mean()
        extras["Metrics/yaw_rmse"] = torch.sqrt(
            self._yaw_err_sq[env_ids] / self._yaw_err_cnt[env_ids].clamp(min=1.0)
        ).mean()
        self._pos_err_sq[env_ids] = 0.0
        self._pos_err_cnt[env_ids] = 0.0
        self._yaw_err_sq[env_ids] = 0.0
        self._yaw_err_cnt[env_ids] = 0.0

        local = pos_now - self.scene.env_origins[env_ids]
        self._term_counts[0] += (local[:, 2] < self.cfg.min_height).sum()
        self._term_counts[1] += (self._tilt[env_ids] > self.cfg.max_tilt).sum()
        self._term_counts[2] += (torch.norm(local[:, :2], dim=-1) > self.cfg.max_xy).sum()
        self._term_counts[3] += (
            torch.norm(self._ang_vel_b[env_ids], dim=-1) > self.cfg.max_body_rate_guard
        ).sum()
        total = self._term_counts.sum().clamp(min=1.0)
        self._term_counts[4] += (
            self.episode_length_buf[env_ids] >= self.max_episode_length - 1
        ).sum()
        total = self._term_counts.sum().clamp(min=1.0)
        extras["Episode_Termination/low"] = self._term_counts[0] / total
        extras["Episode_Termination/tilt"] = self._term_counts[1] / total
        extras["Episode_Termination/xy"] = self._term_counts[2] / total
        extras["Episode_Termination/spin"] = self._term_counts[3] / total
        extras["Episode_Termination/timeout"] = self._term_counts[4] / total
        extras["Metrics/dr_scale"] = torch.tensor(self._dr_scale(), device=self.device)
        self.extras["log"] = extras
        self._term_counts.zero_()

        try:
            self.drone.reset(env_ids)
        except Exception:  # noqa: BLE001
            pass
        super()._reset_idx(env_ids)

        if full_reset:
            self.episode_length_buf = torch.randint_like(
                self.episode_length_buf, high=int(self.max_episode_length)
            )

        n = len(env_ids)
        self._sample_domain(env_ids, n)

        origin = self.scene.env_origins[env_ids]
        if self.cfg.waypoint_radius > 0.0:
            radius = torch.sqrt(torch.rand(n, device=self.device)) * self.cfg.waypoint_radius
            theta = torch.rand(n, device=self.device) * 2.0 * math.pi
            self._target_local[env_ids, 0] = radius * torch.cos(theta)
            self._target_local[env_ids, 1] = radius * torch.sin(theta)
        else:
            self._target_local[env_ids, 0] = 0.0
            self._target_local[env_ids, 1] = 0.0
        self._target_local[env_ids, 2] = self.cfg.hover_height
        self._target_w[env_ids] = self._target_local[env_ids] + origin

        local_pos = self._target_local[env_ids].clone()
        local_pos[:, 0] += sample_uniform(
            -self.cfg.init_xy_range, self.cfg.init_xy_range, (n,), self.device
        )
        local_pos[:, 1] += sample_uniform(
            -self.cfg.init_xy_range, self.cfg.init_xy_range, (n,), self.device
        )
        local_pos[:, 2] += sample_uniform(
            -self.cfg.init_z_range, self.cfg.init_z_range, (n,), self.device
        )

        self._prev_dist[env_ids] = torch.norm(
            self._target_local[env_ids] - local_pos, dim=-1
        )

        # target yaw: nose toward the waypoint, or hold zero
        if self.cfg.yaw_to_target and self.cfg.waypoint_radius > 0.0:
            self._target_yaw[env_ids] = torch.atan2(
                self._target_local[env_ids, 1], self._target_local[env_ids, 0]
            )
        else:
            self._target_yaw[env_ids] = 0.0

        yaw = sample_uniform(-math.pi, math.pi, (n,), self.device)
        quat = torch.zeros(n, 4, device=self.device)
        # [FIX 6/6] In xyzw, z is index 2 and w is index 3 (was writing w->0, z->3)
        quat[:, 2] = torch.sin(yaw * 0.5)
        quat[:, 3] = torch.cos(yaw * 0.5)

        root_pose = torch.cat([local_pos + origin, quat], dim=-1)
        root_vel = torch.zeros(n, 6, device=self.device)
        try:
            self.drone.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            self.drone.write_root_velocity_to_sim_index(
                root_velocity=root_vel, env_ids=env_ids
            )
        except AttributeError:
            self.drone.write_root_pose_to_sim(root_pose, env_ids)
            self.drone.write_root_velocity_to_sim(root_vel, env_ids)

        # start the thrust command at the (DR-scaled) hover value
        mass = self.cfg.mass * self._mass_scale[env_ids]
        hover_thrust = mass * 9.81
        self._thrust_cmd[env_ids] = hover_thrust
        self._thrust_actual[env_ids] = hover_thrust
        self._thrust_trim[env_ids] = 0.0

        self._actions[env_ids] = 0.0
        self._executed[env_ids] = 0.0
        self._prev_executed[env_ids] = 0.0
        self._cmd_prev[env_ids] = 0.0
        self._prev_cmd[env_ids] = 0.0
        self._act_hist[env_ids] = 0.0
        self._rate_cmd[env_ids] = 0.0
        self._rate_cmd_filt[env_ids] = 0.0
        self._rate_integral[env_ids] = 0.0
        self._rate_prev_meas[env_ids] = 0.0
        self._rate_d_filt[env_ids] = 0.0
        self._obs_hist[env_ids] = 0.0
        self._policy_hist[env_ids] = 0.0
        self._e_int[env_ids] = 0.0
        self._force_w[env_ids] = 0.0
        self._torque_w[env_ids] = 0.0

    # ------------------------------------------------------------------ DR
    def _sample_domain(self, env_ids: torch.Tensor, n: int):
        if self.cfg.enable_wind:
            self._wind_vec[env_ids] = self.cfg.wind_sigma * torch.randn(
                n, 3, device=self.device
            )
        else:
            self._wind_vec[env_ids] = 0.0

        if not self.cfg.enable_dr:
            self._mass_scale[env_ids] = 1.0
            self._inertia_scale[env_ids] = 1.0
            self._thrust_to_weight[env_ids] = self.cfg.thrust_to_weight
            self._thrust_gain[env_ids] = 1.0
        else:
            s = self._dr_scale()

            def blend(lo: float, hi: float, nominal: float) -> torch.Tensor:
                u = torch.rand(n, device=self.device)
                sample = lo + (hi - lo) * u
                return nominal + (sample - nominal) * s

            self._mass_scale[env_ids] = blend(self.cfg.mass_lo, self.cfg.mass_hi, 1.0)
            self._inertia_scale[env_ids] = blend(
                self.cfg.inertia_lo, self.cfg.inertia_hi, 1.0
            )
            self._thrust_to_weight[env_ids] = blend(
                self.cfg.tw_lo, self.cfg.tw_hi, self.cfg.thrust_to_weight
            )
            self._thrust_gain[env_ids] = blend(
                self.cfg.thrust_gain_lo, self.cfg.thrust_gain_hi, 1.0
            )
            self._rate_gain_scale[env_ids, 0] = 1.0 + (
                torch.rand(n, device=self.device) * 2.0 - 1.0
            ) * self.cfg.rate_gain_range * s

            if self.cfg.randomize_mass:
                self._apply_mass(env_ids)
            if self.cfg.randomize_inertia:
                self._apply_inertia(env_ids)

        if self.cfg.enable_delay:
            self._delay_steps[env_ids] = torch.randint(
                1, self.cfg.max_delay_steps + 1, (n,), device=self.device
            )
        else:
            self._delay_steps[env_ids] = 1

        if self.cfg.enable_sensor_delay:
            self._obs_delay[env_ids] = torch.randint(
                0, self.cfg.max_obs_delay_steps + 1, (n,), device=self.device
            )
        else:
            self._obs_delay[env_ids] = 0

        if not self.cfg.enable_dr:
            self._rate_gain_scale[env_ids, 0] = 1.0

    # ------------------------------------------------------------------ physx DR
    def _rigid_view(self):
        for name in ("root_view", "root_physx_view"):
            candidate = getattr(self.drone, name, None)
            if candidate is not None and hasattr(candidate, "set_masses"):
                return candidate
        return None

    def _apply_mass(self, env_ids: torch.Tensor):
        view = self._rigid_view()
        if view is None:
            if not self._mass_warned:
                print("[QuadrotorHoverEnv] no PhysX view, mass DR disabled")
                self._mass_warned = True
            return

        try:
            raw = np.array(view.get_masses(), copy=True)
            if self._mass_nominal is None:
                self._mass_nominal = raw.copy()
            out = self._mass_nominal.copy()
            shape = out.shape
            if out.size % self.num_envs == 0:
                out = out.reshape(self.num_envs, -1)
            idx = env_ids.detach().cpu().numpy()
            scale = self._mass_scale[env_ids].detach().cpu().numpy()
            out[idx] = out[idx] * scale.reshape(-1, *([1] * (out.ndim - 1)))
            view.set_masses(
                torch.as_tensor(out.reshape(shape), device=self.device, dtype=torch.float32),
                torch.as_tensor(idx, device=self.device, dtype=torch.long),
            )
        except Exception as exc:  # noqa: BLE001 - backend may not support mass DR
            if not self._mass_warned:
                print(f"[QuadrotorHoverEnv] mass DR disabled: {exc}")
                self._mass_warned = True

    def _apply_inertia(self, env_ids: torch.Tensor):
        view = self._rigid_view()
        if view is None or not hasattr(view, "set_inertias"):
            if not getattr(self, "_inertia_warned", False):
                print("[QuadrotorHoverEnv] inertia DR via torque scaling")
                self._inertia_warned = True
            self._torque_scale_fallback = True
            return

        try:
            raw = np.array(view.get_inertias(), copy=True)
            if self._inertia_nominal is None:
                self._inertia_nominal = raw.copy()
            out = self._inertia_nominal.copy()
            shape = out.shape
            if out.size % self.num_envs == 0:
                out = out.reshape(self.num_envs, -1)
            idx = env_ids.detach().cpu().numpy()
            scale = (
                self._mass_scale[env_ids] * self._inertia_scale[env_ids]
            ).detach().cpu().numpy()
            out[idx] = out[idx] * scale.reshape(-1, *([1] * (out.ndim - 1)))
            view.set_inertias(
                torch.as_tensor(out.reshape(shape), device=self.device, dtype=torch.float32),
                torch.as_tensor(idx, device=self.device, dtype=torch.long),
            )
            self._torque_scale_fallback = False
        except Exception as exc:  # noqa: BLE001
            if not getattr(self, "_inertia_warned", False):
                print(f"[QuadrotorHoverEnv] inertia DR via torque scaling: {exc}")
                self._inertia_warned = True
            self._torque_scale_fallback = True
