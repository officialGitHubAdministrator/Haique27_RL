"""200 Hz PX4-representative inner body-rate PID controller and FLU 4-motor X-frame mixer.

Pure PyTorch + stdlib implementation (zero Isaac Sim dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from quadrotor_rl.dynamics.propulsion import C_TAU_NOMINAL


@dataclass
class QuadrotorMixerCfg:
    """X-frame 4-motor geometry for FLU (+X forward, +Y left, +Z up)."""

    arm_xy: float = 0.1043  # m (0.1475 * cos(45 deg))
    c_tau: float = C_TAU_NOMINAL  # m (k_tau / k_f)


class QuadrotorMixer:
    """PX4 Quad-X 4-motor mixer and forward wrench allocator in FLU frame.

    Motor numbering (0-indexed, PX4 Quad-X positions in FLU):
        - M0: Front-Right (+d, -d), CCW spin -> reaction torque -c_tau * f0
        - M1: Rear-Left  (-d, +d), CCW spin -> reaction torque -c_tau * f1
        - M2: Front-Left (+d, +d), CW  spin -> reaction torque +c_tau * f2
        - M3: Rear-Right (-d, -d), CW  spin -> reaction torque +c_tau * f3
    """

    def __init__(
        self,
        cfg: QuadrotorMixerCfg,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if cfg.arm_xy <= 0 or cfg.c_tau <= 0:
            raise ValueError(f"arm_xy and c_tau must be positive, got arm_xy={cfg.arm_xy}, c_tau={cfg.c_tau}.")
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype

        d = cfg.arm_xy
        c = cfg.c_tau
        self._allocation_matrix = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-d, d, d, -d],
                [-d, d, -d, d],
                [-c, -c, c, c],
            ],
            device=self.device,
            dtype=self.dtype,
        )
        self._mixing_matrix = 0.25 * torch.tensor(
            [
                [1.0, -1.0 / d, -1.0 / d, -1.0 / c],
                [1.0, 1.0 / d, 1.0 / d, -1.0 / c],
                [1.0, 1.0 / d, -1.0 / d, 1.0 / c],
                [1.0, -1.0 / d, 1.0 / d, 1.0 / c],
            ],
            device=self.device,
            dtype=self.dtype,
        )

    def allocate(self, collective_thrust_N: torch.Tensor, torque_b: torch.Tensor) -> torch.Tensor:
        """Allocate collective thrust ``(N,)`` and body torque ``(N, 3)`` to 4 motor commands ``(N, 4)``."""
        wrench = torch.cat([collective_thrust_N.unsqueeze(-1), torque_b], dim=-1)
        return wrench @ self._mixing_matrix.T

    def forces_to_wrench(self, motor_thrusts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct ``(collective_thrust_N, torque_b)`` from 4 motor thrusts ``(..., 4)``."""
        wrench = motor_thrusts @ self._allocation_matrix.T
        return wrench[..., 0], wrench[..., 1:4]

    @property
    def allocation_matrix(self) -> torch.Tensor:
        """4x4 forward allocation matrix ``M`` mapping motor thrusts to ``[F_z, tau_x, tau_y, tau_z]``."""
        return self._allocation_matrix

    @property
    def mixing_matrix(self) -> torch.Tensor:
        """4x4 analytical inverse mixing matrix ``M^{-1}``."""
        return self._mixing_matrix


@dataclass
class RateControllerCfg:
    """Configuration for 200 Hz PX4-representative inner body-rate PID controller."""

    kp: tuple[float, float, float] = (0.10, 0.10, 0.14)
    ki: tuple[float, float, float] = (0.05, 0.05, 0.04)
    kd: tuple[float, float, float] = (0.0025, 0.0025, 0.0)
    i_limit: tuple[float, float, float] = (0.25, 0.25, 0.25)
    cmd_tau: float = 0.025
    gyro_tau: float = 0.005
    max_torque: tuple[float, float, float] | None = None


class RateController:
    """Vectorized 200 Hz body-rate PID with command LPF, D-on-measurement, gyro LPF, and anti-windup."""

    def __init__(
        self,
        cfg: RateControllerCfg,
        num_envs: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}.")
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dtype = dtype

        self._kp = torch.tensor(cfg.kp, device=self.device, dtype=self.dtype)
        self._ki = torch.tensor(cfg.ki, device=self.device, dtype=self.dtype)
        self._kd = torch.tensor(cfg.kd, device=self.device, dtype=self.dtype)
        self._i_limit = torch.tensor(cfg.i_limit, device=self.device, dtype=self.dtype)
        self._max_torque = (
            torch.tensor(cfg.max_torque, device=self.device, dtype=self.dtype)
            if cfg.max_torque is not None
            else None
        )

        self._cmd_filtered = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)
        self._integral = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)
        self._prev_integral = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)
        self._prev_omega = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)
        self._d_filtered = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)
        self._rate_gain_scale = torch.ones((num_envs, 3), device=self.device, dtype=self.dtype)
        self._last_error = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)
        self._last_tau_req = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)

    def reset(self, env_ids: torch.Tensor | None = None, init_omega_b: torch.Tensor | None = None) -> None:
        """Reset rate controller filter and integrator states for selected environments."""
        if env_ids is None:
            self._cmd_filtered.zero_()
            self._integral.zero_()
            self._prev_integral.zero_()
            self._d_filtered.zero_()
            self._last_error.zero_()
            self._last_tau_req.zero_()
            if init_omega_b is not None:
                self._prev_omega.copy_(init_omega_b.to(device=self.device, dtype=self.dtype))
            else:
                self._prev_omega.zero_()
        else:
            self._cmd_filtered[env_ids] = 0.0
            self._integral[env_ids] = 0.0
            self._prev_integral[env_ids] = 0.0
            self._d_filtered[env_ids] = 0.0
            self._last_error[env_ids] = 0.0
            self._last_tau_req[env_ids] = 0.0
            if init_omega_b is not None:
                self._prev_omega[env_ids] = init_omega_b.to(device=self.device, dtype=self.dtype)
            else:
                self._prev_omega[env_ids] = 0.0

    def set_domain_params(
        self,
        env_ids: torch.Tensor | None = None,
        rate_gain_scale: torch.Tensor | None = None,
    ) -> None:
        """Update per-environment rate PID gain multiplier (scalar or 3-axis per env)."""
        if rate_gain_scale is None:
            return
        scale = self._format_gain_scale(rate_gain_scale, num_items=self.num_envs if env_ids is None else len(env_ids))
        if env_ids is None:
            self._rate_gain_scale.copy_(scale)
        else:
            self._rate_gain_scale[env_ids] = scale

    def _format_gain_scale(self, gain: torch.Tensor, num_items: int) -> torch.Tensor:
        g = gain.to(device=self.device, dtype=self.dtype)
        if g.ndim == 0:
            return g.view(1, 1).expand(num_items, 3)
        if g.ndim == 1:
            return g.unsqueeze(-1).expand(num_items, 3)
        if g.ndim == 2 and g.shape[1] == 1:
            return g.expand(num_items, 3)
        return g

    def step(
        self,
        omega_cmd_flu: torch.Tensor,
        omega_b_flu: torch.Tensor,
        dt: float,
        rate_gain_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute one inner-loop PID torque demand ``(num_envs, 3)`` in FLU body frame."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}.")

        a = min(1.0, dt / max(self.cfg.cmd_tau, 1e-5))
        self._cmd_filtered = self._cmd_filtered + a * (omega_cmd_flu - self._cmd_filtered)

        error = self._cmd_filtered - omega_b_flu
        self._prev_integral.copy_(self._integral)
        self._integral = torch.clamp(self._integral + error * dt, min=-self._i_limit, max=self._i_limit)

        deriv_raw = -(omega_b_flu - self._prev_omega) / dt
        self._prev_omega.copy_(omega_b_flu)
        b = min(1.0, dt / max(self.cfg.gyro_tau, 1e-5))
        self._d_filtered = self._d_filtered + b * (deriv_raw - self._d_filtered)

        gain = (
            self._rate_gain_scale
            if rate_gain_scale is None
            else self._format_gain_scale(rate_gain_scale, num_items=self.num_envs)
        )
        tau_req = (self._kp * error + self._ki * self._integral + self._kd * self._d_filtered) * gain
        if self._max_torque is not None:
            tau_req = torch.clamp(tau_req, min=-self._max_torque, max=self._max_torque)

        self._last_error = error
        self._last_tau_req = tau_req
        return tau_req

    def apply_anti_windup(self, tau_achieved: torch.Tensor) -> None:
        """Roll back integrator update on axes saturated in the direction of rate error."""
        delta_tau = self._last_tau_req - tau_achieved
        saturated_same_sign = (torch.abs(delta_tau) > 1e-4) & ((self._last_error * delta_tau) > 0.0)
        self._integral = torch.where(saturated_same_sign, self._prev_integral, self._integral)
