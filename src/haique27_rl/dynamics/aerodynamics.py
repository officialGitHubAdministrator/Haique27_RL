"""Aerodynamics model: Cheeseman-Bennett ground effect, body drag, and OU turbulent wind.

Pure PyTorch + Python stdlib implementation (zero Isaac Sim dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass
class AerodynamicsCfg:
    """Configuration for quadrotor aerodynamic disturbances."""

    enable_ground_effect: bool = True
    rotor_radius: float = 0.0889  # 7-inch prop radius (m)
    ground_effect_max: float = 1.5
    ground_effect_min_z: float = 0.02
    drag_linear: float | tuple[float, float, float] = 0.12
    drag_quadratic: float | tuple[float, float, float] = 0.02
    enable_wind: bool = False
    wind_theta: float = 0.5  # s^-1
    wind_sigma: float = 1.5  # N
    wind_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _to_vec3(value: float | tuple[float, float, float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(value, (int, float)):
        return torch.full((3,), float(value), device=device, dtype=dtype)
    return torch.tensor(value, device=device, dtype=dtype)


class AerodynamicsModel:
    """Vectorized ground effect, linear/quadratic FLU body drag, and world-ENU OU wind."""

    def __init__(
        self,
        cfg: AerodynamicsCfg,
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

        self._c1 = _to_vec3(cfg.drag_linear, self.device, self.dtype)
        self._c2 = _to_vec3(cfg.drag_quadratic, self.device, self.dtype)
        self._drag_scale = torch.ones((num_envs, 1), device=self.device, dtype=self.dtype)

        self._wind_mean = torch.tensor(cfg.wind_mean, device=self.device, dtype=self.dtype)
        self._wind_sigma = torch.full((num_envs, 1), cfg.wind_sigma, device=self.device, dtype=self.dtype)
        self._wind_force_w = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)

    def reset(self, env_ids: torch.Tensor | None = None, sample_stationary: bool = True) -> None:
        """Reset OU wind state (either stationary sample or zero/mean)."""
        if not self.cfg.enable_wind:
            if env_ids is None:
                self._wind_force_w.zero_()
            else:
                self._wind_force_w[env_ids] = 0.0
            return

        if env_ids is None:
            if sample_stationary:
                noise = torch.randn_like(self._wind_force_w)
                self._wind_force_w.copy_(self._wind_mean + self._wind_sigma * noise)
            else:
                self._wind_force_w.copy_(self._wind_mean.unsqueeze(0).expand(self.num_envs, 3))
        else:
            if sample_stationary:
                noise = torch.randn((len(env_ids), 3), device=self.device, dtype=self.dtype)
                self._wind_force_w[env_ids] = self._wind_mean + self._wind_sigma[env_ids] * noise
            else:
                self._wind_force_w[env_ids] = self._wind_mean

    def set_domain_params(
        self,
        env_ids: torch.Tensor | None = None,
        drag_scale: torch.Tensor | None = None,
        wind_sigma: torch.Tensor | None = None,
    ) -> None:
        """Update per-environment aerodynamic drag multiplier and/or wind std dev (N)."""
        if drag_scale is not None:
            ds = self._format_scale(drag_scale)
            if env_ids is None:
                self._drag_scale.copy_(ds)
            else:
                self._drag_scale[env_ids] = ds
        if wind_sigma is not None:
            ws = self._format_scale(wind_sigma)
            if env_ids is None:
                self._wind_sigma.copy_(ws)
            else:
                self._wind_sigma[env_ids] = ws

    def _format_scale(self, param: torch.Tensor) -> torch.Tensor:
        p = param.to(device=self.device, dtype=self.dtype)
        if p.ndim == 0:
            return p.view(1, 1)
        if p.ndim == 1:
            return p.unsqueeze(-1)
        return p

    def compute_ground_effect_factor(self, local_z: torch.Tensor) -> torch.Tensor:
        """Compute singularity-safe Cheeseman-Bennett ground effect multiplier in ``[1.0, ground_effect_max]``."""
        if not self.cfg.enable_ground_effect:
            return torch.ones_like(local_z)
        z = torch.clamp(local_z, min=self.cfg.ground_effect_min_z)
        ratio = (self.cfg.rotor_radius / (4.0 * z)) ** 2
        denom = torch.clamp(1.0 - ratio, min=1.0 / self.cfg.ground_effect_max)
        return 1.0 / denom

    def compute_body_drag(
        self,
        vel_b_flu: torch.Tensor,
        drag_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute linear + quadratic body aerodynamic drag force (N) in FLU frame."""
        scale = self._drag_scale if drag_scale is None else self._format_scale(drag_scale)
        speed = torch.linalg.norm(vel_b_flu, dim=-1, keepdim=True)
        return -scale * (self._c1 * vel_b_flu + self._c2 * speed * vel_b_flu)

    def step_wind(
        self,
        dt: float,
        wind_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance exact discrete-time Ornstein-Uhlenbeck turbulent wind force in world ENU frame."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}.")
        if not self.cfg.enable_wind:
            self._wind_force_w.zero_()
            return self._wind_force_w

        sigma = self._wind_sigma if wind_sigma is None else self._format_scale(wind_sigma)
        phi = math.exp(-self.cfg.wind_theta * dt)
        noise_std = math.sqrt(max(1.0 - phi * phi, 0.0))
        eps = torch.randn_like(self._wind_force_w)
        self._wind_force_w = (
            self._wind_mean + phi * (self._wind_force_w - self._wind_mean) + sigma * noise_std * eps
        )
        return self._wind_force_w

    @property
    def wind_force_w(self) -> torch.Tensor:
        """Current world ENU wind disturbance force of shape ``(num_envs, 3)`` in Newtons."""
        return self._wind_force_w
