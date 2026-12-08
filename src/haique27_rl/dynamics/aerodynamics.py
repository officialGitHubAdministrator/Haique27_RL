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
    wind_z_scale: float = 1.0  # anisotropic vertical wind multiplier relative to XY wind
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
        if float(cfg.wind_z_scale) < 0.0:
            raise ValueError(f"wind_z_scale must be >= 0, got {cfg.wind_z_scale}.")
        if float(cfg.wind_theta) < 0.0:
            raise ValueError(f"wind_theta must be >= 0, got {cfg.wind_theta}.")
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dtype = dtype

        self._c1 = _to_vec3(cfg.drag_linear, self.device, self.dtype)
        self._c2 = _to_vec3(cfg.drag_quadratic, self.device, self.dtype)
        self._drag_scale = torch.ones((num_envs, 1), device=self.device, dtype=self.dtype)

        self._wind_mean = (
            torch.tensor(cfg.wind_mean, device=self.device, dtype=self.dtype)
            .view(1, 3)
            .expand(num_envs, 3)
            .clone()
        )
        self._wind_sigma = torch.full((num_envs, 1), float(cfg.wind_sigma), device=self.device, dtype=self.dtype)
        self._cached_wind_theta = float(cfg.wind_theta)
        self._wind_theta = torch.full((num_envs, 1), self._cached_wind_theta, device=self.device, dtype=self.dtype)
        self._cached_wind_z_scale = float(cfg.wind_z_scale)
        self._wind_axis_scale = torch.tensor([1.0, 1.0, self._cached_wind_z_scale], device=self.device, dtype=self.dtype)
        self._wind_force_w = torch.zeros((num_envs, 3), device=self.device, dtype=self.dtype)

    def _sync_wind_axis_scale(self) -> torch.Tensor:
        z_s = float(self.cfg.wind_z_scale)
        if z_s < 0.0:
            raise ValueError(f"wind_z_scale must be >= 0, got {z_s}.")
        if z_s != self._cached_wind_z_scale:
            self._cached_wind_z_scale = z_s
            self._wind_axis_scale = torch.tensor([1.0, 1.0, z_s], device=self.device, dtype=self.dtype)
        return self._wind_axis_scale

    def _sync_wind_theta(self) -> torch.Tensor:
        th = float(self.cfg.wind_theta)
        if th < 0.0:
            raise ValueError(f"wind_theta must be >= 0, got {th}.")
        if th != self._cached_wind_theta:
            self._cached_wind_theta = th
            self._wind_theta.fill_(th)
        return self._wind_theta

    def _slice_wind_mean(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        if self._wind_mean.ndim == 1:
            return self._wind_mean.unsqueeze(0)
        if env_ids is None:
            return self._wind_mean
        return self._wind_mean[env_ids]

    def reset(self, env_ids: torch.Tensor | None = None, sample_stationary: bool = True) -> None:
        """Reset OU wind state (either stationary sample around wind_mean or wind_mean)."""
        if not self.cfg.enable_wind:
            if env_ids is None:
                self._wind_force_w.zero_()
            else:
                self._wind_force_w[env_ids] = 0.0
            return

        axis_scale = self._sync_wind_axis_scale()
        mean_slice = self._slice_wind_mean(env_ids)
        if env_ids is None:
            if sample_stationary:
                noise = torch.randn_like(self._wind_force_w)
                self._wind_force_w.copy_(mean_slice + self._wind_sigma * axis_scale * noise)
            else:
                self._wind_force_w.copy_(mean_slice.expand(self.num_envs, 3))
        else:
            if sample_stationary:
                noise = torch.randn((len(env_ids), 3), device=self.device, dtype=self.dtype)
                self._wind_force_w[env_ids] = mean_slice + self._wind_sigma[env_ids] * axis_scale * noise
            else:
                self._wind_force_w[env_ids] = mean_slice

    def set_domain_params(
        self,
        env_ids: torch.Tensor | None = None,
        drag_scale: torch.Tensor | None = None,
        wind_sigma: torch.Tensor | None = None,
        wind_mean: torch.Tensor | None = None,
        wind_theta: torch.Tensor | None = None,
    ) -> None:
        """Update per-environment aerodynamic drag multiplier, wind mean (N), gust std dev (N), and OU theta (1/tau)."""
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
        if wind_mean is not None:
            wm = wind_mean.to(device=self.device, dtype=self.dtype)
            if wm.ndim == 1:
                wm = wm.view(1, 3)
            if self._wind_mean.ndim == 1:
                self._wind_mean = self._wind_mean.view(1, 3).expand(self.num_envs, 3).clone()
            if env_ids is None:
                self._wind_mean.copy_(wm.expand(self.num_envs, 3))
            else:
                self._wind_mean[env_ids] = wm
        if wind_theta is not None:
            wt = torch.clamp(self._format_scale(wind_theta), min=0.0)
            if env_ids is None:
                self._wind_theta.copy_(wt.expand(self.num_envs, 1))
            else:
                self._wind_theta[env_ids] = wt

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
        theta = self._sync_wind_theta()
        axis_scale = self._sync_wind_axis_scale()
        phi = torch.exp(-theta * dt)
        noise_std = torch.sqrt(torch.clamp(1.0 - phi * phi, min=0.0))
        eps = torch.randn_like(self._wind_force_w)
        self._wind_force_w = (
            self._wind_mean + phi * (self._wind_force_w - self._wind_mean) + sigma * noise_std * axis_scale * eps
        )
        return self._wind_force_w

    @property
    def wind_force_w(self) -> torch.Tensor:
        """Current world ENU wind disturbance force of shape ``(num_envs, 3)`` in Newtons."""
        return self._wind_force_w
