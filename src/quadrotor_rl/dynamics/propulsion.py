"""Propulsion model, T-Motor F90 KV1300 + HQProp 70403 calibration, and CTBR scaling.

This module uses only pure PyTorch and Python stdlib so all dynamics functions
execute cleanly in kitless CPU/GPU unit tests without Isaac Sim.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

# Authoritative T-Motor F90 KV1300 + HQProp 70403 @ 6S (24 V) datasheet constants
F_MOTOR_MAX_NOMINAL: float = 23.16  # N per motor (2360.61 g @ 100%, 19617 RPM)
F_QUAD_MAX_NOMINAL: float = 92.63  # N quad total (4 * 23.1576 N)
MASS_NOMINAL_KG: float = 1.20  # kg nominal AUW
GRAVITY_STD: float = 9.80665  # m/s^2
F_MOTOR_HOVER_NOMINAL: float = MASS_NOMINAL_KG * GRAVITY_STD / 4.0  # ~2.9420 N per motor
TAU_HOVER_NOMINAL: float = (MASS_NOMINAL_KG * GRAVITY_STD) / F_QUAD_MAX_NOMINAL  # ~0.1270
TWR_NOMINAL: float = F_QUAD_MAX_NOMINAL / (MASS_NOMINAL_KG * GRAVITY_STD)  # ~7.871
K_F_NOMINAL: float = 5.3e-6  # N / (rad/s)^2
C_TAU_NOMINAL: float = 0.018  # m (k_tau / k_f)
K_TAU_NOMINAL: float = K_F_NOMINAL * C_TAU_NOMINAL  # 9.54e-8 N*m / (rad/s)^2

ThrustMappingMode = Literal["cubic", "quadratic", "linear"]

# Reconciled 15-point ESC throttle -> single-motor thrust (N) lookup table
# (Low-throttle 0.10-0.28 from MT10PRO bench JSON; 0.30-1.00 from F90 KV1300 datasheet)
RECONCILED_ESC_THRUST_TABLE: tuple[tuple[float, float], ...] = (
    (0.00, 0.00),
    (0.10, 1.18),
    (0.20, 2.45),
    (0.28, 2.94),
    (0.30, 3.47),
    (0.35, 4.69),
    (0.40, 5.85),
    (0.45, 7.44),
    (0.50, 9.29),
    (0.55, 11.10),
    (0.60, 12.65),
    (0.70, 15.55),
    (0.80, 18.29),
    (0.90, 21.68),
    (1.00, 23.16),
)


def action_to_normalized_thrust(
    action_thrust: torch.Tensor,
    mapping: ThrustMappingMode = "cubic",
) -> torch.Tensor:
    """Map raw policy thrust action in ``[-1, 1]`` to normalized collective thrust ``[0, 1]``.

    Default ``"cubic"`` sets ``u = clamp((a + 1) / 2, 0, 1)``, ``tau = u^3``, which centers
    ``a = 0`` at ``tau = 0.125`` (nearly neutral hover for TWR = 7.87) with ``C^inf`` smoothness.
    """
    u = torch.clamp((action_thrust + 1.0) * 0.5, min=0.0, max=1.0)
    if mapping == "cubic":
        return u * u * u
    if mapping == "quadratic":
        return u * u
    if mapping == "linear":
        return u
    raise ValueError(f"Unsupported thrust mapping '{mapping}'. Expected 'cubic', 'quadratic', or 'linear'.")


def normalized_thrust_to_action(
    thrust_cmd: torch.Tensor,
    mapping: ThrustMappingMode = "cubic",
) -> torch.Tensor:
    """Inverse of :func:`action_to_normalized_thrust`: map ``tau in [0, 1]`` back to ``[-1, 1]``."""
    tau = torch.clamp(thrust_cmd, min=0.0, max=1.0)
    if mapping == "cubic":
        u = torch.pow(tau, 1.0 / 3.0)
    elif mapping == "quadratic":
        u = torch.sqrt(tau)
    elif mapping == "linear":
        u = tau
    else:
        raise ValueError(f"Unsupported thrust mapping '{mapping}'. Expected 'cubic', 'quadratic', or 'linear'.")
    return 2.0 * u - 1.0


def _resolve_max_rate(
    max_rate: float | Sequence[float] | torch.Tensor,
    ref: torch.Tensor,
) -> float | torch.Tensor:
    if isinstance(max_rate, torch.Tensor):
        if torch.any(max_rate <= 0):
            raise ValueError("max_rate entries must be strictly positive.")
        return max_rate.to(device=ref.device, dtype=ref.dtype)
    if isinstance(max_rate, (int, float)):
        if max_rate <= 0:
            raise ValueError(f"max_rate must be strictly positive, got {max_rate}.")
        return float(max_rate)
    rate_tensor = ref.new_tensor(list(max_rate))
    if rate_tensor.shape != (3,) or torch.any(rate_tensor <= 0):
        raise ValueError(f"max_rate sequence must have 3 positive entries, got {max_rate}.")
    return rate_tensor


def action_to_ctbr(
    raw_action: torch.Tensor,
    max_rate: float | Sequence[float] | torch.Tensor = 3.0,
    thrust_mapping: ThrustMappingMode = "cubic",
) -> torch.Tensor:
    """Convert raw policy action ``[..., 4]`` in ``[-1, 1]`` to physical FLU CTBR command.

    Output order is ``[wx_cmd (rad/s), wy_cmd (rad/s), wz_cmd (rad/s), thrust_cmd (0..1)]``.
    Strictly independent of randomized vehicle mass and free of hidden tilt compensation.
    """
    if raw_action.ndim == 0 or raw_action.shape[-1] != 4:
        raise ValueError(f"Expected raw_action shape (..., 4), got {tuple(raw_action.shape)}.")
    rate_scale = _resolve_max_rate(max_rate, raw_action)
    clipped = torch.clamp(raw_action, min=-1.0, max=1.0)
    omega_cmd = clipped[..., :3] * rate_scale
    thrust_cmd = action_to_normalized_thrust(clipped[..., 3], mapping=thrust_mapping)
    return torch.cat([omega_cmd, thrust_cmd.unsqueeze(-1)], dim=-1)


def ctbr_to_raw_action(
    ctbr: torch.Tensor,
    max_rate: float | Sequence[float] | torch.Tensor = 3.0,
    thrust_mapping: ThrustMappingMode = "cubic",
) -> torch.Tensor:
    """Inverse of :func:`action_to_ctbr`: convert physical FLU CTBR ``[..., 4]`` to ``[-1, 1]`` action."""
    if ctbr.ndim == 0 or ctbr.shape[-1] != 4:
        raise ValueError(f"Expected ctbr shape (..., 4), got {tuple(ctbr.shape)}.")
    rate_scale = _resolve_max_rate(max_rate, ctbr)
    a_rates = torch.clamp(ctbr[..., :3] / rate_scale, min=-1.0, max=1.0)
    a_thrust = normalized_thrust_to_action(ctbr[..., 3], mapping=thrust_mapping)
    return torch.cat([a_rates, a_thrust.unsqueeze(-1)], dim=-1)


def _piecewise_linear_1d(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    x_clamped = torch.clamp(x, min=xp[0], max=xp[-1])
    idx = torch.searchsorted(xp, x_clamped, right=True) - 1
    idx = torch.clamp(idx, min=0, max=xp.numel() - 2)
    x0 = xp[idx]
    x1 = xp[idx + 1]
    f0 = fp[idx]
    f1 = fp[idx + 1]
    t = (x_clamped - x0) / torch.clamp(x1 - x0, min=1e-12)
    return f0 + t * (f1 - f0)


def esc_throttle_to_thrust(throttle: torch.Tensor) -> torch.Tensor:
    """Diagnostic lookup: map ESC throttle in ``[0, 1]`` to single-motor thrust (N)."""
    xp = throttle.new_tensor([pt[0] for pt in RECONCILED_ESC_THRUST_TABLE])
    fp = throttle.new_tensor([pt[1] for pt in RECONCILED_ESC_THRUST_TABLE])
    return _piecewise_linear_1d(throttle, xp, fp)


def thrust_to_esc_throttle(thrust_n: torch.Tensor) -> torch.Tensor:
    """Diagnostic lookup: map single-motor thrust (N) in ``[0, 23.16]`` to ESC throttle in ``[0, 1]``."""
    xp = thrust_n.new_tensor([pt[1] for pt in RECONCILED_ESC_THRUST_TABLE])
    fp = thrust_n.new_tensor([pt[0] for pt in RECONCILED_ESC_THRUST_TABLE])
    return _piecewise_linear_1d(thrust_n, xp, fp)


@dataclass
class PropulsionCfg:
    """Configuration for Quadrotor 4-motor propulsion & first-order motor lag."""

    f_motor_max_nominal: float = F_MOTOR_MAX_NOMINAL
    f_quad_max_nominal: float = F_QUAD_MAX_NOMINAL
    f_motor_hover_nominal: float = F_MOTOR_HOVER_NOMINAL
    k_f: float = K_F_NOMINAL
    c_tau: float = C_TAU_NOMINAL
    motor_tau: float = 0.030
    thrust_mapping: ThrustMappingMode = "cubic"


class PropulsionModel:
    """Vectorized 4-motor propulsion with per-motor saturation and 200 Hz first-order lag."""

    def __init__(
        self,
        cfg: PropulsionCfg,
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

        self._motor_thrusts = torch.full(
            (num_envs, 4), cfg.f_motor_hover_nominal, device=self.device, dtype=self.dtype
        )
        self._thrust_gain = torch.ones((num_envs,), device=self.device, dtype=self.dtype)
        self._motor_tau = torch.full((num_envs,), cfg.motor_tau, device=self.device, dtype=self.dtype)

    def reset(self, env_ids: torch.Tensor | None = None, init_thrust: float | None = None) -> None:
        """Reset motor thrust states to fixed nominal hover thrust (never mass-scaled)."""
        value = self.cfg.f_motor_hover_nominal if init_thrust is None else float(init_thrust)
        if env_ids is None:
            self._motor_thrusts.fill_(value)
        else:
            self._motor_thrusts[env_ids] = value

    def set_domain_params(
        self,
        env_ids: torch.Tensor | None = None,
        thrust_gain: torch.Tensor | None = None,
        motor_tau: torch.Tensor | None = None,
    ) -> None:
        """Update per-environment thrust gain and/or motor lag time constant."""
        if thrust_gain is not None:
            tg = thrust_gain.to(device=self.device, dtype=self.dtype).reshape(-1)
            if env_ids is None:
                self._thrust_gain.copy_(tg)
            else:
                self._thrust_gain[env_ids] = tg
        if motor_tau is not None:
            mt = motor_tau.to(device=self.device, dtype=self.dtype).reshape(-1)
            if env_ids is None:
                self._motor_tau.copy_(mt)
            else:
                self._motor_tau[env_ids] = mt

    def _resolve_gain(self, thrust_gain: torch.Tensor | None) -> torch.Tensor:
        if thrust_gain is None:
            return self._thrust_gain
        return thrust_gain.to(device=self.device, dtype=self.dtype).reshape(-1)

    def _resolve_tau(self, motor_tau: torch.Tensor | None) -> torch.Tensor:
        if motor_tau is None:
            return self._motor_tau
        return motor_tau.to(device=self.device, dtype=self.dtype).reshape(-1)

    def action_to_normalized_thrust(self, action_thrust: torch.Tensor) -> torch.Tensor:
        """Convert raw policy thrust output in ``[-1, 1]`` to ``[0, 1]``."""
        return action_to_normalized_thrust(action_thrust, mapping=self.cfg.thrust_mapping)

    def collective_thrust_to_newtons(
        self,
        thrust_cmd: torch.Tensor,
        thrust_gain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map normalized collective thrust ``[0, 1]`` to Newtons (no mass leak, no tilt comp)."""
        gain = self._resolve_gain(thrust_gain)
        cmd = torch.clamp(thrust_cmd, min=0.0, max=1.0)
        return cmd * self.cfg.f_quad_max_nominal * gain

    def clamp_motor_thrusts(
        self,
        f_cmd: torch.Tensor,
        thrust_gain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Clamp individual motor thrusts to physical ``[0, f_motor_max_nominal * thrust_gain]`` (N)."""
        gain = self._resolve_gain(thrust_gain).unsqueeze(-1)
        max_thrust = self.cfg.f_motor_max_nominal * gain
        return torch.clamp(f_cmd, min=torch.zeros_like(f_cmd), max=max_thrust)

    def compute_motor_dynamics(
        self,
        f_cmd: torch.Tensor,
        dt: float,
        motor_tau: torch.Tensor | None = None,
        thrust_gain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply per-motor saturation followed by first-order motor lag over timestep ``dt``."""
        f_clamped = self.clamp_motor_thrusts(f_cmd, thrust_gain=thrust_gain)
        tau = self._resolve_tau(motor_tau).unsqueeze(-1)
        alpha = torch.clamp(dt / torch.clamp(tau, min=1e-4), max=1.0)
        self._motor_thrusts = self._motor_thrusts + alpha * (f_clamped - self._motor_thrusts)
        self._motor_thrusts = self.clamp_motor_thrusts(self._motor_thrusts, thrust_gain=thrust_gain)
        return self._motor_thrusts

    def thrust_to_omega(self, f_motors: torch.Tensor) -> torch.Tensor:
        """Convert motor thrusts (N) to rotor angular speeds (rad/s) via ``sqrt(f / k_f)``."""
        return torch.sqrt(torch.clamp(f_motors, min=0.0) / self.cfg.k_f)

    @property
    def motor_thrusts(self) -> torch.Tensor:
        """Current actual per-motor thrusts of shape ``(num_envs, 4)`` in Newtons."""
        return self._motor_thrusts
