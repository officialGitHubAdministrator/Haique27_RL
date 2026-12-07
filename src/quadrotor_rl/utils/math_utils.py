"""Coordinate frame and native XYZW quaternion math utilities for Quadrotor RL.

Conventions:
    - Body frame: FLU (+X Forward, +Y Left, +Z Up)
    - World frame: ENU (+X East, +Y North, +Z Up)
    - PX4 frame: FRD (+X Forward, +Y Right, +Z Down)
    - Simulator quaternions: native Isaac Lab 3.0 ``(x, y, z, w)`` (XYZW), Hamilton unit
      quaternion representing ``body -> world`` rotation, identity ``[0, 0, 0, 1]``.

This module uses only pure PyTorch and the Python standard library so all math
primitives run cleanly in kitless CPU/GPU unit tests without launching Isaac Sim.
"""

from __future__ import annotations

import math

import torch


def _validate_last_dim(tensor: torch.Tensor, expected: int, name: str) -> None:
    if tensor.ndim == 0 or tensor.shape[-1] != expected:
        raise ValueError(f"Expected '{name}' with shape (..., {expected}), got {tuple(tensor.shape)}.")


def flu_to_frd_rates(rates_flu: torch.Tensor) -> torch.Tensor:
    """Convert body angular rates from FLU (Forward-Left-Up) to FRD (Forward-Right-Down).

    Args:
        rates_flu: Tensor of shape ``(..., 3)`` containing ``[wx, wy, wz]`` in FLU.

    Returns:
        Tensor of shape ``(..., 3)`` containing ``[wx, -wy, -wz]`` in FRD.
    """
    _validate_last_dim(rates_flu, 3, "rates_flu")
    scale = rates_flu.new_tensor([1.0, -1.0, -1.0])
    return rates_flu * scale


def frd_to_flu_rates(rates_frd: torch.Tensor) -> torch.Tensor:
    """Convert body angular rates from FRD (Forward-Right-Down) to FLU (Forward-Left-Up).

    Args:
        rates_frd: Tensor of shape ``(..., 3)`` containing ``[wx, wy, wz]`` in FRD.

    Returns:
        Tensor of shape ``(..., 3)`` in FLU.
    """
    _validate_last_dim(rates_frd, 3, "rates_frd")
    return flu_to_frd_rates(rates_frd)


def normalize_quaternion(quat_xyzw: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize an ``(x, y, z, w)`` quaternion to unit length.

    Args:
        quat_xyzw: Tensor of shape ``(..., 4)`` where index ``3`` is scalar ``w``.
        eps: Minimum norm clamp to prevent division by zero on degenerate inputs.

    Returns:
        Normalized quaternion tensor of shape ``(..., 4)`` in ``(x, y, z, w)`` order.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    norm = torch.linalg.norm(quat_xyzw, dim=-1, keepdim=True)
    return quat_xyzw / torch.clamp(norm, min=eps)


def quat_xyzw_to_wxyz(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert quaternion from Isaac Lab ``(x, y, z, w)`` to ``(w, x, y, z)`` order.

    Args:
        quat_xyzw: Tensor of shape ``(..., 4)`` in ``(x, y, z, w)`` order.

    Returns:
        Tensor of shape ``(..., 4)`` in ``(w, x, y, z)`` order.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    return torch.roll(quat_xyzw, shifts=1, dims=-1)


def quat_wxyz_to_xyzw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert quaternion from ``(w, x, y, z)`` to Isaac Lab ``(x, y, z, w)`` order.

    Args:
        quat_wxyz: Tensor of shape ``(..., 4)`` in ``(w, x, y, z)`` order.

    Returns:
        Tensor of shape ``(..., 4)`` in ``(x, y, z, w)`` order.
    """
    _validate_last_dim(quat_wxyz, 4, "quat_wxyz")
    return torch.roll(quat_wxyz, shifts=-1, dims=-1)


def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternions ``q1 * q2`` in ``(x, y, z, w)`` order.

    Args:
        q1: First quaternion of shape ``(..., 4)``.
        q2: Second quaternion of shape ``(..., 4)``.

    Returns:
        Product quaternion ``q1 * q2`` of shape ``(..., 4)`` in ``(x, y, z, w)`` order.
    """
    _validate_last_dim(q1, 4, "q1")
    _validate_last_dim(q2, 4, "q2")
    q1_b, q2_b = torch.broadcast_tensors(q1, q2)
    x1, y1, z1, w1 = q1_b.unbind(-1)
    x2, y2, z2, w2 = q2_b.unbind(-1)

    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return torch.stack([x, y, z, w], dim=-1)


def quat_apply_xyzw(quat_xyzw: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``vec`` from body frame to world frame using ``(x, y, z, w)`` quaternion.

    Args:
        quat_xyzw: Quaternion in ``(x, y, z, w)`` order, shape ``(..., 4)``.
        vec: 3D vector(s) in shape ``(..., 3)``.

    Returns:
        Rotated vector(s) ``R_wb @ vec`` of broadcast shape ``(..., 3)``.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    _validate_last_dim(vec, 3, "vec")
    q = normalize_quaternion(quat_xyzw)
    xyz, v = torch.broadcast_tensors(q[..., :3], vec)
    t = torch.cross(xyz, v, dim=-1) * 2.0
    return v + q[..., 3:4] * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inverse_xyzw(quat_xyzw: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply inverse rotation ``R_wb^T @ vec`` (world -> body) using ``(x, y, z, w)`` quaternion.

    Args:
        quat_xyzw: Quaternion in ``(x, y, z, w)`` order, shape ``(..., 4)``.
        vec: 3D vector(s) in shape ``(..., 3)``.

    Returns:
        Inverse-rotated vector(s) ``R_wb^T @ vec`` of broadcast shape ``(..., 3)``.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    _validate_last_dim(vec, 3, "vec")
    q = normalize_quaternion(quat_xyzw)
    xyz, v = torch.broadcast_tensors(q[..., :3], vec)
    t = torch.cross(xyz, v, dim=-1) * 2.0
    return v - q[..., 3:4] * t + torch.cross(xyz, t, dim=-1)


def matrix_from_quat_xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert ``(x, y, z, w)`` quaternion(s) to rotation matrix ``R_wb`` (body -> world).

    Matches ``isaaclab.utils.math.matrix_from_quat``.

    Args:
        quat_xyzw: Quaternion in ``(x, y, z, w)`` order, shape ``(..., 4)``.

    Returns:
        Rotation matrices of shape ``(..., 3, 3)``.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    i, j, k, r = quat_xyzw.unbind(-1)
    two_s = 2.0 / torch.clamp((quat_xyzw * quat_xyzw).sum(-1), min=1e-12)

    o = torch.stack(
        (
            1.0 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1.0 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1.0 - two_s * (i * i + j * j),
        ),
        dim=-1,
    )
    return o.reshape(quat_xyzw.shape[:-1] + (3, 3))


def euler_xyz_from_quat_xyzw(
    quat_xyzw: torch.Tensor, wrap_to_2pi: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ``(x, y, z, w)`` quaternion(s) to extrinsic XYZ Euler angles ``(roll, pitch, yaw)``.

    Matches ``isaaclab.utils.math.euler_xyz_from_quat`` while supporting arbitrary batch dims.

    Args:
        quat_xyzw: Quaternion in ``(x, y, z, w)`` order, shape ``(..., 4)``.
        wrap_to_2pi: If True, wrap outputs into ``[0, 2*pi)`` instead of ``(-pi, pi]``.

    Returns:
        Tuple ``(roll, pitch, yaw)``, each of shape ``quat_xyzw.shape[:-1]``.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    q = normalize_quaternion(quat_xyzw)
    q_x, q_y, q_z, q_w = q.unbind(-1)

    sin_roll = 2.0 * (q_w * q_x + q_y * q_z)
    cos_roll = 1.0 - 2.0 * (q_x * q_x + q_y * q_y)
    roll = torch.atan2(sin_roll, cos_roll)

    sin_pitch = 2.0 * (q_w * q_y - q_z * q_x)
    half_pi = torch.full_like(sin_pitch, math.pi / 2.0)
    pitch = torch.where(
        torch.abs(sin_pitch) >= 1.0,
        torch.copysign(half_pi, sin_pitch),
        torch.asin(torch.clamp(sin_pitch, -1.0, 1.0)),
    )

    sin_yaw = 2.0 * (q_w * q_z + q_x * q_y)
    cos_yaw = 1.0 - 2.0 * (q_y * q_y + q_z * q_z)
    yaw = torch.atan2(sin_yaw, cos_yaw)

    if wrap_to_2pi:
        two_pi = 2.0 * torch.pi
        return roll % two_pi, pitch % two_pi, yaw % two_pi
    return roll, pitch, yaw


def quat_from_euler_xyz_xyzw(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Convert extrinsic XYZ Euler angles ``(roll, pitch, yaw)`` in radians to ``(x, y, z, w)`` quaternion.

    Matches ``isaaclab.utils.math.quat_from_euler_xyz``.

    Args:
        roll: Rotation around X-axis in radians.
        pitch: Rotation around Y-axis in radians.
        yaw: Rotation around Z-axis in radians.

    Returns:
        Quaternion tensor in ``(x, y, z, w)`` order of broadcast shape ``(..., 4)``.
    """
    roll, pitch, yaw = torch.broadcast_tensors(roll, pitch, yaw)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)

    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return torch.stack([qx, qy, qz, qw], dim=-1)


def projected_gravity_from_quat_xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Compute unit ENU gravity ``[0, 0, -1]`` rotated into body FLU frame: ``R_wb^T @ [0, 0, -1]``.

    Args:
        quat_xyzw: Body-to-world orientation in ``(x, y, z, w)`` order, shape ``(..., 4)``.

    Returns:
        Projected gravity vector in FLU body frame, shape ``(..., 3)`` (``[0, 0, -1]`` at level hover).
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    q = normalize_quaternion(quat_xyzw)
    x, y, z, w = q.unbind(-1)
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (w * x + y * z)
    gz = 2.0 * (x * x + y * y) - 1.0
    return torch.stack([gx, gy, gz], dim=-1)


def yaw_from_quat_xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Extract world ENU +Z yaw angle in ``(-pi, pi]`` from ``(x, y, z, w)`` quaternion.

    Args:
        quat_xyzw: Orientation in ``(x, y, z, w)`` order, shape ``(..., 4)``.

    Returns:
        Yaw angle in radians, shape ``quat_xyzw.shape[:-1]``.
    """
    _validate_last_dim(quat_xyzw, 4, "quat_xyzw")
    q = normalize_quaternion(quat_xyzw)
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians to ``[-pi, pi]``, matching ``isaaclab.utils.math.wrap_to_pi``.

    Odd positive multiples of ``pi`` map to ``+pi`` and odd negative multiples map to ``-pi``.

    Args:
        angle: Tensor of angles in radians of any shape.

    Returns:
        Wrapped angles in ``[-pi, pi]``.
    """
    wrapped = (angle + torch.pi) % (2.0 * torch.pi)
    return torch.where((wrapped == 0.0) & (angle > 0.0), torch.pi, wrapped - torch.pi)


def yaw_error_cos_sin(target_yaw: torch.Tensor, current_yaw: torch.Tensor) -> torch.Tensor:
    """Compute continuous ``[cos(delta_yaw), sin(delta_yaw)]`` where ``delta_yaw = wrap_pi(target - current)``.

    Args:
        target_yaw: Target yaw angle(s) in radians.
        current_yaw: Current yaw angle(s) in radians.

    Returns:
        Tensor of shape ``(..., 2)`` containing ``[cos(delta_yaw), sin(delta_yaw)]``.
    """
    delta = wrap_angle_pi(target_yaw - current_yaw)
    return torch.stack([torch.cos(delta), torch.sin(delta)], dim=-1)
