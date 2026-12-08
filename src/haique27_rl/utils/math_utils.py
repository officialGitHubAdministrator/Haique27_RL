"""Quaternion and SO(3) rotation utilities with explicit frame & element conventions.

Frame convention:
  - Body frame: FLU (+X Forward, +Y Left, +Z Up)
  - World frame: ENU / Z-Up (+Z Up, gravity unit vector [0, 0, -1])
  - Internal quaternion: q_wb = (w, x, y, z) mapping body-frame vectors to world frame
  - Isaac Lab 3.0 boundary quaternion: (x, y, z, w) -> explicitly converted via xyzw_to_wxyz
"""

from __future__ import annotations

import torch


def xyzw_to_wxyz(q_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert Isaac Lab 3.0 (x, y, z, w) quaternion to internal (w, x, y, z)."""
    return torch.stack(
        [q_xyzw[..., 3], q_xyzw[..., 0], q_xyzw[..., 1], q_xyzw[..., 2]], dim=-1
    )


def wxyz_to_xyzw(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert internal (w, x, y, z) quaternion to Isaac Lab 3.0 (x, y, z, w)."""
    return torch.stack(
        [q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3], q_wxyz[..., 0]], dim=-1
    )


def quat_normalize(q_wxyz: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Normalize quaternion to unit norm; fallback to identity (1, 0, 0, 0) if degenerate."""
    norm = torch.linalg.norm(q_wxyz, dim=-1, keepdim=True)
    safe = norm > eps
    identity = torch.zeros_like(q_wxyz)
    identity[..., 0] = 1.0
    return torch.where(safe, q_wxyz / norm.clamp(min=eps), identity)


def quat_canonical_sign(q_wxyz: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """Deterministic hemisphere canonicalization for episode initial frames.

    Selects the sign of the first component among (w, x, y, z) with |c| >= eps to be positive.
    """
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    neg = torch.where(
        w.abs() >= eps,
        w < 0.0,
        torch.where(
            x.abs() >= eps,
            x < 0.0,
            torch.where(y.abs() >= eps, y < 0.0, z < 0.0),
        ),
    )
    return torch.where(neg.unsqueeze(-1), -q, q)


def quat_align_continuity(q_wxyz: torch.Tensor, q_prev_wxyz: torch.Tensor) -> torch.Tensor:
    """Enforce temporal sign continuity: flip q if dot(q, q_prev) < 0."""
    q = quat_normalize(q_wxyz)
    dot = torch.sum(q * q_prev_wxyz, dim=-1, keepdim=True)
    return torch.where(dot < 0.0, -q, q)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 (x) q2 in (w, x, y, z) order."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_from_euler_xyz_wxyz(
    roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """Construct q_wb = q_z(yaw) (x) q_y(pitch) (x) q_x(roll) in (w, x, y, z) order."""
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return quat_normalize(torch.stack([w, x, y, z], dim=-1))


def quat_from_axis_angle_wxyz(axis_angle: torch.Tensor) -> torch.Tensor:
    """Exponential map from 3D rotation vector (rad) to unit quaternion (w, x, y, z)."""
    theta = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    half = 0.5 * theta
    # sinc(half) = sin(half)/theta = 0.5 * sin(half)/half, safe near 0
    small = theta < 1.0e-5
    scale = torch.where(small, 0.5 - (theta * theta) / 48.0, torch.sin(half) / theta.clamp(min=1.0e-8))
    w = torch.cos(half)
    xyz = axis_angle * scale
    return quat_normalize(torch.cat([w, xyz], dim=-1))


def rot_matrix_from_quat_wxyz(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Return R_wb of shape (..., 3, 3) mapping body-frame vectors to world frame."""
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotate_body_to_world(q_wxyz: torch.Tensor, v_body: torch.Tensor) -> torch.Tensor:
    """Compute v_world = R_wb @ v_body."""
    R_wb = rot_matrix_from_quat_wxyz(q_wxyz)
    return torch.einsum("...ij,...j->...i", R_wb, v_body)


def rotate_world_to_body(q_wxyz: torch.Tensor, v_world: torch.Tensor) -> torch.Tensor:
    """Compute v_body = R_wb^T @ v_world."""
    R_wb = rot_matrix_from_quat_wxyz(q_wxyz)
    return torch.einsum("...ji,...j->...i", R_wb, v_world)


def gravity_body_from_quat_wxyz(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Compute g_body = R_wb^T @ [0, 0, -1]^T (unit gravity vector in FLU body frame)."""
    R_wb = rot_matrix_from_quat_wxyz(q_wxyz)
    return -R_wb[..., 2, :]
