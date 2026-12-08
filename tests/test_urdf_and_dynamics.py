"""Comprehensive M1 unit and Isaac Lab 3.0 simulation tests for math_utils, dynamics, and URDF.

Run kitless tests without Isaac Sim:
    pytest -m kitless tests/test_urdf_and_dynamics.py -v

Run full suite (kitless + Isaac Lab 3.0 PhysX Layer B integration):
    <ISAACLAB_DIR>/.venv/bin/python -m pytest tests/test_urdf_and_dynamics.py -v
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from haique27_rl.dynamics import (
    C_TAU_NOMINAL,
    F_MOTOR_HOVER_NOMINAL,
    F_MOTOR_MAX_NOMINAL,
    F_QUAD_MAX_NOMINAL,
    GRAVITY_STD,
    K_F_NOMINAL,
    MASS_NOMINAL_KG,
    TAU_HOVER_NOMINAL,
    TWR_NOMINAL,
    AerodynamicsCfg,
    AerodynamicsModel,
    PropulsionCfg,
    PropulsionModel,
    QuadrotorMixer,
    QuadrotorMixerCfg,
    RateController,
    RateControllerCfg,
    action_to_ctbr,
    action_to_normalized_thrust,
    ctbr_to_raw_action,
    esc_throttle_to_thrust,
    thrust_to_esc_throttle,
)
from haique27_rl.utils import (
    euler_xyz_from_quat_xyzw,
    flu_to_frd_rates,
    frd_to_flu_rates,
    matrix_from_quat_xyzw,
    normalize_quaternion,
    projected_gravity_from_quat_xyzw,
    quat_apply_inverse_xyzw,
    quat_apply_xyzw,
    quat_from_euler_xyz_xyzw,
    quat_mul_xyzw,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    wrap_angle_pi,
    yaw_error_cos_sin,
    yaw_from_quat_xyzw,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = REPO_ROOT / "assets" / "urdf" / "haique27.urdf"
URDF_INERTIA_DIAG = (0.004102, 0.005349, 0.007406)


# ==============================================================================
# Part 1: math_utils (Kitless + IsaacLab parity)
# ==============================================================================


@pytest.mark.unit
@pytest.mark.kitless
def test_flu_frd_rate_conversions() -> None:
    single = torch.tensor([1.2, -0.5, 0.8], dtype=torch.float32)
    frd = flu_to_frd_rates(single)
    torch.testing.assert_close(frd, torch.tensor([1.2, 0.5, -0.8], dtype=torch.float32), atol=1e-6, rtol=0.0)

    batch = torch.randn(16, 3, dtype=torch.float32)
    diag = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32))
    torch.testing.assert_close(flu_to_frd_rates(batch), batch @ diag, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(frd_to_flu_rates(flu_to_frd_rates(batch)), batch, atol=1e-6, rtol=0.0)

    with pytest.raises(ValueError):
        flu_to_frd_rates(torch.zeros(4, 2))


@pytest.mark.unit
@pytest.mark.kitless
def test_normalize_quaternion_xyzw() -> None:
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    torch.testing.assert_close(normalize_quaternion(identity), identity, atol=1e-6, rtol=0.0)

    rng = torch.Generator().manual_seed(42)
    raw = torch.randn(32, 4, generator=rng) * 3.5
    normed = normalize_quaternion(raw)
    norms = torch.linalg.norm(normed, dim=-1)
    torch.testing.assert_close(norms, torch.ones(32), atol=1e-6, rtol=0.0)

    zero_q = torch.zeros(4, dtype=torch.float32)
    out_zero = normalize_quaternion(zero_q)
    assert torch.all(torch.isfinite(out_zero))

    with pytest.raises(ValueError):
        normalize_quaternion(torch.zeros(4, 3))


@pytest.mark.unit
@pytest.mark.kitless
def test_quat_xyzw_wxyz_roundtrip() -> None:
    q_xyzw = torch.tensor([0.1, 0.2, 0.3, 0.9], dtype=torch.float32)
    q_wxyz = quat_xyzw_to_wxyz(q_xyzw)
    torch.testing.assert_close(q_wxyz, torch.tensor([0.9, 0.1, 0.2, 0.3], dtype=torch.float32), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(quat_wxyz_to_xyzw(q_wxyz), q_xyzw, atol=1e-6, rtol=0.0)

    batch = torch.randn(16, 4)
    torch.testing.assert_close(quat_wxyz_to_xyzw(quat_xyzw_to_wxyz(batch)), batch, atol=1e-6, rtol=0.0)

    with pytest.raises(ValueError):
        quat_xyzw_to_wxyz(torch.zeros(4, 5))
    with pytest.raises(ValueError):
        quat_wxyz_to_xyzw(torch.zeros(4, 5))


@pytest.mark.unit
@pytest.mark.kitless
def test_projected_gravity_from_quat_xyzw() -> None:
    s = math.sqrt(0.5)
    # Identity [0, 0, 0, 1] -> [0, 0, -1]
    torch.testing.assert_close(
        projected_gravity_from_quat_xyzw(torch.tensor([0.0, 0.0, 0.0, 1.0])),
        torch.tensor([0.0, 0.0, -1.0]),
        atol=1e-6,
        rtol=0.0,
    )
    # +90 deg roll -> [0, -1, 0]
    torch.testing.assert_close(
        projected_gravity_from_quat_xyzw(torch.tensor([s, 0.0, 0.0, s])),
        torch.tensor([0.0, -1.0, 0.0]),
        atol=1e-6,
        rtol=0.0,
    )
    # +90 deg pitch -> [+1, 0, 0]
    torch.testing.assert_close(
        projected_gravity_from_quat_xyzw(torch.tensor([0.0, s, 0.0, s])),
        torch.tensor([1.0, 0.0, 0.0]),
        atol=1e-6,
        rtol=0.0,
    )
    # Arbitrary yaw -> [0, 0, -1]
    yaw = torch.linspace(-math.pi, math.pi, 17)
    q_yaw = torch.stack(
        [torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)],
        dim=-1,
    )
    torch.testing.assert_close(
        projected_gravity_from_quat_xyzw(q_yaw),
        torch.tensor([0.0, 0.0, -1.0]).expand(17, 3),
        atol=1e-6,
        rtol=0.0,
    )

    rng = torch.Generator().manual_seed(7)
    q_rand = normalize_quaternion(torch.randn(64, 4, generator=rng))
    g_w = torch.tensor([0.0, 0.0, -1.0]).expand(64, 3)
    g_proj = projected_gravity_from_quat_xyzw(q_rand)
    g_inv = quat_apply_inverse_xyzw(q_rand, g_w)
    g_mat = torch.bmm(matrix_from_quat_xyzw(q_rand).transpose(-1, -2), g_w.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(g_proj, g_inv, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(g_proj, g_mat, atol=1e-6, rtol=0.0)


@pytest.mark.unit
@pytest.mark.kitless
def test_yaw_from_quat_xyzw_and_euler_roundtrip() -> None:
    rng = torch.Generator().manual_seed(11)
    roll = (torch.rand(64, generator=rng) * 2.0 - 1.0) * 0.4
    pitch = (torch.rand(64, generator=rng) * 2.0 - 1.0) * 0.4
    yaw = (torch.rand(64, generator=rng) * 2.0 - 1.0) * (math.pi - 1e-4)

    q = quat_from_euler_xyz_xyzw(roll, pitch, yaw)
    r_rec, p_rec, y_rec = euler_xyz_from_quat_xyzw(q)
    torch.testing.assert_close(r_rec, roll, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(p_rec, pitch, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(y_rec, yaw, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(yaw_from_quat_xyzw(q), wrap_angle_pi(yaw), atol=1e-5, rtol=0.0)


@pytest.mark.unit
@pytest.mark.kitless
def test_wrap_angle_pi_and_yaw_error_cos_sin_continuity() -> None:
    angles = torch.tensor(
        [0.0, math.pi, -math.pi, 3.0 * math.pi, -3.0 * math.pi, 2.0 * math.pi + 0.3, -2.0 * math.pi - 0.3],
        dtype=torch.float64,
    )
    expected = torch.tensor([0.0, math.pi, -math.pi, math.pi, -math.pi, 0.3, -0.3], dtype=torch.float64)
    torch.testing.assert_close(wrap_angle_pi(angles), expected, atol=1e-6, rtol=0.0)

    e1 = yaw_error_cos_sin(torch.tensor(math.pi - 1e-4), torch.tensor(0.0))
    e2 = yaw_error_cos_sin(torch.tensor(-math.pi + 1e-4), torch.tensor(0.0))
    assert float(torch.max(torch.abs(e1 - e2))) < 2.5e-4

    target = torch.tensor([-2.5, -0.2, 0.0, 1.3, 3.0])
    current = torch.tensor([0.8, 2.9, -3.0, -1.2, -2.9])
    base = yaw_error_cos_sin(target, current)
    for delta_psi in (0.7, math.pi, -2.1):
        shifted = yaw_error_cos_sin(target + delta_psi, current + delta_psi)
        torch.testing.assert_close(shifted, base, atol=1e-6, rtol=0.0)


@pytest.mark.unit
@pytest.mark.kitless
def test_se2_yaw_invariance_primitives() -> None:
    rng = torch.Generator().manual_seed(99)
    n = 32
    roll = (torch.rand(n, generator=rng) * 2.0 - 1.0) * 0.5
    pitch = (torch.rand(n, generator=rng) * 2.0 - 1.0) * 0.5
    yaw = (torch.rand(n, generator=rng) * 2.0 - 1.0) * math.pi
    q_xyzw = quat_from_euler_xyz_xyzw(roll, pitch, yaw)
    p_w = torch.randn(n, 3, generator=rng) * 4.0
    p_target_w = torch.randn(n, 3, generator=rng) * 6.0
    yaw_target = (torch.rand(n, generator=rng) * 2.0 - 1.0) * math.pi

    def compute_invariants(q: torch.Tensor, p: torch.Tensor, pt: torch.Tensor, yt: torch.Tensor) -> tuple[torch.Tensor, ...]:
        g_b = projected_gravity_from_quat_xyzw(q)
        rel_err_b = quat_apply_inverse_xyzw(q, pt - p)
        norms = torch.linalg.norm(rel_err_b, dim=-1, keepdim=True).clamp(min=1e-8)
        rel_err_b = rel_err_b * torch.clamp(5.0 / norms, max=1.0)
        y_cs = yaw_error_cos_sin(yt, yaw_from_quat_xyzw(q))
        return g_b, rel_err_b, y_cs

    g0, err0, y0 = compute_invariants(q_xyzw, p_w, p_target_w, yaw_target)
    zeros = torch.zeros(n)
    for dpsi in (0.7, math.pi, -2.1):
        q_rot = quat_from_euler_xyz_xyzw(zeros, zeros, torch.full((n,), dpsi))
        q_rot_d = quat_mul_xyzw(q_rot, q_xyzw)
        p_rot = quat_apply_xyzw(q_rot, p_w)
        pt_rot = quat_apply_xyzw(q_rot, p_target_w)
        yt_rot = wrap_angle_pi(yaw_target + dpsi)
        g1, err1, y1 = compute_invariants(q_rot_d, p_rot, pt_rot, yt_rot)
        torch.testing.assert_close(g1, g0, atol=1e-5, rtol=0.0)
        torch.testing.assert_close(err1, err0, atol=1e-5, rtol=0.0)
        torch.testing.assert_close(y1, y0, atol=1e-5, rtol=0.0)


@pytest.mark.unit
def test_isaaclab_math_parity() -> None:
    il_math = pytest.importorskip("isaaclab.utils.math")
    rng = torch.Generator().manual_seed(123)
    q = normalize_quaternion(torch.randn(32, 4, generator=rng))
    v = torch.randn(32, 3, generator=rng)

    torch.testing.assert_close(quat_apply_xyzw(q, v), il_math.quat_apply(q, v), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(quat_apply_inverse_xyzw(q, v), il_math.quat_apply_inverse(q, v), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(matrix_from_quat_xyzw(q), il_math.matrix_from_quat(q), atol=1e-6, rtol=0.0)

    r1, p1, y1 = euler_xyz_from_quat_xyzw(q)
    r2, p2, y2 = il_math.euler_xyz_from_quat(q)
    torch.testing.assert_close(r1, r2, atol=5e-6, rtol=0.0)
    torch.testing.assert_close(p1, p2, atol=5e-6, rtol=0.0)
    torch.testing.assert_close(y1, y2, atol=5e-6, rtol=0.0)

    roll = (torch.rand(32, generator=rng) * 2.0 - 1.0) * 0.8
    pitch = (torch.rand(32, generator=rng) * 2.0 - 1.0) * 0.8
    yaw = (torch.rand(32, generator=rng) * 2.0 - 1.0) * math.pi
    torch.testing.assert_close(
        quat_from_euler_xyz_xyzw(roll, pitch, yaw),
        il_math.quat_from_euler_xyz(roll, pitch, yaw),
        atol=1e-6,
        rtol=0.0,
    )

    angles = torch.linspace(-10.0, 10.0, 65)
    torch.testing.assert_close(wrap_angle_pi(angles), il_math.wrap_to_pi(angles), atol=1e-6, rtol=0.0)


# ==============================================================================
# Part 2: Dynamics (Kitless)
# ==============================================================================


@pytest.mark.unit
@pytest.mark.kitless
def test_propulsion_constants_and_thrust_mapping() -> None:
    assert F_MOTOR_MAX_NOMINAL == pytest.approx(23.16, abs=1e-6)
    assert F_QUAD_MAX_NOMINAL == pytest.approx(92.63, abs=1e-6)
    assert MASS_NOMINAL_KG == pytest.approx(1.20, abs=1e-6)
    assert 0.12 < TAU_HOVER_NOMINAL < 0.13
    assert TWR_NOMINAL == pytest.approx(7.87, abs=0.02)
    assert F_MOTOR_HOVER_NOMINAL == pytest.approx(1.20 * GRAVITY_STD / 4.0, abs=1e-5)

    pts = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
    mapped = action_to_normalized_thrust(pts, mapping="cubic")
    torch.testing.assert_close(mapped, torch.tensor([0.0, 0.125, 1.0]), atol=1e-6, rtol=0.0)

    sweep = torch.linspace(-1.0, 1.0, 101)
    tau_sweep = action_to_normalized_thrust(sweep, mapping="cubic")
    assert torch.all(tau_sweep[1:] > tau_sweep[:-1])

    prop = PropulsionModel(PropulsionCfg(), num_envs=2)
    f_hover = prop.collective_thrust_to_newtons(torch.tensor([0.12704, 0.12704]))
    torch.testing.assert_close(f_hover, torch.full((2,), MASS_NOMINAL_KG * GRAVITY_STD), atol=0.02, rtol=0.0)

    # action_to_ctbr & ctbr_to_raw_action round-trip
    raw = torch.tensor([[-1.0, 0.0, 1.0, -1.0], [0.5, -0.25, 0.75, 0.0054], [1.0, -1.0, 0.0, 1.0]])
    ctbr = action_to_ctbr(raw, max_rate=3.0, thrust_mapping="cubic")
    torch.testing.assert_close(ctbr[0], torch.tensor([-3.0, 0.0, 3.0, 0.0]), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(ctbr[2], torch.tensor([3.0, -3.0, 0.0, 1.0]), atol=1e-6, rtol=0.0)
    assert ctbr[1, 3].item() == pytest.approx(TAU_HOVER_NOMINAL, abs=5e-4)
    raw_rec = ctbr_to_raw_action(ctbr, max_rate=3.0, thrust_mapping="cubic")
    torch.testing.assert_close(raw_rec, raw, atol=1e-5, rtol=0.0)

    # Diagnostic ESC table checks
    assert esc_throttle_to_thrust(torch.tensor(1.0)).item() == pytest.approx(23.16, abs=1e-5)
    assert thrust_to_esc_throttle(torch.tensor(23.16)).item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.unit
@pytest.mark.kitless
def test_motor_lag_step_response() -> None:
    prop = PropulsionModel(PropulsionCfg(motor_tau=0.030), num_envs=1)
    prop.reset(init_thrust=0.0)
    f_cmd = torch.full((1, 4), 10.0)
    for _ in range(6):
        f_act = prop.compute_motor_dynamics(f_cmd, dt=0.005)
    expected_6 = 10.0 * (1.0 - (5.0 / 6.0) ** 6)
    torch.testing.assert_close(f_act, torch.full((1, 4), expected_6), atol=1e-5, rtol=0.0)

    for _ in range(24):
        f_act = prop.compute_motor_dynamics(f_cmd, dt=0.005)
    assert torch.all(f_act > 9.93)


@pytest.mark.unit
@pytest.mark.kitless
def test_mixer_flu_signs_and_invertibility() -> None:
    mixer = QuadrotorMixer(QuadrotorMixerCfg())
    ident = mixer.allocation_matrix @ mixer.mixing_matrix
    torch.testing.assert_close(ident, torch.eye(4), atol=1e-6, rtol=0.0)

    f_in = torch.tensor([20.0, 35.0])
    tau_in = torch.tensor([[0.4, -0.3, 0.1], [-0.2, 0.5, -0.15]])
    f_motors = mixer.allocate(f_in, tau_in)
    f_out, tau_out = mixer.forces_to_wrench(f_motors)
    torch.testing.assert_close(f_out, f_in, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(tau_out, tau_in, atol=1e-5, rtol=0.0)

    # Pure collective thrust -> equal 5 N per motor
    f_hover = mixer.allocate(torch.tensor([20.0]), torch.zeros(1, 3))[0]
    torch.testing.assert_close(f_hover, torch.full((4,), 5.0), atol=1e-6, rtol=0.0)

    # +X roll torque: M1, M2 (+Y left) > 5, M0, M3 (-Y right) < 5
    f_roll = mixer.allocate(torch.tensor([20.0]), torch.tensor([[1.0, 0.0, 0.0]]))[0]
    assert f_roll[1] > 5.0 and f_roll[2] > 5.0 and f_roll[0] < 5.0 and f_roll[3] < 5.0

    # +Y pitch nose-down: M1, M3 (-X rear) > 5, M0, M2 (+X front) < 5
    f_pitch = mixer.allocate(torch.tensor([20.0]), torch.tensor([[0.0, 1.0, 0.0]]))[0]
    assert f_pitch[1] > 5.0 and f_pitch[3] > 5.0 and f_pitch[0] < 5.0 and f_pitch[2] < 5.0

    # +Z CCW yaw: M2, M3 (CW spin -> +Z body reaction) > 5, M0, M1 (CCW spin) < 5
    f_yaw = mixer.allocate(torch.tensor([20.0]), torch.tensor([[0.0, 0.0, 1.0]]))[0]
    assert f_yaw[2] > 5.0 and f_yaw[3] > 5.0 and f_yaw[0] < 5.0 and f_yaw[1] < 5.0


@pytest.mark.unit
@pytest.mark.kitless
def test_four_motor_saturation_and_wrench_coupling() -> None:
    mixer = QuadrotorMixer(QuadrotorMixerCfg())
    prop = PropulsionModel(PropulsionCfg(motor_tau=0.005), num_envs=2)  # instantaneous lag at dt=0.005

    for gain in (0.82, 1.0, 1.15):
        prop.reset(init_thrust=0.0)
        prop.set_domain_params(thrust_gain=torch.full((2,), gain))
        thrust_cmd = torch.tensor([0.95, 0.05])
        f_total_cmd = prop.collective_thrust_to_newtons(thrust_cmd)
        tau_extreme = torch.tensor([[10.0, -10.0, 2.0], [10.0, -10.0, 2.0]])

        f_cmd = mixer.allocate(f_total_cmd, tau_extreme)
        f_actual = prop.compute_motor_dynamics(f_cmd, dt=0.005)
        assert torch.all(f_actual >= -1e-6)
        assert torch.all(f_actual <= F_MOTOR_MAX_NOMINAL * gain + 1e-6)

        f_actual_total, _ = mixer.forces_to_wrench(f_actual)
        assert f_actual_total[0].item() < f_total_cmd[0].item()
        assert f_actual_total[1].item() > f_total_cmd[1].item()


def _simulate_closed_loop_rate_step(
    inertia_diag: tuple[float, float, float],
    omega_cmd: tuple[float, float, float],
    rate_gain_scale: float = 1.0,
    motor_tau: float = 0.030,
    steps: int = 100,
    dt: float = 0.005,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prop = PropulsionModel(PropulsionCfg(motor_tau=motor_tau), num_envs=1)
    prop.reset()
    mixer = QuadrotorMixer(QuadrotorMixerCfg())
    ctrl = RateController(RateControllerCfg(), num_envs=1)
    ctrl.reset()
    ctrl.set_domain_params(rate_gain_scale=torch.tensor([rate_gain_scale]))

    inertia = torch.tensor(inertia_diag, dtype=torch.float32)
    omega = torch.zeros((1, 3), dtype=torch.float32)
    cmd = torch.tensor([omega_cmd], dtype=torch.float32)
    f_hover = torch.tensor([MASS_NOMINAL_KG * GRAVITY_STD], dtype=torch.float32)

    history = []
    tau_0 = None
    for step_idx in range(steps):
        tau_req = ctrl.step(cmd, omega, dt=dt)
        if step_idx == 0:
            tau_0 = tau_req.clone()
        f_cmd = mixer.allocate(f_hover, tau_req)
        f_clamped = prop.clamp_motor_thrusts(f_cmd)
        _, tau_clamped = mixer.forces_to_wrench(f_clamped)
        ctrl.apply_anti_windup(tau_clamped)

        f_actual = prop.compute_motor_dynamics(f_cmd, dt=dt)
        _, tau_actual = mixer.forces_to_wrench(f_actual)

        # Euler rigid-body rotational dynamics: I * dw/dt = tau - w x (I * w)
        gyro_term = torch.cross(omega, omega * inertia, dim=-1)
        omega_dot = (tau_actual - gyro_term) / inertia
        omega = omega + omega_dot * dt
        history.append(omega.squeeze(0).clone())

    assert tau_0 is not None
    return torch.stack(history, dim=0), tau_0.squeeze(0), ctrl._integral.clone()


@pytest.mark.unit
@pytest.mark.kitless
def test_rate_controller_step_and_anti_windup() -> None:
    # 1. Verify step-0 zero D-kick
    cfg = RateControllerCfg()
    hist, tau_0, _ = _simulate_closed_loop_rate_step(URDF_INERTIA_DIAG, (3.0, 0.0, 0.0))
    a = 0.005 / cfg.cmd_tau
    expected_tau0_x = (cfg.kp[0] + cfg.ki[0] * 0.005) * (a * 3.0)
    assert tau_0[0].item() == pytest.approx(expected_tau0_x, abs=1e-5)

    # 2. Verify 200 Hz PID closed-loop step response against EXACT URDF inertia diag(0.004102, 0.005349, 0.007406)
    #    plus DR extremes and design-doc reference inertia
    scenarios = [
        ("urdf_roll_nom", URDF_INERTIA_DIAG, (3.0, 0.0, 0.0), 0, 1.0, 0.030),
        ("urdf_pitch_nom", URDF_INERTIA_DIAG, (0.0, 3.0, 0.0), 1, 1.0, 0.030),
        ("urdf_yaw_nom", URDF_INERTIA_DIAG, (0.0, 0.0, 3.0), 2, 1.0, 0.030),
        ("urdf_roll_high_gain_slow_motor", tuple(0.80 * x for x in URDF_INERTIA_DIAG), (3.0, 0.0, 0.0), 0, 1.30, 0.045),
        ("urdf_roll_low_gain_heavy_inertia", tuple(1.25 * x for x in URDF_INERTIA_DIAG), (3.0, 0.0, 0.0), 0, 0.70, 0.020),
        ("ref_roll", (0.0045, 0.0055, 0.0090), (3.0, 0.0, 0.0), 0, 1.0, 0.030),
        ("ref_yaw", (0.0045, 0.0055, 0.0090), (0.0, 0.0, 3.0), 2, 1.0, 0.030),
    ]
    for name, inertia, cmd, axis, gain, tau_m in scenarios:
        traj, _, _ = _simulate_closed_loop_rate_step(
            inertia, cmd, rate_gain_scale=gain, motor_tau=tau_m, steps=100, dt=0.005
        )
        peak = float(torch.max(traj[:, axis]))
        overshoot = (peak - 3.0) / 3.0
        ss_err = abs(float(traj[-1, axis]) - 3.0)
        assert overshoot < 0.10, f"{name} overshoot={overshoot:.3f} >= 0.10"
        assert ss_err < 0.15, f"{name} steady-state error={ss_err:.3f} >= 0.15 rad/s at 0.5 s"

    # 3. Verify anti-windup freezes integrator during same-sign saturation and unwinds when error flips
    ctrl = RateController(RateControllerCfg(), num_envs=1)
    ctrl.reset()
    # Positive error -> integrator grows when unsaturated
    ctrl.step(torch.tensor([[3.0, 0.0, 0.0]]), torch.zeros(1, 3), dt=0.005)
    ctrl.apply_anti_windup(ctrl._last_tau_req)  # no saturation
    i_after_step1 = ctrl._integral.clone()
    assert i_after_step1[0, 0] > 0.0

    # Saturate positive torque (tau_achieved < tau_req) -> integrator must freeze at i_after_step1
    ctrl.step(torch.tensor([[3.0, 0.0, 0.0]]), torch.zeros(1, 3), dt=0.005)
    ctrl.apply_anti_windup(torch.zeros(1, 3))
    torch.testing.assert_close(ctrl._integral, i_after_step1, atol=1e-7, rtol=0.0)

    # Flip error sign (omega_b > cmd_filtered) while tau_achieved is still smaller in magnitude/opposite
    # When error < 0 and tau_req < 0, clamping at 0 gives delta_tau = tau_req - 0 < 0, error * delta_tau > 0;
    # when motor can deliver torque toward unwinding (no saturation in error dir), integrator unwinds.
    ctrl.step(torch.tensor([[-5.0, 0.0, 0.0]]), torch.tensor([[2.0, 0.0, 0.0]]), dt=0.005)
    ctrl.apply_anti_windup(ctrl._last_tau_req)
    assert ctrl._integral[0, 0] < i_after_step1[0, 0]


@pytest.mark.unit
@pytest.mark.kitless
def test_no_mass_leak_invariance() -> None:
    # Inspect signatures of propulsion, mixer, and rate controller for absence of mass / mass_scale
    for cls in (PropulsionModel, RateController, QuadrotorMixer):
        for name, member in inspect.getmembers(cls, predicate=inspect.isfunction):
            sig = inspect.signature(member)
            for param_name in sig.parameters:
                assert "mass" not in param_name.lower(), f"Privileged mass leak parameter '{param_name}' in {cls.__name__}.{name}"
    for fn in (action_to_ctbr, ctbr_to_raw_action, action_to_normalized_thrust):
        for param_name in inspect.signature(fn).parameters:
            assert "mass" not in param_name.lower(), f"Privileged mass leak parameter '{param_name}' in {fn.__name__}"

    # Identical policy action & body state under two distinct body masses produce identical rotor thrusts (N)
    raw_action = torch.tensor([[0.2, -0.1, 0.05, 0.10]], dtype=torch.float32)
    omega_b = torch.tensor([[0.1, -0.05, 0.02]], dtype=torch.float32)
    masses = (0.8 * MASS_NOMINAL_KG, 1.3 * MASS_NOMINAL_KG)
    motor_forces_out = []
    z_accels = []
    for mass in masses:
        prop = PropulsionModel(PropulsionCfg(), num_envs=1)
        prop.reset()
        mixer = QuadrotorMixer(QuadrotorMixerCfg())
        ctrl = RateController(RateControllerCfg(), num_envs=1)
        ctrl.reset()

        ctbr = action_to_ctbr(raw_action)
        f_total_cmd = prop.collective_thrust_to_newtons(ctbr[:, 3])
        tau_req = ctrl.step(ctbr[:, :3], omega_b, dt=0.005)
        f_cmd = mixer.allocate(f_total_cmd, tau_req)
        f_actual = prop.compute_motor_dynamics(f_cmd, dt=0.005)
        f_z, _ = mixer.forces_to_wrench(f_actual)
        motor_forces_out.append(f_actual)
        z_accels.append((f_z / mass - GRAVITY_STD).item())

    assert float(torch.max(torch.abs(motor_forces_out[0] - motor_forces_out[1]))) == 0.0
    assert z_accels[0] > z_accels[1]


@pytest.mark.unit
@pytest.mark.kitless
def test_no_hidden_tilt_compensation() -> None:
    prop = PropulsionModel(PropulsionCfg(), num_envs=2)
    prop.reset()
    ctbr = action_to_ctbr(torch.tensor([[0.0, 0.0, 0.0, 0.2], [0.0, 0.0, 0.0, 0.2]]))
    f_body_z = prop.collective_thrust_to_newtons(ctbr[:, 3])
    assert float(torch.abs(f_body_z[0] - f_body_z[1])) == 0.0

    # Level [0, 0, 0, 1] vs 30 deg roll [sin(15 deg), 0, 0, cos(15 deg)]
    half_angle = math.radians(15.0)
    q_xyzw = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [math.sin(half_angle), 0.0, 0.0, math.cos(half_angle)],
        ],
        dtype=torch.float32,
    )
    f_body = torch.stack([torch.zeros(2), torch.zeros(2), f_body_z], dim=-1)
    f_world = quat_apply_xyzw(q_xyzw, f_body)
    ratio = (f_world[1, 2] / f_world[0, 2]).item()
    assert ratio == pytest.approx(math.cos(math.radians(30.0)), abs=1e-5)


@pytest.mark.unit
@pytest.mark.kitless
def test_aerodynamics_ground_effect_drag_ou_wind() -> None:
    aero = AerodynamicsModel(AerodynamicsCfg(enable_wind=False), num_envs=4)
    z = torch.tensor([0.005, 0.01, 0.02, 0.05, 0.15, 0.50, 2.00])
    ge = aero.compute_ground_effect_factor(z)
    assert torch.all(ge >= 1.0) and torch.all(ge <= 1.5)
    assert torch.all(ge[:-1] >= ge[1:])  # monotonically non-increasing with z
    assert ge[1].item() == pytest.approx(1.5, abs=1e-5)  # clamped smoothly at z=0.01 < R_prop/4

    vel = torch.tensor(
        [[2.0, -1.0, 0.5], [0.0, 0.0, 0.0], [-1.5, 0.8, -0.3], [0.5, 1.2, 0.0]],
        dtype=torch.float32,
    )
    drag = aero.compute_body_drag(vel)
    torch.testing.assert_close(drag[1], torch.zeros(3), atol=1e-7, rtol=0.0)
    assert float(torch.dot(drag[0], vel[0])) < 0.0
    assert float(torch.dot(drag[2], vel[2])) < 0.0

    # Wind disabled stays exactly zero
    aero.reset()
    w_off = aero.step_wind(dt=0.005)
    torch.testing.assert_close(w_off, torch.zeros(4, 3), atol=1e-7, rtol=0.0)

    # OU wind stationary std check across 4096 envs over 10 s
    torch.manual_seed(0)
    wind_cfg = AerodynamicsCfg(enable_wind=True, wind_theta=0.5, wind_sigma=1.5)
    aero_wind = AerodynamicsModel(wind_cfg, num_envs=4096)
    aero_wind.reset(sample_stationary=True)
    for _ in range(200):  # 10 s @ dt=0.05
        w = aero_wind.step_wind(dt=0.05)
    assert torch.all(torch.isfinite(w))
    emp_std = w.std(dim=0)
    for axis in range(3):
        assert abs(emp_std[axis].item() - 1.5) / 1.5 < 0.10

    # Anisotropic wind_z_scale=0.35 leaves XY unchanged (~1.5 N) and scales Z std to ~0.525 N
    aero_aniso = AerodynamicsModel(
        AerodynamicsCfg(enable_wind=True, wind_theta=0.5, wind_sigma=1.5, wind_z_scale=0.35),
        num_envs=4096,
    )
    aero_aniso.reset(sample_stationary=True)
    for _ in range(120):
        w_aniso = aero_aniso.step_wind(dt=0.05)
    emp_aniso = w_aniso.std(dim=0)
    assert abs(emp_aniso[0].item() - 1.5) / 1.5 < 0.10
    assert abs(emp_aniso[1].item() - 1.5) / 1.5 < 0.10
    assert abs(emp_aniso[2].item() - 0.525) / 0.525 < 0.12

    # Per-env prevailing horizontal wind_mean + slower OU gust (tau=3.0..4.0 s -> theta=0.25..0.333 s^-1)
    aero_abl = AerodynamicsModel(
        AerodynamicsCfg(enable_wind=True, wind_theta=0.285714, wind_sigma=0.35, wind_z_scale=0.35),
        num_envs=4096,
    )
    wm = torch.zeros((4096, 3))
    wm[:2048, 0] = 1.2
    wm[2048:, 1] = -0.8
    wt = torch.cat([torch.full((2048,), 1.0 / 3.0), torch.full((2048,), 1.0 / 4.0)])
    aero_abl.set_domain_params(
        wind_mean=wm,
        wind_sigma=torch.full((4096,), 0.35),
        wind_theta=wt,
    )
    aero_abl.reset(sample_stationary=True)
    for _ in range(100):
        w_abl = aero_abl.step_wind(dt=0.05)
    m_first = w_abl[:2048].mean(dim=0)
    m_second = w_abl[2048:].mean(dim=0)
    assert abs(m_first[0].item() - 1.2) < 0.06 and abs(m_first[1].item()) < 0.06 and abs(m_first[2].item()) < 0.03
    assert abs(m_second[0].item()) < 0.06 and abs(m_second[1].item() + 0.8) < 0.06 and abs(m_second[2].item()) < 0.03
    g_std = (w_abl - wm).std(dim=0)
    assert abs(g_std[0].item() - 0.35) / 0.35 < 0.10
    assert abs(g_std[2].item() - 0.1225) / 0.1225 < 0.12


# ==============================================================================
# Part 3: URDF Layer A (Kitless XML, Topology, Mass, CoM, PD Inertia, Geometry)
# ==============================================================================


@pytest.mark.unit
@pytest.mark.kitless
def test_urdf_xml_topology_mass_com_inertia_and_geometry() -> None:
    assert URDF_PATH.is_file(), f"Missing URDF at {URDF_PATH}"
    urdf_text = URDF_PATH.read_text(encoding="utf-8")
    for forbidden in ("package://", "http://", "https://", "omniverse://", "s3://"):
        assert forbidden not in urdf_text

    root = ET.fromstring(urdf_text)
    assert root.tag == "robot"
    assert root.attrib["name"] == "haique27"

    links = {elem.attrib["name"]: elem for elem in root.findall("link")}
    assert "base" in links and "base_link" in links

    joints = {elem.attrib["name"]: elem for elem in root.findall("joint")}
    assert "base_joint" in joints
    bj = joints["base_joint"]
    assert bj.attrib["type"] == "fixed"
    assert bj.find("parent").attrib["link"] == "base"
    assert bj.find("child").attrib["link"] == "base_link"
    bj_xyz = [float(x) for x in bj.find("origin").attrib["xyz"].split()]
    assert np.allclose(bj_xyz, [0.0, 0.0, 0.0], atol=1e-6)

    m_base = float(links["base"].find("inertial/mass").attrib["value"])
    m_base_link = float(links["base_link"].find("inertial/mass").attrib["value"])
    assert m_base < 0.01
    assert m_base_link == pytest.approx(1.199, abs=1e-4)
    assert 1.18 <= m_base + m_base_link <= 1.22

    com_xyz = [float(x) for x in links["base_link"].find("inertial/origin").attrib["xyz"].split()]
    assert np.allclose(com_xyz, [0.0, 0.0, 0.0], atol=1e-6)

    ine = links["base_link"].find("inertial/inertia").attrib
    ixx, ixy, ixz = float(ine["ixx"]), float(ine["ixy"]), float(ine["ixz"])
    iyy, iyz, izz = float(ine["iyy"]), float(ine["iyz"]), float(ine["izz"])
    inertia_mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
    assert np.allclose(inertia_mat, inertia_mat.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(inertia_mat)
    assert np.all(eigs > 1e-3) and np.all(eigs < 5e-2)
    assert inertia_mat[0, 0] + inertia_mat[1, 1] > inertia_mat[2, 2]
    assert inertia_mat[0, 0] + inertia_mat[2, 2] > inertia_mat[1, 1]
    assert inertia_mat[1, 1] + inertia_mat[2, 2] > inertia_mat[0, 0]
    assert np.allclose(np.diag(inertia_mat), URDF_INERTIA_DIAG, atol=1e-6)

    prop_xys = []
    for vis in links["base_link"].findall("visual"):
        cyl = vis.find("geometry/cylinder")
        if cyl is not None and math.isclose(float(cyl.attrib["radius"]), 0.0889, abs_tol=1e-5):
            xyz = [float(x) for x in vis.find("origin").attrib["xyz"].split()]
            prop_xys.append((xyz[0], xyz[1]))

    assert len(prop_xys) == 4
    d_expected = 0.1475 / math.sqrt(2.0)
    expected_corners = [(d_expected, d_expected), (d_expected, -d_expected), (-d_expected, d_expected), (-d_expected, -d_expected)]
    for cx, cy in expected_corners:
        assert any(abs(px - cx) < 1e-4 and abs(py - cy) < 1e-4 for px, py in prop_xys)
    for px, py in prop_xys:
        wheelbase = 2.0 * math.hypot(px, py)
        assert wheelbase == pytest.approx(0.295, abs=5e-4)


# ==============================================================================
# Part 4: URDF Layer B (Isaac Lab 3.0 Simulation & PhysX DR Integration)
# ==============================================================================


@pytest.fixture(scope="module")
def _isaac_sim_runtime():
    """Lazily launch headless Isaac Sim / Kit only when integration tests run."""
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab.test.utils.simulation import _RUNTIME
    from isaaclab.utils.version import has_kit

    if not has_kit():
        _RUNTIME.enter_context(launch_simulation(SimulationCfg(dt=0.005), {"headless": True}))
    return True


def _build_haique27_test_scene_cfg(num_envs: int = 2, drone_z: float = 1.2):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
    from isaaclab.utils import configclass
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    @configclass
    class Haique27TestSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            collision_group=-1,
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)),
            spawn=sim_utils.CuboidCfg(
                size=(1000.0, 1000.0, 0.2),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.14, 0.16, 0.18),
                    roughness=0.85,
                    metallic=0.0,
                ),
                physics_material=RigidBodyMaterialBaseCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    restitution=0.0,
                ),
            ),
        )
        drone = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Drone",
            spawn=sim_utils.UrdfFileCfg(
                asset_path=str(URDF_PATH),
                fix_base=False,
                merge_fixed_joints=False,
                self_collision=False,
                joint_drive=None,
                rigid_props=PhysxRigidBodyCfg(
                    disable_gravity=False,
                    retain_accelerations=False,
                    linear_damping=0.0,
                    angular_damping=0.0,
                    max_linear_velocity=1000.0,
                    max_angular_velocity=3600.0,
                    max_depenetration_velocity=1.0,
                ),
                articulation_props=[
                    PhysxArticulationCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=4,
                        solver_velocity_iteration_count=0,
                    )
                ],
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, drone_z),
                rot=(0.0, 0.0, 0.0, 1.0),
                lin_vel=(0.0, 0.0, 0.0),
                ang_vel=(0.0, 0.0, 0.0),
                joint_pos={},
                joint_vel={},
            ),
            actuators={},
        )

    return Haique27TestSceneCfg(num_envs=num_envs, env_spacing=3.0)


@pytest.mark.integration
def test_isaaclab_urdf_cloud_free_spawn_inertia_and_dr(_isaac_sim_runtime) -> None:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import build_simulation_context

    scene_cfg = _build_haique27_test_scene_cfg(num_envs=2, drone_z=1.2)
    serialized = repr(dataclasses.asdict(scene_cfg))
    for remote in ("omniverse://", "s3://", "http://", "https://"):
        assert remote not in serialized

    with build_simulation_context(create_new_stage=True, gravity_enabled=True, dt=0.005) as sim:
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        drone = scene["drone"]
        device = drone.device

        assert not drone.is_fixed_base
        assert drone.num_bodies == 2
        assert drone.num_joints == 0
        body_ids, body_names = drone.find_bodies("base_link")
        assert len(body_ids) == 1 and body_names == ["base_link"]
        body_id = body_ids[0]

        # Nominal mass, CoM, and symmetric PD inertia readback
        total_mass = drone.data.body_mass.torch.sum(dim=-1)
        torch.testing.assert_close(total_mass, torch.full((2,), 1.200, device=device), atol=1e-3, rtol=0.0)
        com = drone.data.body_com_pose_b.torch[:, body_id, :3]
        torch.testing.assert_close(com, torch.zeros_like(com), atol=1e-5, rtol=0.0)

        inertia_0 = drone.data.body_inertia.torch[0, body_id].reshape(3, 3)
        torch.testing.assert_close(inertia_0, inertia_0.T, atol=1e-6, rtol=0.0)
        eigs = torch.linalg.eigvalsh(inertia_0)
        assert torch.all(eigs > 0)
        assert inertia_0[0, 0] + inertia_0[1, 1] > inertia_0[2, 2]
        assert inertia_0[0, 0] + inertia_0[2, 2] > inertia_0[1, 1]
        assert inertia_0[1, 1] + inertia_0[2, 2] > inertia_0[0, 0]
        torch.testing.assert_close(
            torch.diag(inertia_0),
            torch.tensor(URDF_INERTIA_DIAG, device=device, dtype=inertia_0.dtype),
            atol=1e-5,
            rtol=0.0,
        )

        # PhysX set_{masses,inertias,coms}_index effectiveness
        env_ids = torch.tensor([0, 1], device=device, dtype=torch.long)
        # Env 0 total = 1.05 kg (base=0.001 -> base_link=1.049), Env 1 total = 1.40 kg (base_link=1.399)
        target_masses = torch.tensor([[1.049], [1.399]], device=device, dtype=torch.float32)
        drone.set_masses_index(masses=target_masses, body_ids=body_ids, env_ids=env_ids)

        inertia_scales = torch.tensor([0.80, 1.25], device=device, dtype=torch.float32)
        base_inertia = drone.data.body_inertia.torch[:, body_id].clone()
        scaled_inertias = (base_inertia * inertia_scales.unsqueeze(-1)).unsqueeze(1)
        drone.set_inertias_index(inertias=scaled_inertias, body_ids=body_ids, env_ids=env_ids)

        # Shift CoM forward (+x = +0.015 m) so central upward thrust creates pitch torque
        coms = torch.zeros((2, 1, 7), device=device, dtype=torch.float32)
        coms[:, 0, 0] = 0.015
        coms[:, 0, 6] = 1.0  # XYZW identity orientation
        drone.set_coms_index(coms=coms, body_ids=body_ids, env_ids=env_ids)

        # Let PhysX flush inertial writes before applying thrust
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=0.005)

        # Reset velocities cleanly after flush step, then apply identical F_z = 20.0 N
        zero_vel = torch.zeros((2, 6), device=device, dtype=torch.float32)
        drone.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=env_ids)
        scene.write_data_to_sim()

        forces_b = torch.zeros((2, 1, 3), device=device, dtype=torch.float32)
        forces_b[:, 0, 2] = 20.0
        # Thrust acts at the airframe geometric origin (0,0,0), which is -com_b relative to the shifted CoM
        positions_rel_com = -coms[:, :, :3].clone()
        torques_b = torch.zeros((2, 1, 3), device=device, dtype=torch.float32)
        torques_b[:, 0, 0] = 0.05  # Pure roll torque to test inertia scaling (0.80x vs 1.25x)
        drone.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces_b,
            torques=torques_b,
            positions=positions_rel_com,
            body_ids=body_ids,
            is_global=False,
        )
        n_steps = 10
        for _ in range(n_steps):
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt=0.005)

        vz = drone.data.root_com_lin_vel_w.torch[:, 2]
        dt_total = n_steps * 0.005
        expected_vz_0 = (20.0 / 1.050 - 9.81) * dt_total
        expected_vz_1 = (20.0 / 1.400 - 9.81) * dt_total
        assert vz[0].item() > vz[1].item()
        assert vz[0].item() == pytest.approx(expected_vz_0, abs=0.08)
        assert vz[1].item() == pytest.approx(expected_vz_1, abs=0.08)

        # Inertia DR effectiveness: env 0 (0.80*I_xx) spins faster in roll than env 1 (1.25*I_xx)
        wx = drone.data.root_link_ang_vel_b.torch[:, 0]
        assert wx[0].item() > wx[1].item() * 1.3

        # Forward +x CoM shift induces positive pitch angular velocity (+tau_y = +0.30 N*m) under central upward thrust
        wy = drone.data.root_link_ang_vel_b.torch[:, 1]
        assert torch.all(wy > 1.5)


@pytest.mark.integration
def test_isaaclab_local_ground_collider_contact(_isaac_sim_runtime) -> None:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import build_simulation_context

    scene_cfg = _build_haique27_test_scene_cfg(num_envs=2, drone_z=0.25)
    with build_simulation_context(create_new_stage=True, gravity_enabled=True, dt=0.005) as sim:
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        drone = scene["drone"]

        for _ in range(200):  # 1.0 s free-fall onto local CuboidCfg ground at z = 0.0
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt=0.005)

        z_pos = drone.data.root_link_pos_w.torch[:, 2]
        assert torch.all(z_pos > -0.05) and torch.all(z_pos < 0.20)
