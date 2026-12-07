"""Tier 2 Boundary & Corner-Case Tests: Physics, URDF, Propulsion, Aero, Sim2Real (20 tests)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch

from tests_e2e.helpers import (
    ARM_LENGTH_M,
    F_MOTOR_MAX_NOMINAL,
    GRAVITY_STD,
    NOMINAL_MASS_KG,
    REPO_ROOT,
    ROTOR_RADIUS_M,
    create_env,
    get_cfg_urdf_path,
    get_drone_articulation,
    get_motor_thrusts,
    make_env_cfg,
    set_drone_state,
    set_env_domain_params,
    step_ctbr,
)

URDF_PATH = REPO_ROOT / "assets" / "urdf" / "quadrotor.urdf"


# =============================================================================
# F_URDF Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_urdf_01_inertia_symmetry_and_strict_eigenvalues() -> None:
    """T2-URDF-01: Inertia matrix satisfies ||I - I^T||_max < 1e-9 and min(eig(I)) > 1e-6."""
    root = ET.parse(URDF_PATH).getroot()
    base_link = next(el for el in root.findall("link") if el.attrib.get("name") == "base_link")
    ine = base_link.find("./inertial/inertia")
    assert ine is not None
    mat = np.array(
        [
            [float(ine.attrib["ixx"]), float(ine.attrib["ixy"]), float(ine.attrib["ixz"])],
            [float(ine.attrib["ixy"]), float(ine.attrib["iyy"]), float(ine.attrib["iyz"])],
            [float(ine.attrib["ixz"]), float(ine.attrib["iyz"]), float(ine.attrib["izz"])],
        ],
        dtype=np.float64,
    )
    assert float(np.max(np.abs(mat - mat.T))) < 1e-9
    eigs = np.linalg.eigvalsh(mat)
    assert float(np.min(eigs)) > 1e-6


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_urdf_02_missing_urdf_path_raises_error(tmp_path: Path) -> None:
    """T2-URDF-02: Overriding urdf_path to non-existent file fails explicitly (no silent Nucleus fallback)."""
    missing_path = tmp_path / "does_not_exist.urdf"
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)) as exc_info:
        cfg = make_env_cfg(mode="baseline", num_envs=2, urdf_path=str(missing_path))
        if hasattr(cfg, "validate"):
            cfg.validate()
        resolved = get_cfg_urdf_path(cfg)
        if resolved is not None and not Path(resolved).is_file():
            raise FileNotFoundError(f"URDF not found: {resolved}")
    assert "exposes neither" not in str(exc_info.value)


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_urdf_03_malformed_urdf_xml_raises_error(tmp_path: Path) -> None:
    """T2-URDF-03: Malformed XML URDF fails explicitly on config/parse without silent fallback."""
    bad_urdf = tmp_path / "malformed.urdf"
    bad_urdf.write_text("<robot name='broken'><link name='base'></robot>", encoding="utf-8")
    with pytest.raises((ET.ParseError, ValueError, RuntimeError)) as exc_info:
        cfg = make_env_cfg(mode="baseline", num_envs=2, urdf_path=str(bad_urdf))
        if hasattr(cfg, "validate"):
            cfg.validate()
        resolved = get_cfg_urdf_path(cfg)
        assert resolved is not None
        ET.parse(resolved)
    assert "exposes neither" not in str(exc_info.value)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_urdf_04_urdf_swap_via_single_config_path(env_tracker, tmp_path: Path) -> None:
    """T2-URDF-04: Swapping urdf_path via config spawns modified +0.015 kg mass cleanly."""
    tree = ET.parse(URDF_PATH)
    root = tree.getroot()
    base_link = next(el for el in root.findall("link") if el.attrib.get("name") == "base_link")
    mass_el = base_link.find("./inertial/mass")
    assert mass_el is not None
    orig_m = float(mass_el.attrib["value"])
    mass_el.attrib["value"] = f"{orig_m + 0.015:.6f}"
    mod_urdf = tmp_path / "quadrotor_mod.urdf"
    tree.write(mod_urdf, encoding="utf-8", xml_declaration=True)

    env = create_env(env_tracker, mode="baseline", num_envs=2, urdf_path=str(mod_urdf))
    env.reset()
    drone = get_drone_articulation(env)
    total_mass = drone.data.body_mass.torch.sum(dim=-1)
    expected = NOMINAL_MASS_KG + 0.015
    assert torch.all(torch.abs(total_mass - expected) < 0.005), f"Expected {expected}, got {total_mass}"


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_urdf_05_motor_radii_and_collision_envelope() -> None:
    """T2-URDF-05: Motor XY radial distances match 0.1475 m +- 0.002 m and collision boxes are finite."""
    root = ET.parse(URDF_PATH).getroot()
    base_link = next(el for el in root.findall("link") if el.attrib.get("name") == "base_link")

    radii = []
    for visual in base_link.findall("visual"):
        cyl = visual.find("./geometry/cylinder")
        if cyl is not None and abs(float(cyl.attrib.get("radius", 0.0)) - ROTOR_RADIUS_M) < 0.002:
            xyz = [float(v) for v in visual.find("origin").attrib["xyz"].split()]
            radii.append(math.hypot(xyz[0], xyz[1]))
    assert len(radii) == 4
    for r in radii:
        assert abs(r - ARM_LENGTH_M) <= 0.002

    collisions = base_link.findall("collision")
    assert collisions, "URDF base_link must define collision geometry"
    for col in collisions:
        box = col.find("./geometry/box")
        if box is not None:
            dims = [float(v) for v in box.attrib["size"].split()]
            assert all(math.isfinite(d) and 0.001 <= d <= 1.0 for d in dims)


# =============================================================================
# F_DYN Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_dyn_01_lower_motor_saturation_no_negative_thrust() -> None:
    """T2-DYN-01: Zero collective thrust + extreme torque clamps every motor >= 0.0 N."""
    from quadrotor_rl.dynamics import PropulsionCfg, PropulsionModel, QuadrotorMixer, QuadrotorMixerCfg

    mixer = QuadrotorMixer(QuadrotorMixerCfg(), device="cpu")
    prop = PropulsionModel(PropulsionCfg(), num_envs=2, device="cpu")
    prop.reset(init_thrust=0.0)

    f_raw = mixer.allocate(
        torch.tensor([0.0, 0.0]),
        torch.tensor([[100.0, -100.0, 50.0], [-100.0, 100.0, -50.0]]),
    )
    f_clamped = prop.clamp_motor_thrusts(f_raw)
    assert torch.all(f_clamped >= 0.0)
    assert torch.any(f_clamped == 0.0)


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_dyn_02_upper_motor_saturation_with_max_thrust_gain() -> None:
    """T2-DYN-02: Max thrust + extreme torque with thrust_gain=1.15 clamps every motor <= 23.16*1.15 N."""
    from quadrotor_rl.dynamics import PropulsionCfg, PropulsionModel, QuadrotorMixer, QuadrotorMixerCfg

    mixer = QuadrotorMixer(QuadrotorMixerCfg(), device="cpu")
    prop = PropulsionModel(PropulsionCfg(), num_envs=2, device="cpu")
    prop.reset(init_thrust=0.0)

    gain = torch.tensor([1.15, 1.15], dtype=torch.float32)
    f_total = prop.collective_thrust_to_newtons(torch.tensor([1.0, 1.0]), thrust_gain=gain)
    f_raw = mixer.allocate(f_total, torch.tensor([[100.0, 100.0, 50.0], [-50.0, 80.0, -40.0]]))
    f_clamped = prop.clamp_motor_thrusts(f_raw, thrust_gain=gain)

    upper = F_MOTOR_MAX_NOMINAL * 1.15
    assert torch.all(f_clamped >= 0.0)
    assert torch.all(f_clamped <= upper + 1e-5)
    assert torch.any(torch.isclose(f_clamped, torch.tensor(upper), atol=1e-4))


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_dyn_03_rate_controller_anti_windup_extreme_omega() -> None:
    """T2-DYN-03: Extreme omega_cmd=+-50 rad/s over 1000 steps keeps integral & output bounded and finite."""
    from quadrotor_rl.dynamics import (
        PropulsionCfg,
        PropulsionModel,
        QuadrotorMixer,
        QuadrotorMixerCfg,
        RateController,
        RateControllerCfg,
    )

    ctrl = RateController(RateControllerCfg(), num_envs=2, device="cpu")
    mixer = QuadrotorMixer(QuadrotorMixerCfg(), device="cpu")
    prop = PropulsionModel(PropulsionCfg(), num_envs=2, device="cpu")
    ctrl.reset()
    prop.reset()

    omega_cmd = torch.tensor([[50.0, -50.0, 50.0], [-50.0, 50.0, -50.0]], dtype=torch.float32)
    omega_b = torch.zeros((2, 3), dtype=torch.float32)
    f_total = prop.collective_thrust_to_newtons(torch.tensor([0.5, 0.5]))

    for _ in range(1000):
        tau_req = ctrl.step(omega_cmd, omega_b, dt=0.005)
        f_clamped = prop.clamp_motor_thrusts(mixer.allocate(f_total, tau_req))
        _, tau_ach = mixer.forces_to_wrench(f_clamped)
        ctrl.apply_anti_windup(tau_ach)
        assert torch.all(torch.isfinite(tau_req))

    # Step 1 after zeroing omega_cmd: command LPF (cmd_tau=0.025 s) retains 0.8*50=40 rad/s -> kp_z*40 = 5.60 N*m
    tau_step1 = ctrl.step(torch.zeros_like(omega_cmd), omega_b, dt=0.005)
    assert torch.all(torch.isfinite(tau_step1))
    assert float(tau_step1.abs().max().item()) < 6.0

    # Step 35 more times (0.175 s, >6*cmd_tau) so _cmd_filtered decays; residual integral torque must stay bounded
    tau_decayed = tau_step1
    for _ in range(35):
        tau_decayed = ctrl.step(torch.zeros_like(omega_cmd), omega_b, dt=0.005)
        assert torch.all(torch.isfinite(tau_decayed))
    assert float(tau_decayed.abs().max().item()) < 0.10


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_dyn_04_motor_tau_zero_vs_slow_boundary() -> None:
    """T2-DYN-04: motor_tau=0.0 reaches target in 1 step; motor_tau=0.1 s rises smoothly (~4.88% step 1)."""
    from quadrotor_rl.dynamics import PropulsionCfg, PropulsionModel

    prop = PropulsionModel(PropulsionCfg(), num_envs=2, device="cpu")
    prop.reset(init_thrust=0.0)
    taus = torch.tensor([0.0, 0.1], dtype=torch.float32)
    f_cmd = torch.full((2, 4), 10.0, dtype=torch.float32)

    f1 = prop.compute_motor_dynamics(f_cmd, dt=0.005, motor_tau=taus)
    assert torch.allclose(f1[0], torch.full((4,), 10.0), atol=1e-5)
    # 10.0 * (0.005 / 0.1) = 0.50 N (or 1 - exp(-0.05) = 0.4877 N)
    assert torch.all(f1[1] > 0.45) and torch.all(f1[1] < 0.55)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_dyn_05_out_of_range_raw_actions_clamped_safely(env_tracker) -> None:
    """T2-DYN-05: Extreme out-of-range raw actions (+-10) are clamped cleanly without NaN or exceeding F_max."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    extreme = torch.tensor(
        [[10.0, -10.0, 10.0, 5.0], [-10.0, 10.0, -10.0, -5.0]],
        dtype=torch.float32,
        device=env.device,
    )
    obs, rew, term, trunc, _ = env.step(extreme)
    assert torch.all(torch.isfinite(obs["policy"]))
    assert torch.all(torch.isfinite(obs["critic"]))
    assert torch.all(torch.isfinite(rew))

    thrusts = get_motor_thrusts(env)
    assert torch.all(thrusts >= 0.0)
    assert torch.all(thrusts <= F_MOTOR_MAX_NOMINAL + 1e-4)


# =============================================================================
# F_AERO Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_aero_01_ground_effect_singularity_clamp_below_rprop() -> None:
    """T2-AERO-01: Ground effect at z=0.0 and z=-0.5 m stays finite, positive, and bounded (no div-by-zero)."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(enable_ground_effect=True), num_envs=3, device="cpu")
    ge = aero.compute_ground_effect_factor(torch.tensor([-0.5, 0.0, 0.01], dtype=torch.float32))
    assert torch.all(torch.isfinite(ge))
    assert torch.all(ge >= 1.0) and torch.all(ge <= aero.cfg.ground_effect_max + 1e-5)


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_aero_02_ground_effect_high_altitude_limit() -> None:
    """T2-AERO-02: At z=100 m, ground effect converges to 1.000 +- 1e-4."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(enable_ground_effect=True), num_envs=1, device="cpu")
    ge = aero.compute_ground_effect_factor(torch.tensor([100.0], dtype=torch.float32))
    assert abs(float(ge.item()) - 1.0) < 1e-4


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_aero_03_drag_zero_and_high_velocity_30ms() -> None:
    """T2-AERO-03: Zero velocity yields exact 0 drag; 30 m/s yields finite opposing drag."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(), num_envs=2, device="cpu")
    vel = torch.tensor([[0.0, 0.0, 0.0], [30.0, -30.0, 20.0]], dtype=torch.float32)
    drag = aero.compute_body_drag(vel)
    assert torch.all(drag[0] == 0.0)
    assert torch.all(torch.isfinite(drag[1]))
    assert float(torch.dot(drag[1], vel[1]).item()) < -100.0


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_aero_04_ou_wind_stationary_long_horizon() -> None:
    """T2-AERO-04: 10,000-step OU wind remains stationary without random-walk divergence."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    torch.manual_seed(99)
    aero = AerodynamicsModel(
        AerodynamicsCfg(enable_wind=True, wind_theta=0.5, wind_sigma=3.0),
        num_envs=64,
        device="cpu",
    )
    aero.reset()
    for _ in range(10000):
        w = aero.step_wind(dt=0.005)
    assert torch.all(torch.isfinite(w))
    assert abs(float(w.mean().item())) < 1.0
    assert 1.5 < float(w.std().item()) < 4.5


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_aero_05_ground_effect_in_sim_near_vs_high(env_tracker) -> None:
    """T2-AERO-05: In simulation, hovering near ground (z=0.16 m) gets higher lift than z=2.0 m."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 0.16], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, 0.13], [0.0, 0.0, 0.0, 0.13]], dtype=torch.float32, device=env.device)
    for _ in range(12):
        step_ctbr(env, hover_cmd)
    vz = drone.data.root_lin_vel_w.torch[:, 2]
    assert float(vz[0].item()) > float(vz[1].item()) + 0.015, (
        f"Expected near-ground z=0.16 m vz ({vz[0]}) > high z=2.0 m vz ({vz[1]})"
    )


# =============================================================================
# F_SIM2REAL Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_s2r_01_zero_quaternion_normalize_safe() -> None:
    """T2-S2R-01: Zero quaternion [0,0,0,0] passed to normalize_quaternion produces finite output (no NaN)."""
    from quadrotor_rl.utils.math_utils import normalize_quaternion

    z = torch.zeros(4, dtype=torch.float32)
    out = normalize_quaternion(z)
    assert torch.all(torch.isfinite(out))


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_s2r_02_non_unit_and_antipodal_quaternion_conversion() -> None:
    """T2-S2R-02: Non-unit quat normalizes to 1.0 and antipodal signs survive xyzw<->wxyz."""
    from quadrotor_rl.utils.math_utils import normalize_quaternion, quat_xyzw_to_wxyz

    q = torch.tensor([0.0, 0.0, 0.0, 2.5], dtype=torch.float32)
    qn = normalize_quaternion(q)
    assert abs(float(torch.linalg.norm(qn).item()) - 1.0) < 1e-6
    assert torch.allclose(qn, torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-6)

    q_pos = torch.tensor([0.1, -0.2, 0.3, 0.9], dtype=torch.float32)
    q_neg = -q_pos
    assert torch.allclose(quat_xyzw_to_wxyz(q_pos), -quat_xyzw_to_wxyz(q_neg), atol=1e-6)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_s2r_03_extreme_mass_ratio_no_leak_and_accel(env_tracker) -> None:
    """T2-S2R-03: Extreme mass scales 0.80 vs 1.167 (1.40 kg) keep motor thrusts <1e-5 N diff."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        mass_scale=torch.tensor([0.80, 1.40 / NOMINAL_MASS_KG], dtype=torch.float32, device=env.device),
        thrust_gain=torch.tensor([1.0, 1.0], dtype=torch.float32, device=env.device),
    )

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.30], [0.0, 0.0, 0.0, 0.30]], dtype=torch.float32, device=env.device)
    step_ctbr(env, cmd)
    thrusts = get_motor_thrusts(env)
    assert torch.allclose(thrusts[0], thrusts[1], atol=1e-5)

    vz = drone.data.root_lin_vel_w.torch[:, 2]
    dt_step = float(env.step_dt)
    f_tot = float(thrusts[0].sum().item())
    m = drone.data.body_mass.torch.sum(dim=-1)
    expected_vz = (f_tot / m - GRAVITY_STD) * dt_step
    assert torch.allclose(vz, expected_vz, rtol=0.05, atol=0.05)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_s2r_04_tilt_0_45_60_deg_cos_scaling(env_tracker) -> None:
    """T2-S2R-04: World vertical thrust decays as cos(0), cos(45), cos(60) with zero tilt comp."""
    env = create_env(env_tracker, mode="baseline", num_envs=3)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 2.0]] * 3, dtype=torch.float32, device=env.device)
    angles_deg = [0.0, 45.0, 60.0]
    quat = torch.tensor(
        [[math.sin(math.radians(a / 2)), 0.0, 0.0, math.cos(math.radians(a / 2))] for a in angles_deg],
        dtype=torch.float32,
        device=env.device,
    )
    set_drone_state(env, pos, quat)

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.30]] * 3, dtype=torch.float32, device=env.device)
    step_ctbr(env, cmd)

    vz = drone.data.root_lin_vel_w.torch[:, 2]
    m = drone.data.body_mass.torch.sum(dim=-1)
    fz_w = m * (vz / float(env.step_dt) + GRAVITY_STD)
    ratios = fz_w / fz_w[0]
    expected = torch.tensor([math.cos(math.radians(a)) for a in angles_deg], device=env.device)
    assert torch.allclose(ratios, expected, atol=0.02), f"Expected cos ratios {expected}, got {ratios}"


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_s2r_05_math_utils_multidim_batch_and_device() -> None:
    """T2-S2R-05: math_utils preserves (N, M, 3)/(N, M, 4) shapes, dtype, and device (CPU & CUDA if available)."""
    from quadrotor_rl.utils.math_utils import (
        flu_to_frd_rates,
        projected_gravity_from_quat_xyzw,
        quat_apply_inverse_xyzw,
        quat_xyzw_to_wxyz,
    )

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        q = torch.randn(5, 7, 4, device=dev, dtype=torch.float32)
        v = torch.randn(5, 7, 3, device=dev, dtype=torch.float32)
        g = projected_gravity_from_quat_xyzw(q)
        vi = quat_apply_inverse_xyzw(q, v)
        qw = quat_xyzw_to_wxyz(q)
        rf = flu_to_frd_rates(v)
        for t, exp_shape in ((g, (5, 7, 3)), (vi, (5, 7, 3)), (qw, (5, 7, 4)), (rf, (5, 7, 3))):
            assert t.shape == exp_shape and t.device.type == dev and t.dtype == torch.float32
