"""Tier 1 Feature Coverage Tests: Physics, URDF, Propulsion, Aerodynamics, Sim2Real (20 tests)."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from tests_e2e.helpers import (
    ARM_XY_M,
    F_MOTOR_MAX_NOMINAL,
    F_QUAD_MAX_NOMINAL,
    F90_DATASHEET_POINTS,
    GRAVITY_STD,
    MASS_TOL_KG,
    NOMINAL_MASS_KG,
    REPO_ROOT,
    ROTOR_RADIUS_M,
    TAU_HOVER_NOMINAL,
    TWR_NOMINAL,
    WHEELBASE_DIAG_M,
    create_env,
    get_drone_articulation,
    get_motor_thrusts,
    set_drone_state,
    set_env_domain_params,
    step_ctbr,
)

URDF_PATH = REPO_ROOT / "assets" / "urdf" / "quadrotor.urdf"
THRUST_BENCH_PATH = REPO_ROOT / "assets" / "thrust_bench" / "motor_prop_hq70403_f90.json"


# =============================================================================
# F_URDF (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_urdf_01_valid_xml_topology_and_wheelbase() -> None:
    """T1-URDF-01: Valid URDF XML with base->base_joint->base_link and 295 mm X-frame motors."""
    assert URDF_PATH.is_file(), f"Missing URDF at {URDF_PATH}"
    tree = ET.parse(URDF_PATH)
    root = tree.getroot()
    assert root.tag == "robot"

    links = {el.attrib["name"]: el for el in root.findall("link") if "name" in el.attrib}
    joints = {el.attrib["name"]: el for el in root.findall("joint") if "name" in el.attrib}
    assert "base" in links, "URDF missing virtual root 'base' link"
    assert "base_link" in links, "URDF missing 'base_link'"
    assert "base_joint" in joints, "URDF missing 'base_joint'"

    base_joint = joints["base_joint"]
    assert base_joint.attrib.get("type") == "fixed"
    assert base_joint.find("parent").attrib["link"] == "base"
    assert base_joint.find("child").attrib["link"] == "base_link"

    # Verify 4 rotor/motor visual cylinders at +-0.1043 m XY (295 mm diagonal wheelbase)
    prop_xy: list[tuple[float, float]] = []
    for visual in links["base_link"].findall("visual"):
        cyl = visual.find("./geometry/cylinder")
        if cyl is not None and abs(float(cyl.attrib.get("radius", 0.0)) - ROTOR_RADIUS_M) < 0.002:
            origin = visual.find("origin")
            assert origin is not None
            xyz = [float(v) for v in origin.attrib["xyz"].split()]
            prop_xy.append((xyz[0], xyz[1]))

    assert len(prop_xy) == 4, f"Expected 4 7-inch rotor discs in URDF, found {len(prop_xy)}"
    quadrants = {(1 if x > 0 else -1, 1 if y > 0 else -1) for x, y in prop_xy}
    assert quadrants == {(1, 1), (1, -1), (-1, 1), (-1, -1)}
    for x, y in prop_xy:
        assert abs(abs(x) - ARM_XY_M) < 0.002
        assert abs(abs(y) - ARM_XY_M) < 0.002
        diag_wb = 2.0 * math.hypot(x, y)
        assert abs(diag_wb - WHEELBASE_DIAG_M) < 0.002


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_urdf_02_nominal_total_mass() -> None:
    """T1-URDF-02: Sum of URDF link masses is within 1.20 kg +- 0.02 kg."""
    root = ET.parse(URDF_PATH).getroot()
    total_mass = sum(
        float(mass_el.attrib["value"])
        for mass_el in root.findall("./link/inertial/mass")
    )
    assert abs(total_mass - NOMINAL_MASS_KG) <= MASS_TOL_KG, (
        f"URDF total mass {total_mass:.4f} kg outside {NOMINAL_MASS_KG} +- {MASS_TOL_KG}"
    )


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_urdf_03_positive_definite_symmetric_inertia() -> None:
    """T1-URDF-03: URDF inertia tensor is symmetric, positive-definite, and satisfies triangle inequalities."""
    root = ET.parse(URDF_PATH).getroot()
    base_link = next(el for el in root.findall("link") if el.attrib.get("name") == "base_link")
    ine = base_link.find("./inertial/inertia")
    assert ine is not None
    ixx = float(ine.attrib["ixx"])
    ixy = float(ine.attrib["ixy"])
    ixz = float(ine.attrib["ixz"])
    iyy = float(ine.attrib["iyy"])
    iyz = float(ine.attrib["iyz"])
    izz = float(ine.attrib["izz"])

    mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
    assert np.allclose(mat, mat.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(mat)
    assert np.all(eigs > 0.0), f"Inertia eigenvalues not strictly positive: {eigs}"
    assert ixx > 0.0 and iyy > 0.0 and izz > 0.0
    assert ixx + iyy > izz and ixx + izz > iyy and iyy + izz > ixx


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_urdf_04_cloud_free_uris() -> None:
    """T1-URDF-04: URDF contains zero cloud/external omniverse://, http(s)://, or package:// URIs."""
    text = URDF_PATH.read_text(encoding="utf-8")
    for forbidden in ("omniverse://", "http://", "https://", "package://", "s3://"):
        assert forbidden not in text, f"Forbidden cloud/external URI '{forbidden}' in {URDF_PATH}"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_urdf_05_isaaclab_cloud_free_spawn_and_mass(env_tracker) -> None:
    """T1-URDF-05: Spawn QuadrotorEnv cleanly without Nucleus; check PhysX mass and ground plane."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    env.reset()
    drone = get_drone_articulation(env)
    masses = drone.data.body_mass.torch.sum(dim=-1)
    assert masses.shape == (4,)
    assert torch.all(torch.abs(masses - NOMINAL_MASS_KG) <= MASS_TOL_KG), f"Unexpected masses: {masses}"

    # Verify local ground collider exists at z=0 by checking USD stage prim or gravity drop stability
    stage = env.sim.stage if hasattr(env.sim, "stage") else None
    if stage is not None:
        ground_prim = stage.GetPrimAtPath("/World/ground")
        assert ground_prim.IsValid(), "Expected local ground collider prim at /World/ground"


# =============================================================================
# F_DYN (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_dyn_01_timing_50hz_policy_200hz_physics(env_tracker) -> None:
    """T1-DYN-01: Verify QuadrotorEnvCfg runs >= 200 Hz inner loop and 50 Hz RL step."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    dt = float(env.cfg.sim.dt)
    decimation = int(env.cfg.decimation)
    assert dt <= 0.005 + 1e-9, f"Expected inner physics dt <= 0.005 (200 Hz), got {dt}"
    assert math.isclose(dt * decimation, 0.02, rel_tol=0.0, abs_tol=1e-6), (
        f"Expected 50 Hz RL step (0.02 s), got dt*decimation={dt * decimation}"
    )


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_dyn_02_propulsion_first_order_lag_step_response() -> None:
    """T1-DYN-02: PropulsionModel steps monotonically from 0 N to 10 N without instant jump."""
    from quadrotor_rl.dynamics import PropulsionCfg, PropulsionModel

    cfg = PropulsionCfg(motor_tau=0.030)
    prop = PropulsionModel(cfg, num_envs=2, device="cpu")
    prop.reset(init_thrust=0.0)

    f_cmd = torch.full((2, 4), 10.0, dtype=torch.float32)
    history = [prop.motor_thrusts.clone()]
    for _ in range(10):
        f_act = prop.compute_motor_dynamics(f_cmd, dt=0.005)
        assert torch.all(f_act >= 0.0)
        assert torch.all(f_act <= F_MOTOR_MAX_NOMINAL + 1e-5)
        history.append(f_act.clone())

    # Step 1 must not jump straight to 10.0 N
    assert torch.all(history[1] > 0.0) and torch.all(history[1] < 5.0)
    # Monotonically increasing toward 10.0 N
    for i in range(len(history) - 1):
        assert torch.all(history[i + 1] > history[i])
        assert torch.all(history[i + 1] <= 10.0 + 1e-5)


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_dyn_03_mixer_hover_allocation_and_roundtrip() -> None:
    """T1-DYN-03: QuadrotorMixer allocates 11.77 N evenly and reconstructs exact wrench."""
    from quadrotor_rl.dynamics import QuadrotorMixer, QuadrotorMixerCfg

    mixer = QuadrotorMixer(QuadrotorMixerCfg(), device="cpu")
    collective = torch.tensor([11.77, 25.0], dtype=torch.float32)
    torque = torch.tensor([[0.0, 0.0, 0.0], [0.4, -0.3, 0.15]], dtype=torch.float32)

    f_motors = mixer.allocate(collective, torque)
    assert f_motors.shape == (2, 4)
    assert torch.allclose(f_motors[0], torch.full((4,), 11.77 / 4.0), atol=1e-5)

    rec_thrust, rec_torque = mixer.forces_to_wrench(f_motors)
    assert torch.allclose(rec_thrust, collective, atol=1e-5)
    assert torch.allclose(rec_torque, torque, atol=1e-5)


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_dyn_04_rate_controller_axis_signs_and_zero_error() -> None:
    """T1-DYN-04: RateController returns zero at zero error and positive torques for +FLU commands."""
    from quadrotor_rl.dynamics import RateController, RateControllerCfg

    ctrl = RateController(RateControllerCfg(), num_envs=4, device="cpu")
    ctrl.reset()

    zero = torch.zeros((4, 3), dtype=torch.float32)
    tau_zero = ctrl.step(zero, zero, dt=0.005, rate_gain_scale=torch.ones(4))
    assert torch.allclose(tau_zero, zero, atol=1e-7)

    # Test each axis independently on a fresh reset controller
    for axis in range(3):
        ctrl.reset()
        cmd = torch.zeros((4, 3), dtype=torch.float32)
        cmd[:, axis] = 1.5
        tau = ctrl.step(cmd, zero, dt=0.005, rate_gain_scale=torch.ones(4))
        assert torch.all(tau[:, axis] > 0.0), f"Axis {axis} torque should be positive: {tau}"
        for other in range(3):
            if other != axis:
                assert torch.allclose(tau[:, other], torch.zeros(4), atol=1e-6)


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_dyn_05_propulsion_constants_and_datasheet_alignment() -> None:
    """T1-DYN-05: Verify F90 datasheet JSON, quad max thrust 92.63 N, TWR ~7.87, tau_hover < 0.15."""
    from quadrotor_rl.dynamics import PropulsionCfg, PropulsionModel

    with THRUST_BENCH_PATH.open("r", encoding="utf-8") as f:
        bench = json.load(f)
    assert 23.14 <= bench["dynamics_summary"]["max_thrust_single_motor_n"] <= 23.17
    assert 92.55 <= bench["dynamics_summary"]["max_thrust_quad_n"] <= 92.65
    assert abs(bench["dynamics_summary"]["thrust_to_weight_ratio"] - TWR_NOMINAL) < 0.05

    cfg = PropulsionCfg()
    assert abs(cfg.f_motor_max_nominal - F_MOTOR_MAX_NOMINAL) <= 0.02
    assert abs(cfg.f_quad_max_nominal - F_QUAD_MAX_NOMINAL) <= 0.05
    assert abs(F90_DATASHEET_POINTS[1.00][1] - F_MOTOR_MAX_NOMINAL) <= 0.02
    assert 0.12 < TAU_HOVER_NOMINAL < 0.15

    prop = PropulsionModel(cfg, num_envs=1, device="cpu")
    f_hover = prop.collective_thrust_to_newtons(torch.tensor([TAU_HOVER_NOMINAL]))
    assert abs(float(f_hover.item()) - NOMINAL_MASS_KG * GRAVITY_STD) < 0.02


# =============================================================================
# F_AERO (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_aero_01_ground_effect_near_vs_far() -> None:
    """T1-AERO-01: Cheeseman-Bennett ground effect > 1.02 at z=0.15 m, > 1.01 at z=0.20 m, and ~1.0 at z=5.0 m."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(enable_ground_effect=True), num_envs=3, device="cpu")
    ge = aero.compute_ground_effect_factor(torch.tensor([0.15, 0.20, 5.0], dtype=torch.float32))
    assert float(ge[0]) > 1.02
    assert float(ge[1]) > 1.01
    assert abs(float(ge[2]) - 1.0) < 1e-3
    assert float(ge[0]) > float(ge[1]) > float(ge[2])


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_aero_02_body_drag_opposes_velocity() -> None:
    """T1-AERO-02: Body drag is zero at rest and opposes velocity vector when moving."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(), num_envs=2, device="cpu")
    vel = torch.tensor([[0.0, 0.0, 0.0], [5.0, -3.0, 2.0]], dtype=torch.float32)
    drag = aero.compute_body_drag(vel)
    assert torch.allclose(drag[0], torch.zeros(3), atol=1e-7)
    assert torch.all(torch.isfinite(drag[1]))
    assert float(torch.dot(drag[1], vel[1]).item()) < 0.0


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_aero_03_quadratic_drag_superlinear_scaling() -> None:
    """T1-AERO-03: Doubling high body velocity increases drag magnitude > 2x due to quadratic term."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(drag_linear=0.12, drag_quadratic=0.05), num_envs=2, device="cpu")
    vel = torch.tensor([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float32)
    drag = aero.compute_body_drag(vel)
    mag_2 = float(torch.linalg.norm(drag[0]).item())
    mag_4 = float(torch.linalg.norm(drag[1]).item())
    assert mag_4 > 2.0 * mag_2 + 1e-3


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_aero_04_ou_wind_correlated_and_bounded() -> None:
    """T1-AERO-04: OU wind with wind_sigma > 0 produces finite, temporally correlated disturbances."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    torch.manual_seed(7)
    aero = AerodynamicsModel(AerodynamicsCfg(enable_wind=True, wind_theta=0.5, wind_sigma=1.5), num_envs=32, device="cpu")
    aero.reset()

    samples = []
    for _ in range(200):
        w = aero.step_wind(dt=0.005)
        assert torch.all(torch.isfinite(w))
        samples.append(w.clone())
    traj = torch.stack(samples, dim=0)  # (200, 32, 3)
    assert float(traj.std().item()) > 0.2
    assert float(traj.abs().max().item()) < 15.0
    # Temporal correlation at lag 1 should be strongly positive for theta*dt = 0.0025
    corr = torch.sum(traj[:-1] * traj[1:]) / torch.sqrt(torch.sum(traj[:-1] ** 2) * torch.sum(traj[1:] ** 2))
    assert float(corr.item()) > 0.95


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_aero_05_ou_wind_disabled_in_baseline() -> None:
    """T1-AERO-05: OU wind remains identically 0.0 when wind is disabled."""
    from quadrotor_rl.dynamics import AerodynamicsCfg, AerodynamicsModel

    aero = AerodynamicsModel(AerodynamicsCfg(enable_wind=False, wind_sigma=0.0), num_envs=8, device="cpu")
    aero.reset()
    for _ in range(50):
        w = aero.step_wind(dt=0.005)
        assert torch.all(w == 0.0)


# =============================================================================
# F_SIM2REAL (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_s2r_01_no_privileged_mass_leak(env_tracker) -> None:
    """T1-S2R-01: Identical action & state with mass_scale=0.8 vs 1.3 produces identical motor thrusts (N)."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    set_env_domain_params(
        env,
        mass_scale=torch.tensor([0.8, 1.3], dtype=torch.float32, device=env.device),
        thrust_gain=torch.tensor([1.0, 1.0], dtype=torch.float32, device=env.device),
    )

    hover_ctbr = torch.tensor(
        [[0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.0, 0.25]],
        dtype=torch.float32,
        device=env.device,
    )
    for _ in range(5):
        step_ctbr(env, hover_ctbr)

    thrusts = get_motor_thrusts(env)
    assert thrusts.shape == (2, 4)
    assert torch.allclose(thrusts[0], thrusts[1], atol=1e-5), (
        f"Privileged mass leak detected: motor thrusts differ {thrusts[0]} vs {thrusts[1]}"
    )


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_s2r_02_mass_affects_vertical_acceleration(env_tracker) -> None:
    """T1-S2R-02: Lighter mass_scale=0.8 accelerates upward faster than mass_scale=1.3 under identical thrust."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        mass_scale=torch.tensor([0.8, 1.3], dtype=torch.float32, device=env.device),
        thrust_gain=torch.tensor([1.0, 1.0], dtype=torch.float32, device=env.device),
    )

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.0, 0.25]], dtype=torch.float32, device=env.device)
    for _ in range(10):
        step_ctbr(env, cmd)

    vz = drone.data.root_lin_vel_w.torch[:, 2]
    assert float(vz[0]) > float(vz[1]) + 0.5, f"Expected lighter env 0 vz ({vz[0]}) > env 1 ({vz[1]})"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_s2r_03_no_hidden_tilt_compensation(env_tracker) -> None:
    """T1-S2R-03: 30 deg roll reduces world Z thrust by cos(30 deg) without hidden auto-boost."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    # Env 0: level (0 deg); Env 1: 30 deg roll in XYZW -> (sin(15 deg), 0, 0, cos(15 deg))
    half_ang = math.radians(15.0)
    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor(
        [[0.0, 0.0, 0.0, 1.0], [math.sin(half_ang), 0.0, 0.0, math.cos(half_ang)]],
        dtype=torch.float32,
        device=env.device,
    )
    set_drone_state(env, pos, quat)

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.30], [0.0, 0.0, 0.0, 0.30]], dtype=torch.float32, device=env.device)
    step_ctbr(env, cmd)

    # Check both body motor thrust invariance and actual world Z acceleration scaling
    thrusts = get_motor_thrusts(env)
    f_body_0 = float(thrusts[0].sum().item())
    f_body_1 = float(thrusts[1].sum().item())
    assert abs(f_body_0 - f_body_1) < 1e-3, f"Hidden tilt compensation boosted body thrust: {f_body_0} vs {f_body_1}"

    vz = drone.data.root_lin_vel_w.torch[:, 2]
    dt_step = float(env.step_dt)
    # Effective world vertical force = m * (vz / dt + g)
    m = drone.data.body_mass.torch.sum(dim=-1)
    fz_w_0 = float((m[0] * (vz[0] / dt_step + GRAVITY_STD)).item())
    fz_w_1 = float((m[1] * (vz[1] / dt_step + GRAVITY_STD)).item())
    ratio = fz_w_1 / max(fz_w_0, 1e-6)
    assert abs(ratio - math.cos(math.radians(30.0))) < 0.02, (
        f"Expected world Z force ratio cos(30 deg)={math.cos(math.radians(30.0)):.4f}, got {ratio:.4f}"
    )


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_s2r_04_quat_xyzw_wxyz_roundtrip() -> None:
    """T1-S2R-04: Verify quat_xyzw_to_wxyz and quat_wxyz_to_xyzw exactness & roundtrip."""
    from quadrotor_rl.utils.math_utils import quat_wxyz_to_xyzw, quat_xyzw_to_wxyz

    ident_xyzw = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    ident_wxyz = quat_xyzw_to_wxyz(ident_xyzw)
    assert torch.allclose(ident_wxyz, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6)

    torch.manual_seed(11)
    q = torch.randn(32, 4, dtype=torch.float32)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    rt = quat_wxyz_to_xyzw(quat_xyzw_to_wxyz(q))
    assert torch.allclose(rt, q, atol=1e-6)


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_s2r_05_flu_frd_rate_conversion() -> None:
    """T1-S2R-05: Verify flu_to_frd_rates and frd_to_flu_rates follow diag(1, -1, -1)."""
    from quadrotor_rl.utils.math_utils import flu_to_frd_rates, frd_to_flu_rates

    rates = torch.tensor([1.2, -0.5, 0.8], dtype=torch.float32)
    frd = flu_to_frd_rates(rates)
    assert torch.allclose(frd, torch.tensor([1.2, 0.5, -0.8]), atol=1e-6)
    assert torch.allclose(frd_to_flu_rates(frd), rates, atol=1e-6)
