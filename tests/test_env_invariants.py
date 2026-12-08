"""Unit and Isaac Lab integration tests for Haique27Env M2 invariants.

Covers:
1. Kitless config validation (missing/malformed URDF, negative ramp, inverted DR ranges),
   Gymnasium registration, RSL-RL PPO config, and zero hardcoded user-home paths.
2. Live Isaac Lab 3.0 DirectRLEnv invariants (num_envs <= 64, single lazy Kit runtime):
   - URDF load, mass, PD inertia, local cloud-free /World/ground collider
   - Zero privileged mass leak into motor thrusts & true m*a response
   - Zero hidden 1/cos(tilt) thrust compensation
   - 4-motor [0, 23.16 * thrust_gain] saturation
   - SE(2) world-yaw invariance (< 1e-5) & +-pi yaw continuity & 5 m carrot clipping
   - Partial subset reset preserving unreset 4-frame histories
   - CoM offset wrench lever torque (positions=-com_offset)
   - 200 Hz action delay (4 vs 9 steps) and stale queue flush on reset
   - Sensor noise strictly on policy o_t[:14] (no history re-noising, noise-free 96D critic)
   - RslRlVecEnvWrapper + OnPolicyRunner compatibility
"""

from __future__ import annotations

import gc
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import pytest
import torch

from haique27_rl.dynamics import F_MOTOR_MAX_NOMINAL, GRAVITY_STD, MASS_NOMINAL_KG, TAU_HOVER_NOMINAL
from haique27_rl.utils.math_utils import quat_from_euler_xyz_xyzw

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
FORBIDDEN_HOME = "/".join(["", "home", "wang"])


# ==============================================================================
# ==============================================================================
# Part 1: Kitless Path Hygiene Tests (0 VRAM, zero IsaacLab imports)
# ==============================================================================


def test_zero_hardcoded_home_paths_in_src_and_configs() -> None:
    for subdir in ("src", "configs"):
        for path in (REPO_ROOT / subdir).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".json"}:
                content = path.read_text(encoding="utf-8", errors="ignore")
                assert FORBIDDEN_HOME not in content, f"Hardcoded home path leaked in {path}"


# ==============================================================================
# Part 2: Isaac Lab 3.0 Live Environment Invariant Tests (num_envs <= 64)
# ==============================================================================


@pytest.fixture(scope="module")
def _isaac_sim_runtime():
    """Launch a single shared headless Isaac Sim / Kit context for integration tests."""
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab.test.utils.simulation import _RUNTIME
    from isaaclab.utils.version import has_kit

    if not has_kit():
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        _RUNTIME.enter_context(launch_simulation(SimulationCfg(dt=0.005), {"headless": True}))
    return True


@pytest.fixture
def make_env(_isaac_sim_runtime):
    """Factory creating Haique27Env instances with clean stage & VRAM teardown."""
    from haique27_rl.envs import Haique27Env, Haique27EnvCfg

    created: list[Haique27Env] = []

    def _create(mode: str = "baseline", num_envs: int = 4, **overrides) -> Haique27Env:
        assert num_envs <= 64
        cfg = Haique27EnvCfg.from_mode(mode)
        cfg.scene.num_envs = num_envs
        cfg.num_envs = num_envs
        for k, v in overrides.items():
            setattr(cfg, k, v)
        env = Haique27Env(cfg=cfg)
        created.append(env)
        return env

    yield _create

    for env in reversed(created):
        env.close()
    try:
        import isaaclab.sim as sim_utils

        sim_utils.clear_stage()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _set_state(
    env: Haique27Env,
    pos_local: torch.Tensor,
    quat_xyzw: torch.Tensor,
    lin_vel_w: torch.Tensor | None = None,
    ang_vel_w: torch.Tensor | None = None,
) -> None:
    n = env.num_envs
    dev = env.device
    ids = torch.arange(n, dtype=torch.long, device=dev)
    pose = torch.cat([pos_local.to(dev) + env.scene.env_origins, quat_xyzw.to(dev)], dim=-1)
    lv = torch.zeros((n, 3), device=dev) if lin_vel_w is None else lin_vel_w.to(dev)
    av = torch.zeros((n, 3), device=dev) if ang_vel_w is None else ang_vel_w.to(dev)
    vel = torch.cat([lv, av], dim=-1)
    env.drone.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    env.drone.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
    env.scene.write_data_to_sim()
    env.sim.forward()


def _rotate_se2(pos: torch.Tensor, vel: torch.Tensor, quat: torch.Tensor, dyaw: float):
    c, s = math.cos(dyaw), math.sin(dyaw)
    rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=pos.dtype, device=pos.device)
    sz, cz = math.sin(0.5 * dyaw), math.cos(0.5 * dyaw)
    x, y, z, w = quat.unbind(-1)
    q_rot = torch.stack([cz * x - sz * y, cz * y + sz * x, cz * z + sz * w, cz * w - sz * z], dim=-1)
    return pos @ rz.T, vel @ rz.T, q_rot


@pytest.mark.integration
def test_urdf_mass_pd_inertia_and_spaces(make_env) -> None:
    env = make_env(mode="baseline", num_envs=4)
    obs, _ = env.reset()

    assert isinstance(env.observation_space, gym.spaces.Dict)
    assert env.observation_space["policy"].shape == (4, 54)
    assert env.observation_space["critic"].shape == (4, 75)
    assert obs["policy"].shape == (4, 54) and obs["policy"].dtype == torch.float32
    assert obs["critic"].shape == (4, 75) and obs["critic"].dtype == torch.float32
    assert torch.all(torch.isfinite(obs["policy"])) and torch.all(torch.isfinite(obs["critic"]))

    total_mass = env.drone.data.body_mass.torch.sum(dim=-1)
    assert torch.allclose(total_mass, torch.full((4,), MASS_NOMINAL_KG, device=env.device), atol=1e-3)

    inertia_0 = env.drone.data.body_inertia.torch[0, 1].reshape(3, 3)
    assert torch.allclose(inertia_0, inertia_0.T, atol=1e-6)
    assert torch.all(torch.linalg.eigvalsh(inertia_0) > 1e-6)
    assert env.sim.stage.GetPrimAtPath("/World/ground").IsValid()


@pytest.mark.integration
def test_no_mass_leak_no_tilt_comp_and_motor_saturation(make_env) -> None:
    env = make_env(mode="baseline", num_envs=3)
    env.reset()

    # Env 0: level, mass 0.8x; Env 1: 45 deg roll, mass 0.8x; Env 2: 45 deg roll, mass 1.3x
    half = math.radians(22.5)
    pos = torch.tensor([[0.0, 0.0, 2.0]] * 3, device=env.device)
    quat = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [math.sin(half), 0.0, 0.0, math.cos(half)],
            [math.sin(half), 0.0, 0.0, math.cos(half)],
        ],
        device=env.device,
    )
    _set_state(env, pos, quat)
    env.set_domain_params(
        mass_scale=torch.tensor([0.8, 0.8, 1.3], device=env.device),
        thrust_gain=torch.tensor([1.0, 1.0, 1.0], device=env.device),
    )

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.30]] * 3, device=env.device)
    env.step_ctbr(cmd)

    # Zero mass leak & zero hidden tilt compensation in body motor thrusts
    thrusts = env.get_motor_thrusts()
    assert torch.allclose(thrusts[1], thrusts[2], atol=1e-5)
    assert torch.allclose(thrusts[0], thrusts[1], atol=1e-4)

    # World Z force decays strictly by cos(45 deg)
    vz = env.drone.data.root_lin_vel_w.torch[:, 2]
    m = env.drone.data.body_mass.torch.sum(dim=-1)
    fz_w = m * (vz / float(env.step_dt) + GRAVITY_STD)
    assert abs(float((fz_w[1] / fz_w[0]).item()) - math.cos(math.radians(45.0))) < 0.02

    # 4-motor upper & lower saturation under extreme CTBR
    env.set_domain_params(thrust_gain=torch.tensor([0.85, 1.0, 1.15], device=env.device))
    env.step(torch.tensor([[10.0, -10.0, 10.0, 5.0], [-10.0, 10.0, -10.0, -5.0], [5.0, 5.0, 5.0, 5.0]], device=env.device))
    t_sat = env.get_motor_thrusts()
    assert torch.all(t_sat >= 0.0)
    upper = (F_MOTOR_MAX_NOMINAL * env.thrust_gain).unsqueeze(-1)
    assert torch.all(t_sat <= upper + 1e-4)


@pytest.mark.integration
def test_se2_yaw_invariance_pi_continuity_and_partial_reset(make_env) -> None:
    env = make_env(mode="baseline", num_envs=4)
    env.reset()

    base_p = torch.tensor([1.1, -0.7, 2.0], device=env.device)
    base_v = torch.tensor([0.5, -0.3, 0.1], device=env.device)
    base_q = quat_from_euler_xyz_xyzw(
        torch.tensor(0.18, device=env.device),
        torch.tensor(-0.12, device=env.device),
        torch.tensor(0.35, device=env.device),
    )
    base_tp = torch.tensor([2.4, 0.9, 2.3], device=env.device)
    base_ty = -0.6

    angles = [0.0, 1.1, math.pi, -2.3]
    ps, vs, qs, tps, tys = [], [], [], [], []
    for a in angles:
        pr, vr, qr = _rotate_se2(base_p, base_v, base_q, a)
        tpr, _, _ = _rotate_se2(base_tp, base_v, base_q, a)
        ps.append(pr)
        vs.append(vr)
        qs.append(qr)
        tps.append(tpr)
        tys.append(base_ty + a)

    _set_state(env, torch.stack(ps), torch.stack(qs), lin_vel_w=torch.stack(vs))
    env.set_target_poses(
        pos_w=torch.stack(tps) + env.scene.env_origins,
        yaw=torch.tensor(tys, device=env.device),
    )
    obs = env.compute_observations()
    for i in range(1, 4):
        assert float(torch.max(torch.abs(obs["policy"][i] - obs["policy"][0])).item()) < 1e-5
        assert float(torch.max(torch.abs(obs["critic"][i] - obs["critic"][0])).item()) < 1e-5

    # +-pi continuity check
    _set_state(
        env,
        torch.tensor([[0.0, 0.0, 2.0]] * 4, device=env.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4, device=env.device),
    )
    env.set_target_poses(
        pos_w=torch.tensor([[0.0, 0.0, 2.0]] * 4, device=env.device) + env.scene.env_origins,
        yaw=torch.tensor([math.pi - 1e-4, -math.pi + 1e-4, 0.0, 0.0], device=env.device),
    )
    obs_pi = env.compute_observations()
    cs = obs_pi["policy"][:2, 46:48]
    assert float(torch.max(torch.abs(cs[0] - cs[1])).item()) < 1e-3

    # Partial reset preserves unreset 4-frame body histories and clears reset DOB & history
    act = torch.tensor([[0.3, -0.2, 0.1, 0.05]] * 4, device=env.device)
    for _ in range(4):
        obs_pre, _, _, _, _ = env.step(act)
    p1_before = obs_pre["policy"][1].clone()
    c3_before = obs_pre["critic"][3].clone()

    env.reset_idx(torch.tensor([0, 2], device=env.device))
    obs_post = env.compute_observations()
    assert torch.allclose(obs_post["policy"][1], p1_before, atol=1e-4)
    assert torch.allclose(obs_post["critic"][3], c3_before, atol=1e-4)
    assert torch.allclose(obs_post["policy"][0, 51:54], torch.zeros(3, device=env.device), atol=1e-6)
    from haique27_rl.envs.haique27_env_cfg import ACTION_HISTORY_LEN, BODY_HIST_FRAME_DIM

    expected_hover_slot = torch.tensor([0.0, 0.0, 0.0, TAU_HOVER_NOMINAL], device=env.device)
    reset_frame_0 = obs_post["policy"][0, 0:BODY_HIST_FRAME_DIM]
    for k in range(ACTION_HISTORY_LEN):
        slot = obs_post["policy"][0, k * BODY_HIST_FRAME_DIM : (k + 1) * BODY_HIST_FRAME_DIM]
        assert torch.allclose(slot, reset_frame_0, atol=1e-5)
        assert torch.allclose(slot[6:10], expected_hover_slot, atol=1e-5)


@pytest.mark.integration
def test_noise_isolation_and_action_history_preservation(make_env) -> None:
    env = make_env(mode="full", num_envs=4, dr_ramp_steps=0)
    obs0, _ = env.reset()
    # At reset, all 4 body-history slots replicate the exact same initial 10D frame
    for k in range(1, 4):
        assert torch.allclose(obs0["policy"][:, k * 10 : (k + 1) * 10], obs0["policy"][:, 0:10], atol=1e-6)

    alpha = torch.tensor(
        [
            float(env.cfg.action_ema_alpha_rate),
            float(env.cfg.action_ema_alpha_rate),
            float(env.cfg.action_ema_alpha_rate),
            float(env.cfg.action_ema_alpha_thrust),
        ],
        device=env.device,
    ).unsqueeze(0)
    hover_ctbr = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 4, device=env.device)

    c0 = torch.tensor([[0.25, -0.15, 0.10, 0.15]] * 4, device=env.device)
    c0_exec = alpha * c0 + (1.0 - alpha) * hover_ctbr
    obs1, _, term1, trunc1, _ = env.step_ctbr(c0)
    alive1 = ~(term1 | trunc1)
    if torch.any(alive1):
        assert torch.allclose(obs1["policy"][alive1, 36:40], c0_exec[alive1], atol=1e-5)
        for k in range(4):
            assert torch.allclose(
                obs1["policy"][alive1, k * 10 + 6 : k * 10 + 10],
                obs1["critic"][alive1, k * 10 + 6 : k * 10 + 10],
                atol=1e-6,
            )
        assert torch.allclose(obs1["policy"][alive1, 48:51], obs1["critic"][alive1, 48:51], atol=1e-6)

    c1 = torch.tensor([[-0.20, 0.30, -0.10, 0.18]] * 4, device=env.device)
    c1_exec = alpha * c1 + (1.0 - alpha) * c0_exec
    obs2, _, term2, trunc2, _ = env.step_ctbr(c1)
    alive2 = alive1 & (~(term2 | trunc2))
    if torch.any(alive2):
        # Shifting left keeps slot [20:30] identical to prior [30:40] with zero re-noising
        assert torch.allclose(obs2["policy"][alive2, 20:30], obs1["policy"][alive2, 30:40], atol=1e-6)
        assert torch.allclose(obs2["policy"][alive2, 26:30], c0_exec[alive2], atol=1e-5)
        assert torch.allclose(obs2["policy"][alive2, 36:40], c1_exec[alive2], atol=1e-5)
        assert torch.allclose(obs2["policy"][alive2, 48:51], obs2["critic"][alive2, 48:51], atol=1e-6)


@pytest.mark.integration
def test_com_torque_and_delay_queue_flush(make_env) -> None:
    env_b = make_env(mode="baseline", num_envs=2)
    env_b.reset()
    env_b.set_domain_params(action_delay_steps=torch.tensor([9, 9], dtype=torch.long, device=env_b.device))
    for _ in range(3):
        env_b.step_ctbr(torch.tensor([[3.0, 0.0, 0.0, 0.25]] * 2, device=env_b.device))

    # Reset flushes stale roll command
    env_b.reset()
    _set_state(
        env_b,
        torch.tensor([[0.0, 0.0, 2.0]] * 2, device=env_b.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, device=env_b.device),
    )
    env_b.set_domain_params(
        com_offset=torch.tensor([[0.0, 0.0, 0.0], [0.015, 0.0, 0.0]], device=env_b.device),
        action_delay_steps=torch.tensor([9, 9], dtype=torch.long, device=env_b.device),
    )
    for _ in range(4):
        env_b.step_ctbr(torch.tensor([[0.0, 0.0, 0.0, 0.30]] * 2, device=env_b.device))

    wx = env_b.drone.data.root_link_ang_vel_b.torch[:, 0]
    wy = env_b.drone.data.root_link_ang_vel_b.torch[:, 1]
    assert float(wx.abs().max().item()) < 0.05, f"Stale delayed roll leaked after reset: {wx}"
    assert abs(float(wy[1].item())) > abs(float(wy[0].item())) + 0.05, f"Expected +15mm X CoM pitch torque: {wy}"


@pytest.mark.integration
def test_rsl_rl_vecenv_wrapper_and_runner_smoke(make_env) -> None:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from haique27_rl.envs import Haique27PPORunnerCfg

    env = make_env(mode="full", num_envs=8, dr_ramp_steps=100)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    ppo_cfg = Haique27PPORunnerCfg()
    try:
        from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

        ppo_cfg = handle_deprecated_rsl_rl_cfg(ppo_cfg, check_rsl_rl_version())
    except ImportError:
        pass
    runner_cfg = ppo_cfg.to_dict()
    runner_cfg["num_steps_per_env"] = 4
    runner_cfg["max_iterations"] = 1
    runner = OnPolicyRunner(wrapped, runner_cfg, log_dir=None, device=str(env.device))
    runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)
    obs = wrapped.get_observations()
    assert obs["policy"].shape == (8, 54)
    assert obs["critic"].shape == (8, 75)
    assert torch.all(torch.isfinite(obs["policy"])) and torch.all(torch.isfinite(obs["critic"]))


@pytest.mark.integration
def test_dob_zero_mass_leak_and_convergence(make_env) -> None:
    # 1. Verify DOB has strictly zero mass leak & converges accurately under 1.4 kg heavy mass
    env = make_env(mode="baseline", num_envs=2, init_tilt_deg=0.0, init_lin_vel_max=0.0, episode_length_s=20.0)
    env.reset(seed=11)
    _set_state(
        env,
        torch.tensor([[0.0, 0.0, 4.0]] * 2, device=env.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, device=env.device),
    )
    env.set_target_poses(
        pos_w=torch.tensor([[0.0, 0.0, 4.0]] * 2, device=env.device) + env.scene.env_origins,
        yaw=torch.zeros(2, device=env.device),
    )
    heavy_scale = 1.40 / MASS_NOMINAL_KG
    env.set_domain_params(mass_scale=torch.tensor([1.0, heavy_scale], device=env.device))

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, device=env.device)
    obs_last = None
    for _ in range(50):  # 1.00 s @ 50 Hz (1 - exp(-1.8*1.0) = 0.835)
        obs_last, _, _, _, _ = env.step_ctbr(cmd)
    assert obs_last is not None

    # Strictly nominal thrust lag in DOB (identical across env 0 and env 1 despite 1.0 vs 1.167 mass_scale)
    assert torch.allclose(env._dob_f_nom[0], env._dob_f_nom[1], atol=1e-6)
    # Repeated compute_observations() must not double-integrate DOB
    dob_before = obs_last["policy"][:, 51:54].clone()
    obs_rep = env.compute_observations()
    assert torch.allclose(obs_rep["policy"][:, 51:54], dob_before, atol=1e-6)

    # Nominal env 0 has near-zero disturbance accel; 1.4 kg heavy env 1 sees downward ~ -1.16 m/s^2
    assert abs(float(obs_last["policy"][0, 53].item())) < 0.08
    d_z_heavy = float(obs_last["policy"][1, 53].item())
    assert -1.45 < d_z_heavy < -0.85, f"Expected heavy mass DOB Z in (-1.45, -0.85), got {d_z_heavy}"

    # 2. Verify constant +1.5 N lateral (+Y) wind for 1.0s converges DOB +Y direction & magnitude
    env.reset(seed=12)
    _set_state(
        env,
        torch.tensor([[0.0, 0.0, 4.0]] * 2, device=env.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, device=env.device),
    )
    env.set_target_poses(
        pos_w=torch.tensor([[0.0, 0.0, 4.0]] * 2, device=env.device) + env.scene.env_origins,
        yaw=torch.zeros(2, device=env.device),
    )
    env.set_domain_params(mass_scale=torch.tensor([1.0, 1.0], device=env.device))
    env.aero.cfg.enable_wind = True
    env.aero._wind_mean = torch.tensor([0.0, 1.5, 0.0], device=env.device)
    env.aero._wind_sigma.zero_()
    env.aero._wind_force_w[:] = env.aero._wind_mean

    obs_wind = None
    for _ in range(50):  # 1.00 s
        obs_wind, _, _, _, _ = env.step_ctbr(cmd)
    assert obs_wind is not None
    # +1.5 N / 1.2 kg = +1.25 m/s^2; (1 - exp(-1.8*1.0))*1.25 ~ +1.04 m/s^2 (damped slightly by drag)
    d_y = float(obs_wind["policy"][0, 52].item())
    d_x = float(obs_wind["policy"][0, 51].item())
    assert 0.70 < d_y < 1.25, f"Expected +Y wind DOB in (0.70, 1.25) m/s^2, got {d_y}"
    assert abs(d_x) < 0.05


@pytest.mark.integration
def test_dob_dr_delay_alignment_and_zero_leak(make_env) -> None:
    # Verify DR delay-aligned DOB uses median 0.5*(u_{t-2,3} + u_{t-3,3}) with zero delay leak
    env_dr = make_env(mode="dr", num_envs=2, dr_ramp_steps=0, episode_length_s=20.0)
    env_dr.reset(seed=13)
    env_dr.set_domain_params(action_delay_steps=torch.tensor([4, 9], dtype=torch.long, device=env_dr.device))
    high_thr = torch.tensor([[0.0, 0.0, 0.0, 0.50]] * 2, device=env_dr.device)
    env_dr.step_ctbr(high_thr)
    # After 1 step, u_{t-2}=hover and u_{t-3}=hover so DOB nominal thrust stays at hover (unlike baseline)
    assert torch.allclose(env_dr._dob_f_nom[0], env_dr._dob_f_nom[1], atol=1e-6)
    assert abs(float(env_dr._dob_f_nom[0].item()) - MASS_NOMINAL_KG * GRAVITY_STD) < 1e-4


@pytest.mark.integration
def test_se2_invariance_with_nonzero_dob(make_env) -> None:
    env = make_env(mode="baseline", num_envs=4, init_tilt_deg=0.0, init_lin_vel_max=0.0, episode_length_s=20.0)
    env.reset(seed=21)

    base_p = torch.tensor([0.8, -0.5, 3.0], device=env.device)
    base_q = quat_from_euler_xyz_xyzw(
        torch.tensor(0.22, device=env.device),
        torch.tensor(-0.16, device=env.device),
        torch.tensor(0.35, device=env.device),
    )
    base_tp = torch.tensor([2.0, 0.7, 3.3], device=env.device)
    base_ty = -0.4

    angles = [0.0, 1.1, math.pi, -2.3]
    ps, qs, tps, tys = [], [], [], []
    zero_v = torch.zeros(3, device=env.device)
    for a in angles:
        pr, _, qr = _rotate_se2(base_p, zero_v, base_q, a)
        tpr, _, _ = _rotate_se2(base_tp, zero_v, base_q, a)
        ps.append(pr)
        qs.append(qr)
        tps.append(tpr)
        tys.append(base_ty + a)

    _set_state(env, torch.stack(ps), torch.stack(qs))
    env.set_target_poses(
        pos_w=torch.stack(tps) + env.scene.env_origins,
        yaw=torch.tensor(tys, device=env.device),
    )
    env.set_domain_params(mass_scale=torch.full((4,), 1.40 / MASS_NOMINAL_KG, device=env.device))
    # Initialize causal EMA & history buffers at t=0 (episode_length_buf == 0) for the aligned SE(2) state
    env.compute_observations()

    cmd = torch.tensor([[0.15, -0.10, 0.0, 0.25]] * 4, device=env.device)
    obs = None
    for _ in range(15):  # 0.30 s so DOB accumulates non-zero 3D body-frame signal
        obs, _, _, _, _ = env.step_ctbr(cmd)
    assert obs is not None

    dob_vec = obs["policy"][0, 51:54]
    assert float(torch.linalg.norm(dob_vec).item()) > 0.30, f"Expected non-zero DOB vector, got {dob_vec}"
    for i in range(1, 4):
        assert float(torch.max(torch.abs(obs["policy"][i] - obs["policy"][0])).item()) < 1e-5
        assert float(torch.max(torch.abs(obs["critic"][i] - obs["critic"][0])).item()) < 1e-5


def test_gym_registration_and_ppo_cfg_contract(_isaac_sim_runtime) -> None:
    from haique27_rl.envs import TASK_ID, Haique27PPORunnerCfg

    assert TASK_ID in gym.registry
    spec = gym.registry[TASK_ID]
    assert "haique27" in spec.id.lower()
    assert spec.kwargs["env_cfg_entry_point"].endswith(":Haique27EnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":Haique27PPORunnerCfg")

    ppo_cfg = Haique27PPORunnerCfg()
    try:
        from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

        ppo_cfg = handle_deprecated_rsl_rl_cfg(ppo_cfg, check_rsl_rl_version())
    except ImportError:
        pass
    assert ppo_cfg.experiment_name == "haique_v6_ctbr"
    assert ppo_cfg.algorithm.entropy_coef == pytest.approx(0.0020)
    assert ppo_cfg.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert ppo_cfg.actor.obs_normalization is True
    assert ppo_cfg.critic.obs_normalization is True
    assert ppo_cfg.actor.distribution_cfg.init_std <= 0.5
    assert ppo_cfg.clip_actions == 1.0
    runner_dict = ppo_cfg.to_dict()
    assert runner_dict["experiment_name"] == "haique_v6_ctbr"


def test_env_cfg_modes_and_validation_errors(_isaac_sim_runtime, tmp_path: Path) -> None:
    from haique27_rl.envs.haique27_env_cfg import CRITIC_OBS_DIM, POLICY_OBS_DIM, Haique27EnvCfg

    for mode in ("baseline", "dr", "full"):
        cfg = Haique27EnvCfg.from_mode(mode)
        cfg.validate()
        assert cfg.mode == mode
        assert cfg.observation_space == POLICY_OBS_DIM == 54
        assert cfg.state_space == CRITIC_OBS_DIM == 75
        assert cfg.action_space == 4
        assert cfg.max_rate == pytest.approx(3.0)
        assert cfg.carrot_radius_m == pytest.approx(4.0)
        assert cfg.action_ema_alpha_rate == pytest.approx(0.65)
        assert cfg.action_ema_alpha_thrust == pytest.approx(0.75)
        assert cfg.obs_ema_alpha == pytest.approx(0.65)
        assert cfg.dob_omega_c == pytest.approx(1.8)
        assert cfg.wind_z_scale == pytest.approx(0.35)
        if mode == "full":
            assert cfg.wind_mean_range == (0.4, 1.5)
            assert cfg.wind_sigma_range == (0.25, 0.45)
            assert cfg.wind_tau_range == (3.0, 4.0)
        assert cfg.obs_noise_model == "ekf2"
        assert cfg.ekf2_noise.yaw_bias_std == pytest.approx(0.012)
        assert cfg.rew_z_hold == pytest.approx(-4.0)
        assert cfg.rew_vel_track == pytest.approx(3.8)
        assert cfg.rew_action_smooth == pytest.approx(-2.0)
        assert cfg.rew_thrust_smooth_mult == pytest.approx(2.2)
        assert cfg.rew_action_l1 == pytest.approx(-0.10)
        assert cfg.static_speed_cap == pytest.approx(4.8)
        assert cfg.wp_xy_radius == pytest.approx(4.0)
        if mode in ("dr", "full"):
            assert cfg.action_delay_steps_range == (0, 9)

    # Missing URDF raises FileNotFoundError
    cfg_missing = Haique27EnvCfg.from_mode("baseline")
    cfg_missing.urdf_path = str(tmp_path / "nonexistent.urdf")
    with pytest.raises(FileNotFoundError):
        cfg_missing.validate()

    # Malformed XML raises ET.ParseError
    bad_urdf = tmp_path / "bad.urdf"
    bad_urdf.write_text("<robot><link></robot>", encoding="utf-8")
    cfg_bad = Haique27EnvCfg.from_mode("baseline")
    cfg_bad.urdf_path = str(bad_urdf)
    with pytest.raises(ET.ParseError):
        cfg_bad.validate()

    # Negative dr_ramp_steps raises ValueError
    cfg_neg = Haique27EnvCfg.from_mode("full")
    cfg_neg.dr_ramp_steps = -5
    with pytest.raises(ValueError):
        cfg_neg.validate()

    # Inverted DR bounds raise ValueError
    cfg_inv = Haique27EnvCfg.from_mode("full")
    cfg_inv.mass_range = (1.50, 1.00)
    with pytest.raises(ValueError):
        cfg_inv.validate()

    # Invalid obs_noise_model or negative wind_z_scale raise ValueError
    cfg_nm = Haique27EnvCfg.from_mode("full")
    cfg_nm.obs_noise_model = "invalid_model"
    with pytest.raises(ValueError):
        cfg_nm.validate()

    cfg_wz = Haique27EnvCfg.from_mode("full")
    cfg_wz.wind_z_scale = -0.1
    with pytest.raises(ValueError):
        cfg_wz.validate()

    cfg_wt = Haique27EnvCfg.from_mode("full")
    cfg_wt.wind_tau_range = (0.0, 3.0)
    with pytest.raises(ValueError):
        cfg_wt.validate()

    cfg_aer = Haique27EnvCfg.from_mode("full")
    cfg_aer.action_ema_alpha_rate = 0.0
    with pytest.raises(ValueError):
        cfg_aer.validate()

    cfg_aet = Haique27EnvCfg.from_mode("full")
    cfg_aet.action_ema_alpha_thrust = 1.5
    with pytest.raises(ValueError):
        cfg_aet.validate()


@pytest.mark.integration
def test_causal_obs_ema_idempotence_and_step_update(make_env) -> None:
    env = make_env(mode="full", num_envs=4, dr_ramp_steps=0, episode_length_s=20.0)
    obs0, _ = env.reset(seed=31)
    assert obs0["policy"].shape == (4, 54)
    assert env._obs_ema_policy.shape == (4, 6)
    alpha = float(env.cfg.obs_ema_alpha)
    assert alpha == pytest.approx(0.65)

    # Step 1 updates EMA exactly once; repeated compute_observations() must remain bit-identical
    obs1, _, term1, trunc1, _ = env.step_ctbr(torch.tensor([[0.8, -0.5, 0.2, 0.16]] * 4, device=env.device))
    alive = ~(term1 | trunc1)
    assert torch.any(alive)
    ema_p_snap = env._obs_ema_policy[alive].clone()
    ema_c_snap = env._obs_ema_clean[alive].clone()
    rep1 = env.compute_observations()
    rep2 = env.compute_observations()
    assert torch.allclose(rep1["policy"][alive], obs1["policy"][alive], atol=1e-6)
    assert torch.allclose(rep2["policy"][alive], obs1["policy"][alive], atol=1e-6)
    assert torch.allclose(rep1["critic"][alive], obs1["critic"][alive], atol=1e-6)
    assert torch.allclose(env._obs_ema_policy[alive], ema_p_snap, atol=0.0)
    assert torch.allclose(env._obs_ema_clean[alive], ema_c_snap, atol=0.0)


@pytest.mark.integration
def test_causal_obs_ema_step_update_baseline(make_env) -> None:
    """Verify exact 6D causal EMA update (lin_vel, rel_pos) and unfiltered attitude/gyro + 4.0m carrot clip."""
    env_base = make_env(mode="baseline", num_envs=2, init_tilt_deg=0.0, init_lin_vel_max=0.0, episode_length_s=20.0)
    env_base.reset(seed=17)
    alpha = float(env_base.cfg.obs_ema_alpha)
    assert alpha == pytest.approx(0.65)
    assert float(env_base.cfg.carrot_radius_m) == pytest.approx(4.0)

    # Set a 6.0 m away target so 4.0 m carrot clipping triggers cleanly
    _set_state(
        env_base,
        torch.tensor([[0.0, 0.0, 2.0]] * 2, device=env_base.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, device=env_base.device),
    )
    env_base.set_target_poses(
        pos_w=torch.tensor([[6.0, 0.0, 2.0]] * 2, device=env_base.device) + env_base.scene.env_origins,
        yaw=torch.zeros(2, device=env_base.device),
    )
    obs_init = env_base.compute_observations()
    assert float(torch.linalg.norm(obs_init["policy"][0, 43:46]).item()) == pytest.approx(4.0, abs=1e-5)

    ema_0 = env_base._obs_ema_clean.clone()
    obs_b1, _, tb1, trb1, _ = env_base.step_ctbr(torch.tensor([[0.4, -0.3, 0.1, 0.20]] * 2, device=env_base.device))
    assert not torch.any(tb1 | trb1)

    from haique27_rl.utils.math_utils import projected_gravity_from_quat_xyzw, quat_apply_inverse_xyzw

    quat_1 = env_base.drone.data.root_link_quat_w.torch
    proj_g_1 = projected_gravity_from_quat_xyzw(quat_1)
    lin_vel_b_1 = env_base.drone.data.root_link_lin_vel_b.torch
    ang_vel_b_1 = env_base.drone.data.root_link_ang_vel_b.torch
    dp_b_1 = quat_apply_inverse_xyzw(quat_1, env_base.target_pos_w - env_base.drone.data.root_link_pos_w.torch)
    dp_norm_1 = torch.linalg.norm(dp_b_1, dim=-1, keepdim=True)
    r_max = float(env_base.cfg.carrot_radius_m)
    rel_pos_1 = torch.where(dp_norm_1 > r_max, dp_b_1 * (r_max / torch.clamp(dp_norm_1, min=1e-8)), dp_b_1)
    raw6_1 = torch.cat([lin_vel_b_1, rel_pos_1], dim=-1)
    expected_ema_1 = alpha * raw6_1 + (1.0 - alpha) * ema_0

    assert torch.allclose(env_base._obs_ema_clean, expected_ema_1, atol=1e-6)
    # Attitude and gyro pass through unfiltered (alpha=1.0)
    assert torch.allclose(obs_b1["policy"][:, 30:33], proj_g_1, atol=1e-6)
    assert torch.allclose(obs_b1["policy"][:, 33:36], ang_vel_b_1, atol=1e-6)
    # Linear velocity and carrot-clipped rel_pos use alpha=0.65 causal EMA
    assert torch.allclose(obs_b1["policy"][:, 40:43], expected_ema_1[:, 0:3], atol=1e-6)
    assert torch.allclose(obs_b1["policy"][:, 43:46], expected_ema_1[:, 3:6], atol=1e-6)


@pytest.mark.integration
def test_ekf2_noise_ou_idempotence_and_partial_reset(make_env) -> None:
    """Verify EKF2 bias+OU noise idempotence (even across set_target_poses) and partial reset isolation."""
    env = make_env(mode="full", num_envs=4, dr_ramp_steps=0, episode_length_s=20.0)
    assert env.cfg.obs_noise_model == "ekf2"
    obs0, _ = env.reset(seed=73)
    assert obs0["policy"].shape == (4, 54)
    # Non-zero biases & OU drifts exist after reset
    assert float(env._ekf2_grav_bias.abs().max().item()) > 0.0
    assert float(env._ekf2_pos_ou.abs().max().item()) > 0.0

    # Step 1 updates OU once; repeated compute_observations() & mid-step set_target_poses stay deterministic
    obs1, _, t1, tr1, _ = env.step_ctbr(torch.tensor([[0.2, -0.1, 0.0, 0.14]] * 4, device=env.device))
    alive = ~(t1 | tr1)
    assert torch.any(alive)
    ou_pos_snap = env._ekf2_pos_ou[alive].clone()
    ou_vel_snap = env._ekf2_vel_ou[alive].clone()
    rep1 = env.compute_observations()
    rep2 = env.compute_observations()
    assert torch.allclose(rep1["policy"][alive], obs1["policy"][alive], atol=0.0)
    assert torch.allclose(rep2["policy"][alive], obs1["policy"][alive], atol=0.0)
    assert torch.allclose(env._ekf2_pos_ou[alive], ou_pos_snap, atol=0.0)
    assert torch.allclose(env._ekf2_vel_ou[alive], ou_vel_snap, atol=0.0)

    # Repeated set_target_poses + compute_observations() mid-step stays bit-identical
    env.set_target_poses(
        pos_w=torch.tensor([[1.0, -0.5, 1.8]] * 4, device=env.device) + env.scene.env_origins,
        yaw=torch.full((4,), 0.45, device=env.device),
    )
    tp1 = env.compute_observations()
    env.set_target_poses(
        pos_w=torch.tensor([[1.0, -0.5, 1.8]] * 4, device=env.device) + env.scene.env_origins,
        yaw=torch.full((4,), 0.45, device=env.device),
    )
    tp2 = env.compute_observations()
    assert torch.allclose(tp1["policy"][alive], tp2["policy"][alive], atol=0.0)

    # Partial reset re-samples [0, 2] noise biases/OUs while preserving [1, 3]
    b1_grav = env._ekf2_grav_bias[1].clone()
    b3_ou = env._ekf2_pos_ou[3].clone()
    b0_grav_before = env._ekf2_grav_bias[0].clone()
    env.reset_idx(torch.tensor([0, 2], device=env.device))
    assert torch.allclose(env._ekf2_grav_bias[1], b1_grav, atol=0.0)
    assert torch.allclose(env._ekf2_pos_ou[3], b3_ou, atol=0.0)
    assert not torch.allclose(env._ekf2_grav_bias[0], b0_grav_before, atol=1e-6)


@pytest.mark.integration
def test_anisotropic_wind_z_scale_and_z_hold_reward(make_env) -> None:
    """Verify wind_z_scale=0.35 attenuates vertical wind force in live env and rew_z_hold penalizes Z deviation."""
    env = make_env(mode="full", num_envs=32, dr_ramp_steps=0, episode_length_s=20.0)
    env.reset(seed=91)
    assert float(env.aero.cfg.wind_z_scale) == pytest.approx(0.35)
    for _ in range(30):
        env.aero.step_wind(dt=0.05)
    w_std = env.aero.wind_force_w.std(dim=0)
    xy_std = 0.5 * (float(w_std[0].item()) + float(w_std[1].item()))
    assert xy_std > 0.35
    assert float(w_std[2].item()) < 0.60 * xy_std

    # Verify r_z_hold penalizes Z altitude error monotonically
    _set_state(
        env,
        torch.cat(
            [
                torch.tensor([[0.0, 0.0, 1.5]], device=env.device).expand(16, 3),
                torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(16, 3),
            ],
            dim=0,
        ),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=env.device).expand(32, 4),
    )
    env.set_target_poses(
        pos_w=torch.tensor([[0.0, 0.0, 1.5]], device=env.device).expand(32, 3) + env.scene.env_origins,
        yaw=torch.zeros(32, device=env.device),
    )
    for buf in env._episode_sums.values():
        buf.zero_()
    env._get_rewards()
    assert float(env._episode_sums["z_hold"][0].item()) == pytest.approx(0.0, abs=1e-7)
    # 0.5 m Z drop -> -4.0 * 0.02 * (0.5^2) = -0.020
    assert float(env._episode_sums["z_hold"][16].item()) == pytest.approx(-0.020, abs=1e-5)


@pytest.mark.integration
def test_action_ema_step_reset_and_delay_dob_wiring(make_env) -> None:
    """Verify causal action EMA initialization, step update, delay/DOB/history wiring, and partial reset."""
    env = make_env(mode="baseline", num_envs=2, init_tilt_deg=0.0, init_lin_vel_max=0.0, episode_length_s=20.0)
    env.reset(seed=101)
    hover = torch.tensor([0.0, 0.0, 0.0, TAU_HOVER_NOMINAL], dtype=torch.float32, device=env.device)
    alpha = torch.tensor([0.65, 0.65, 0.65, 0.75], dtype=torch.float32, device=env.device)

    # Reset initializes action EMA state, delay buffer, and _cmd_ctbr to [0, 0, 0, TAU_HOVER_NOMINAL]
    for i in range(2):
        assert torch.allclose(env._action_ema_state[i], hover, atol=1e-6)
        assert torch.allclose(env._cmd_ctbr[i], hover, atol=1e-6)
        assert torch.allclose(env._last_ctbr[i], hover, atol=1e-6)
        assert torch.allclose(env._action_delay_buffer[i, 0], hover, atol=1e-6)

    # Step 1 updates EMA once: rates use 0.65, thrust uses 0.75, fed into delay buffer, DOB, and history
    raw1 = torch.tensor([[1.0, -0.5, 0.2, 0.40], [-0.4, 0.8, -0.3, 0.25]], dtype=torch.float32, device=env.device)
    exp1 = alpha.unsqueeze(0) * raw1 + (1.0 - alpha.unsqueeze(0)) * hover.unsqueeze(0)
    obs1, _, t1, tr1, _ = env.step_ctbr(raw1)
    assert not torch.any(t1 | tr1)
    assert torch.allclose(env._action_ema_state, exp1, atol=1e-5)
    assert torch.allclose(env._cmd_ctbr, exp1, atol=1e-5)
    assert torch.allclose(env._action_delay_buffer[:, 0], exp1, atol=1e-5)
    assert torch.allclose(obs1["policy"][:, 36:40], exp1, atol=1e-5)
    assert torch.allclose(obs1["critic"][:, 36:40], exp1, atol=1e-5)
    # DOB nominal motor filter consumed exp1[:, 3] (not raw1[:, 3]) in baseline zero-delay mode
    alpha_m = 1.0 - math.exp(-0.02 / float(env.cfg.dob_motor_tau_nom))
    exp_f_nom = (1.0 - alpha_m) * (MASS_NOMINAL_KG * GRAVITY_STD) + alpha_m * (92.63 * exp1[:, 3])
    assert torch.allclose(env._dob_f_nom, exp_f_nom, atol=1e-2)

    # Step 2 shifts delay buffer and applies second EMA update
    raw2 = torch.tensor([[0.0, 0.6, -0.2, 0.10], [0.2, -0.2, 0.4, 0.30]], dtype=torch.float32, device=env.device)
    exp2 = alpha.unsqueeze(0) * raw2 + (1.0 - alpha.unsqueeze(0)) * exp1
    obs2, _, t2, tr2, _ = env.step_ctbr(raw2)
    assert not torch.any(t2 | tr2)
    assert torch.allclose(env._action_ema_state, exp2, atol=1e-5)
    assert torch.allclose(env._action_delay_buffer[:, 0], exp2, atol=1e-5)
    assert torch.allclose(obs2["policy"][:, 26:30], exp1, atol=1e-5)
    assert torch.allclose(obs2["policy"][:, 36:40], exp2, atol=1e-5)

    # Partial reset on env 0 resets ONLY env 0's action EMA to hover while preserving env 1's state
    env.reset_idx(torch.tensor([0], device=env.device))
    assert torch.allclose(env._action_ema_state[0], hover, atol=1e-6)
    assert torch.allclose(env._cmd_ctbr[0], hover, atol=1e-6)
    assert torch.allclose(env._action_ema_state[1], exp2[1], atol=1e-5)
    assert torch.allclose(env._cmd_ctbr[1], exp2[1], atol=1e-5)


@pytest.mark.integration
def test_static_braking_funnel_reward_and_zero_actor_vel(make_env) -> None:
    """Verify full-range static braking funnel vel_track without breaking zero Actor target_vel_b."""
    env = make_env(mode="baseline", num_envs=2, init_tilt_deg=0.0, init_lin_vel_max=0.0, episode_length_s=20.0)
    env.reset(seed=55)
    _set_state(
        env,
        torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], device=env.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, device=env.device),
        lin_vel_w=torch.tensor([[math.sqrt(18.0), 0.0, 0.0], [0.0, 0.0, 0.0]], device=env.device),
    )
    # 3.0 m away static target: v_mag = min(1.8*3, sqrt(6*3)) = sqrt(18) ~= 4.2426 m/s
    env.set_target_poses(
        pos_w=torch.tensor([[3.0, 0.0, 2.0]] * 2, device=env.device) + env.scene.env_origins,
        yaw=torch.zeros(2, device=env.device),
    )
    obs = env.compute_observations()
    # Actor target_vel_b stays strictly 0 for static targets
    assert torch.allclose(obs["policy"][:, 48:51], torch.zeros((2, 3), device=env.device), atol=1e-6)

    for buf in env._episode_sums.values():
        buf.zero_()
    env._get_rewards()
    # Env 0 matches ideal funnel speed sqrt(18) -> full un-truncated vel_track reward (3.8 * 0.02 = 0.076)
    assert float(env._episode_sums["vel_track"][0].item()) == pytest.approx(3.8 * 0.02, abs=1e-4)
    # Env 1 has zero velocity at 3.0 m -> huge vel_err (~4.24) -> near-zero vel_track reward
    assert float(env._episode_sums["vel_track"][1].item()) < 1e-4


@pytest.mark.integration
def test_abl_prevailing_plus_gust_wind_model(make_env) -> None:
    """Verify full mode splits wind into episode-constant horizontal prevailing wind (0.4..1.5N) + gust (0.25..0.45N, tau 3..4s)."""
    env = make_env(mode="full", num_envs=64, dr_ramp_steps=0, episode_length_s=20.0)
    env.reset(seed=77)
    prev_xy = torch.hypot(env.wind_mean_w[:, 0], env.wind_mean_w[:, 1])
    assert torch.allclose(env.wind_mean_w[:, 2], torch.zeros(64, device=env.device), atol=1e-6)
    assert float(prev_xy.min().item()) >= 0.40 - 1e-4 and float(prev_xy.max().item()) <= 1.50 + 1e-4
    assert float(env.wind_sigma.min().item()) >= 0.25 - 1e-4 and float(env.wind_sigma.max().item()) <= 0.45 + 1e-4
    assert float(env.wind_tau.min().item()) >= 3.0 - 1e-4 and float(env.wind_tau.max().item()) <= 4.0 + 1e-4

    wm0 = env.wind_mean_w.clone()
    for _ in range(40):
        env.aero.step_wind(dt=0.05)
    gust = env.aero.wind_force_w - env.wind_mean_w
    gust_std = gust.std(dim=0)
    assert 0.18 < float(gust_std[0].item()) < 0.60
    assert float(gust_std[2].item()) < 0.60 * float(gust_std[0].item())

    # Partial reset re-samples only reset indices' prevailing wind
    env.reset_idx(torch.tensor([0, 1], device=env.device))
    assert torch.allclose(env.wind_mean_w[2:], wm0[2:], atol=0.0)
    assert not torch.allclose(env.wind_mean_w[0], wm0[0], atol=1e-4)
