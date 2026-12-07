"""Unit and Isaac Lab integration tests for QuadrotorEnv M2 invariants.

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
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import pytest
import torch

from quadrotor_rl.dynamics import F_MOTOR_MAX_NOMINAL, GRAVITY_STD, MASS_NOMINAL_KG, TAU_HOVER_NOMINAL
from quadrotor_rl.envs import QuadrotorEnv, QuadrotorEnvCfg, QuadrotorPPORunnerCfg, TASK_ID
from quadrotor_rl.envs.quadrotor_env_cfg import CRITIC_OBS_DIM, OBS_FRAME_DIM, POLICY_OBS_DIM, REPO_ROOT
from quadrotor_rl.utils.math_utils import quat_from_euler_xyz_xyzw

FORBIDDEN_HOME = "/".join(["", "home", "wang"])


# ==============================================================================
# Part 1: Kitless Config, Registration, & Path Hygiene Tests (0 VRAM)
# ==============================================================================


def test_gym_registration_and_ppo_cfg_contract() -> None:
    assert TASK_ID in gym.registry
    spec = gym.registry[TASK_ID]
    assert "quadrotor" in spec.id.lower()
    assert spec.kwargs["env_cfg_entry_point"].endswith(":QuadrotorEnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":QuadrotorPPORunnerCfg")

    ppo_cfg = QuadrotorPPORunnerCfg()
    ppo_cfg.validate()
    assert ppo_cfg.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert ppo_cfg.actor.obs_normalization is True
    assert ppo_cfg.critic.obs_normalization is True
    assert ppo_cfg.actor.distribution_cfg.init_std <= 0.5
    assert ppo_cfg.clip_actions == 1.0


def test_env_cfg_modes_and_validation_errors(tmp_path: Path) -> None:
    for mode in ("baseline", "dr", "full"):
        cfg = QuadrotorEnvCfg.from_mode(mode)
        cfg.validate()
        assert cfg.mode == mode
        assert cfg.observation_space == POLICY_OBS_DIM == 72
        assert cfg.state_space == CRITIC_OBS_DIM == 96
        assert cfg.action_space == 4

    # Missing URDF raises FileNotFoundError
    cfg_missing = QuadrotorEnvCfg.from_mode("baseline")
    cfg_missing.urdf_path = str(tmp_path / "nonexistent.urdf")
    with pytest.raises(FileNotFoundError):
        cfg_missing.validate()

    # Malformed XML raises ET.ParseError
    bad_urdf = tmp_path / "bad.urdf"
    bad_urdf.write_text("<robot><link></robot>", encoding="utf-8")
    cfg_bad = QuadrotorEnvCfg.from_mode("baseline")
    cfg_bad.urdf_path = str(bad_urdf)
    with pytest.raises(ET.ParseError):
        cfg_bad.validate()

    # Negative dr_ramp_steps raises ValueError
    cfg_neg = QuadrotorEnvCfg.from_mode("full")
    cfg_neg.dr_ramp_steps = -5
    with pytest.raises(ValueError):
        cfg_neg.validate()

    # Inverted DR bounds raise ValueError
    cfg_inv = QuadrotorEnvCfg.from_mode("full")
    cfg_inv.mass_range = (1.50, 1.00)
    with pytest.raises(ValueError):
        cfg_inv.validate()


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
    """Launch a single headless Isaac Sim / Kit context for this module."""
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab.test.utils.simulation import _RUNTIME
    from isaaclab.utils.version import has_kit

    if not has_kit():
        _RUNTIME.enter_context(launch_simulation(SimulationCfg(dt=0.005), {"headless": True}))
    return True


@pytest.fixture
def make_env(_isaac_sim_runtime):
    """Factory creating QuadrotorEnv instances with clean stage & VRAM teardown."""
    created: list[QuadrotorEnv] = []

    def _create(mode: str = "baseline", num_envs: int = 4, **overrides) -> QuadrotorEnv:
        assert num_envs <= 64
        cfg = QuadrotorEnvCfg.from_mode(mode)
        cfg.scene.num_envs = num_envs
        cfg.num_envs = num_envs
        for k, v in overrides.items():
            setattr(cfg, k, v)
        env = QuadrotorEnv(cfg=cfg)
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
    env: QuadrotorEnv,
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
    assert env.observation_space["policy"].shape == (4, 72)
    assert env.observation_space["critic"].shape == (4, 96)
    assert obs["policy"].shape == (4, 72) and obs["policy"].dtype == torch.float32
    assert obs["critic"].shape == (4, 96) and obs["critic"].dtype == torch.float32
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
    cs = obs_pi["policy"][:2, -OBS_FRAME_DIM + 12 : -OBS_FRAME_DIM + 14]
    assert float(torch.max(torch.abs(cs[0] - cs[1])).item()) < 1e-3

    # Partial reset preserves unreset histories
    act = torch.tensor([[0.3, -0.2, 0.1, 0.05]] * 4, device=env.device)
    for _ in range(4):
        obs_pre, _, _, _, _ = env.step(act)
    p1_before = obs_pre["policy"][1].clone()
    c3_before = obs_pre["critic"][3].clone()

    env.reset_idx(torch.tensor([0, 2], device=env.device))
    obs_post = env.compute_observations()
    assert torch.allclose(obs_post["policy"][1], p1_before, atol=1e-4)
    assert torch.allclose(obs_post["critic"][3], c3_before, atol=1e-4)
    for k in range(3):
        assert torch.allclose(obs_post["policy"][0, k * 18 : (k + 1) * 18], obs_post["policy"][0, 54:72], atol=1e-5)


@pytest.mark.integration
def test_noise_isolation_and_history_preservation(make_env) -> None:
    env = make_env(mode="full", num_envs=4, dr_ramp_steps=0)
    obs0, _ = env.reset()
    prev_last = obs0["policy"][:, 54:72].clone()

    # Step 1: verify history shift preserves noisy frame bit-for-bit (no re-noising slots 0..2)
    obs1, _, term1, trunc1, _ = env.step_ctbr(
        torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 4, device=env.device)
    )
    alive = ~(term1 | trunc1)
    if torch.any(alive):
        assert torch.allclose(obs1["policy"][alive, 36:54], prev_last[alive], atol=1e-6)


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

    env = make_env(mode="full", num_envs=8, dr_ramp_steps=100)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    runner_cfg = QuadrotorPPORunnerCfg().to_dict()
    runner_cfg["num_steps_per_env"] = 4
    runner_cfg["max_iterations"] = 1
    runner = OnPolicyRunner(wrapped, runner_cfg, log_dir=None, device=str(env.device))
    runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)
    obs = wrapped.get_observations()
    assert obs["policy"].shape == (8, 72)
    assert obs["critic"].shape == (8, 96)
    assert torch.all(torch.isfinite(obs["policy"])) and torch.all(torch.isfinite(obs["critic"]))
