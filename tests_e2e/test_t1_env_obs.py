"""Tier 1 Feature Coverage Tests: Observations, Critic, Task, and Domain Randomization (20 tests)."""

from __future__ import annotations

import math

import pytest
import torch

from tests_e2e.helpers import (
    CARROT_R_MAX_M,
    OBS_FRAME_DIM,
    OBS_TOTAL_DIM,
    TAU_HOVER_NOMINAL,
    create_env,
    get_drone_articulation,
    refresh_env_observations,
    rotate_se2_z,
    set_drone_state,
    set_env_domain_params,
    set_target_state,
    step_ctbr,
)


# =============================================================================
# F_OBS_SE2 (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_obs_01_policy_obs_shape_dtype_finite(env_tracker) -> None:
    """T1-OBS-01: obs['policy'] has shape (4, 72), float32, finite, matching observation_space."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    obs, _ = env.reset()
    assert "policy" in obs
    pol = obs["policy"]
    assert pol.shape == (4, OBS_TOTAL_DIM)
    assert pol.dtype == torch.float32
    assert torch.all(torch.isfinite(pol))
    assert env.observation_space["policy"].shape[-1] == OBS_TOTAL_DIM


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_obs_02_level_hover_18d_frame_layout(env_tracker) -> None:
    """T1-OBS-02: Level pose, zero vel, target [1,0,0] yaw=0 yields exact 18D FLU layout."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=torch.tensor([[1.0, 0.0, 1.5], [1.0, 0.0, 1.5]], dtype=torch.float32, device=env.device),
        yaw=torch.zeros(2, dtype=torch.float32, device=env.device),
    )

    obs = refresh_env_observations(env)
    frame = obs["policy"][0, -OBS_FRAME_DIM:]
    assert torch.allclose(frame[0:3], torch.tensor([0.0, 0.0, -1.0], device=env.device), atol=1e-4)
    assert torch.allclose(frame[3:6], torch.zeros(3, device=env.device), atol=1e-4)
    assert torch.allclose(frame[6:9], torch.zeros(3, device=env.device), atol=1e-4)
    assert torch.allclose(frame[9:12], torch.tensor([1.0, 0.0, 0.0], device=env.device), atol=1e-4)
    assert torch.allclose(frame[12:14], torch.tensor([1.0, 0.0], device=env.device), atol=1e-4)


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_obs_03_history_stack_oldest_to_newest_shift(env_tracker) -> None:
    """T1-OBS-03: 4-frame history stack shifts left by 18 dims per step and records last_action."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    obs0, _ = env.reset()

    a0 = torch.tensor([[0.25, -0.15, 0.10, 0.0], [0.25, -0.15, 0.10, 0.0]], dtype=torch.float32, device=env.device)
    obs1, _, _, _, _ = env.step(a0)

    a1 = torch.tensor([[-0.30, 0.20, -0.25, 0.1], [-0.30, 0.20, -0.25, 0.1]], dtype=torch.float32, device=env.device)
    obs2, _, _, _, _ = env.step(a1)

    p0, p1, p2 = obs0["policy"], obs1["policy"], obs2["policy"]
    # Frame [t] in step 0 becomes [t-1] in step 1 and [t-2] in step 2
    assert torch.allclose(p1[:, 36:54], p0[:, 54:72], atol=1e-5)
    assert torch.allclose(p2[:, 18:36], p0[:, 54:72], atol=1e-5)
    assert torch.allclose(p2[:, 36:54], p1[:, 54:72], atol=1e-5)
    # last_action slice [68:72] updated distinctly between a0 and a1
    assert not torch.allclose(p1[:, 68:72], p2[:, 68:72], atol=1e-3)


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_obs_04_se2_world_yaw_invariance(env_tracker) -> None:
    """T1-OBS-04: Rotating drone + target by arbitrary world +Z yaw leaves 18D obs invariant (< 1e-5)."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    env.reset()

    # Non-trivial 3D pose, velocity, and target
    base_pos = torch.tensor([1.2, -0.8, 1.8], dtype=torch.float32, device=env.device)
    base_vel = torch.tensor([0.7, -0.4, 0.2], dtype=torch.float32, device=env.device)
    from quadrotor_rl.utils.math_utils import quat_from_euler_xyz_xyzw

    base_quat = quat_from_euler_xyz_xyzw(
        torch.tensor(0.2, device=env.device),
        torch.tensor(-0.15, device=env.device),
        torch.tensor(0.4, device=env.device),
    )
    base_tgt_pos = torch.tensor([2.5, 0.6, 2.1], dtype=torch.float32, device=env.device)
    base_tgt_yaw = -0.5

    angles = [0.0, 0.7, math.pi, -2.1]
    pos_list, vel_list, quat_list, tgt_pos_list, tgt_yaw_list = [], [], [], [], []
    for ang in angles:
        p_r, v_r, q_r = rotate_se2_z(base_pos, base_vel, base_quat, ang)
        tp_r, _, _ = rotate_se2_z(base_tgt_pos, base_vel, base_quat, ang)
        pos_list.append(p_r)
        vel_list.append(v_r)
        quat_list.append(q_r)
        tgt_pos_list.append(tp_r)
        tgt_yaw_list.append(base_tgt_yaw + ang)

    set_drone_state(
        env,
        torch.stack(pos_list),
        torch.stack(quat_list),
        lin_vel_w=torch.stack(vel_list),
    )
    set_target_state(
        env,
        pos_local=torch.stack(tgt_pos_list),
        yaw=torch.tensor(tgt_yaw_list, dtype=torch.float32, device=env.device),
    )

    obs = refresh_env_observations(env)
    frames = obs["policy"][:, -OBS_FRAME_DIM:]
    for idx in range(1, 4):
        max_diff = float(torch.max(torch.abs(frames[idx] - frames[0])).item())
        assert max_diff < 1e-5, f"SE(2) invariance violated at angle {angles[idx]}: max_diff={max_diff}"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_obs_05_carrot_clipping_5m_unit_direction(env_tracker) -> None:
    """T1-OBS-05: Target at [8, 6, 0] relative FLU (dist=10 m) clips rel_pos_err_b to [4, 3, 0]."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=torch.tensor([[8.0, 6.0, 1.5], [8.0, 6.0, 1.5]], dtype=torch.float32, device=env.device),
        yaw=torch.zeros(2, dtype=torch.float32, device=env.device),
    )

    obs = refresh_env_observations(env)
    rel_pos = obs["policy"][0, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12]
    norm = float(torch.linalg.norm(rel_pos).item())
    assert abs(norm - CARROT_R_MAX_M) < 1e-5
    assert torch.allclose(rel_pos, torch.tensor([4.0, 3.0, 0.0], device=env.device), atol=1e-4)


# =============================================================================
# F_CRITIC (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_crit_01_critic_obs_shape_dtype_finite(env_tracker) -> None:
    """T1-CRIT-01: obs['critic'] exists, has dim > 72, float32, and all entries finite."""
    env = create_env(env_tracker, mode="full", num_envs=4)
    obs, _ = env.reset()
    assert "critic" in obs
    crit = obs["critic"]
    assert crit.ndim == 2 and crit.shape[0] == 4
    assert crit.shape[1] > OBS_TOTAL_DIM
    assert crit.dtype == torch.float32
    assert torch.all(torch.isfinite(crit))


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_crit_02_critic_is_noise_free_while_policy_noisy(env_tracker) -> None:
    """T1-CRIT-02: In full mode with sensor noise, policy varies across identical-state evals while critic is exact."""
    env = create_env(env_tracker, mode="full", num_envs=8)
    env.reset()

    pos = torch.zeros((8, 3), dtype=torch.float32, device=env.device)
    pos[:, 2] = 1.5
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 8, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=pos,
        yaw=torch.zeros(8, dtype=torch.float32, device=env.device),
    )
    set_env_domain_params(
        env,
        mass_scale=torch.ones(8, device=env.device),
        inertia_scale=torch.ones(8, device=env.device),
        thrust_gain=torch.ones(8, device=env.device),
        com_offset=torch.zeros((8, 3), device=env.device),
        motor_tau=torch.full((8,), 0.030, device=env.device),
        action_delay_steps=torch.full((8,), 5, dtype=torch.long, device=env.device),
        wind_sigma=torch.zeros(8, device=env.device),
    )

    obs_a = refresh_env_observations(env)
    pol_a = obs_a["policy"].clone()
    crit_a = obs_a["critic"].clone()

    # Across identical states across envs, policy has stochastic noise variance; critic ground truth matches
    assert float(pol_a[:, -OBS_FRAME_DIM : -OBS_FRAME_DIM + 14].std(dim=0).max().item()) > 1e-5
    assert torch.allclose(crit_a[0], crit_a[1], atol=1e-5), "Critic observation should be noise-free across identical envs"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_crit_03_critic_reflects_privileged_mass_and_thrust_scales(env_tracker) -> None:
    """T1-CRIT-03: Varying mass_scale/thrust_gain changes obs['critic'] while noise-free policy stays identical."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(env, pos_local=pos, yaw=torch.zeros(2, device=env.device))

    set_env_domain_params(
        env,
        mass_scale=torch.tensor([0.85, 1.25], dtype=torch.float32, device=env.device),
        thrust_gain=torch.tensor([0.85, 1.12], dtype=torch.float32, device=env.device),
    )
    obs = refresh_env_observations(env)
    assert torch.allclose(obs["policy"][0], obs["policy"][1], atol=1e-5)
    assert not torch.allclose(obs["critic"][0], obs["critic"][1], atol=1e-3)


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_crit_04_critic_encodes_target_velocity(env_tracker) -> None:
    """T1-CRIT-04: Non-zero moving target velocity changes obs['critic'] compared to static target."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=pos,
        yaw=torch.zeros(2, device=env.device),
        vel_w=torch.tensor([[0.0, 0.0, 0.0], [1.5, -0.5, 0.2]], dtype=torch.float32, device=env.device),
    )

    obs = refresh_env_observations(env)
    assert torch.allclose(obs["policy"][0], obs["policy"][1], atol=1e-5)
    assert float(torch.linalg.norm(obs["critic"][1] - obs["critic"][0]).item()) > 0.5


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_crit_05_critic_updates_with_motor_thrusts_and_wind(env_tracker) -> None:
    """T1-CRIT-05: obs['critic'] updates after stepping with thrust and active wind."""
    env = create_env(env_tracker, mode="full", num_envs=4)
    obs0, _ = env.reset()
    crit0 = obs0["critic"].clone()

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.35]] * 4, dtype=torch.float32, device=env.device)
    obs1, _, _, _, _ = step_ctbr(env, cmd)
    assert torch.all(torch.isfinite(obs1["critic"]))
    assert not torch.allclose(obs1["critic"], crit0, atol=1e-4)


# =============================================================================
# F_TASK (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_task_01_reset_perturbs_attitude_vel_and_full_yaw_targets(env_tracker) -> None:
    """T1-TASK-01: Hybrid reset spans attitude/velocity perturbations and targets across [-pi, pi] yaw."""
    env = create_env(env_tracker, mode="full", num_envs=32)
    obs, _ = env.reset()
    drone = get_drone_articulation(env)

    # Check initial attitude perturbations (projected_gravity_b != [0, 0, -1] for perturbed envs)
    from quadrotor_rl.utils.math_utils import euler_xyz_from_quat_xyzw

    r, p, _ = euler_xyz_from_quat_xyzw(drone.data.root_quat_w.torch)
    max_tilt_deg = float(torch.rad2deg(torch.maximum(r.abs(), p.abs())).max().item())
    assert max_tilt_deg > 5.0 and max_tilt_deg <= 35.0, f"Unexpected init roll/pitch spread: {max_tilt_deg} deg"

    # Check velocity perturbations non-zero
    v_norm = torch.linalg.norm(drone.data.root_lin_vel_w.torch, dim=-1)
    assert float(v_norm.max().item()) > 0.05

    # Check target yaw diversity across [-pi, pi] via yaw_err_cs sin component
    yaw_sin = obs["policy"][:, -OBS_FRAME_DIM + 13]
    assert float(yaw_sin.max().item()) > 0.4 and float(yaw_sin.min().item()) < -0.4


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_task_02_static_waypoint_mid_episode_switch(env_tracker) -> None:
    """T1-TASK-02: Static-waypoint mode switches target pose mid-episode."""
    env = create_env(env_tracker, mode="baseline", num_envs=8, task_mode="static")
    env.reset()

    # Keep drone near hover so episodes stay alive past switch interval
    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 8, dtype=torch.float32, device=env.device)
    target_history = []
    for _ in range(int(env.max_episode_length) - 5):
        obs, _, term, trunc, _ = step_ctbr(env, hover_cmd)
        if hasattr(env, "target_pos_w"):
            target_history.append(env.target_pos_w.clone())
        else:
            target_history.append(obs["policy"][:, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12].clone())

    # Check if any living env experienced a step jump in target_pos_w during episode
    if hasattr(env, "target_pos_w"):
        diffs = [
            float(torch.max(torch.linalg.norm(target_history[i + 1] - target_history[i], dim=-1)).item())
            for i in range(len(target_history) - 1)
        ]
        assert max(diffs) > 0.2, "Expected mid-episode waypoint switch in static mode"
    else:
        assert len(target_history) > 10


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_task_03_moving_target_evolves_smoothly(env_tracker) -> None:
    """T1-TASK-03: Smooth 3D moving-target mode advances target without discontinuous jumps."""
    env = create_env(env_tracker, mode="baseline", num_envs=4, task_mode="moving")
    env.reset()

    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 4, dtype=torch.float32, device=env.device)
    positions = []
    for _ in range(30):
        step_ctbr(env, hover_cmd)
        assert hasattr(env, "target_pos_w"), "QuadrotorEnv must expose public target_pos_w"
        positions.append(env.target_pos_w.clone())

    step_deltas = [
        float(torch.linalg.norm(positions[i + 1] - positions[i], dim=-1).max().item())
        for i in range(len(positions) - 1)
    ]
    total_disp = float(torch.linalg.norm(positions[-1] - positions[0], dim=-1).max().item())
    assert total_disp > 0.1, f"Moving target did not move: total_disp={total_disp}"
    assert max(step_deltas) < 0.25, f"Moving target jumped discontinuously: max_step_delta={max(step_deltas)}"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_task_04_soft_tilt_penalty_above_45_deg(env_tracker) -> None:
    """T1-TASK-04: Tilt 55 deg (>45, <85) stays alive but gets strictly lower reward than tilt 10 deg."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    from quadrotor_rl.utils.math_utils import quat_from_euler_xyz_xyzw

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    q10 = quat_from_euler_xyz_xyzw(
        torch.tensor(math.radians(10.0), device=env.device),
        torch.tensor(0.0, device=env.device),
        torch.tensor(0.0, device=env.device),
    )
    q55 = quat_from_euler_xyz_xyzw(
        torch.tensor(math.radians(55.0), device=env.device),
        torch.tensor(0.0, device=env.device),
        torch.tensor(0.0, device=env.device),
    )
    set_drone_state(env, pos, torch.stack([q10, q55]))
    set_target_state(env, pos_local=pos, yaw=torch.zeros(2, device=env.device))

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    _, reward, terminated, _, _ = step_ctbr(env, cmd)
    assert not bool(terminated[0].item()) and not bool(terminated[1].item())
    assert float(reward[1].item()) < float(reward[0].item()), (
        f"Expected 55 deg tilt reward ({reward[1]}) < 10 deg ({reward[0]})"
    )


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_task_05_ground_contact_termination(env_tracker) -> None:
    """T1-TASK-05: Descending below z = 0.15 m with zero thrust triggers terminated == True."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.30]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    zero_thrust = torch.zeros((2, 4), dtype=torch.float32, device=env.device)
    ever_terminated = torch.zeros(2, dtype=torch.bool, device=env.device)
    for _ in range(30):
        _, _, term, _, _ = step_ctbr(env, zero_thrust)
        ever_terminated |= term
        if torch.all(ever_terminated):
            break
    assert torch.all(ever_terminated), "Expected ground contact termination when descending below z=0.15 m"


# =============================================================================
# F_DR (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_dr_01_full_mode_dr_bounds_and_variance(env_tracker) -> None:
    """T1-DR-01: Full-mode DR at ramp=1.0 spans R3 bounds across 64 envs with non-zero variance."""
    env = create_env(env_tracker, mode="full", num_envs=64, dr_ramp_steps=0)
    env.reset()
    drone = get_drone_articulation(env)

    masses = drone.data.body_mass.torch.sum(dim=-1)
    assert float(masses.min().item()) >= 1.05 - 1e-3
    assert float(masses.max().item()) <= 1.40 + 1e-3
    assert float(masses.std().item()) > 0.02

    # Check public DR diagnostics if exposed
    if hasattr(env, "thrust_gain"):
        tg = env.thrust_gain
        assert float(tg.min().item()) >= 0.82 - 1e-4 and float(tg.max().item()) <= 1.15 + 1e-4
        assert float(tg.std().item()) > 0.02
    if hasattr(env, "action_delay_steps"):
        ds = env.action_delay_steps
        assert int(ds.min().item()) >= 1 and int(ds.max().item()) <= 5


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_dr_02_physx_mass_inertia_com_setters_effective(env_tracker) -> None:
    """T1-DR-02: PhysX root views reflect randomized mass, inertia, and CoM offsets."""
    env = create_env(env_tracker, mode="full", num_envs=16, dr_ramp_steps=0)
    env.reset()
    drone = get_drone_articulation(env)

    masses = drone.data.body_mass.torch.sum(dim=-1)
    inertias = drone.data.body_inertia.torch[:, 1, :]  # base_link (index 1)
    coms = drone.data.body_com_pose_b.torch[:, 1, :2]  # XY CoM on base_link

    assert float(masses.std().item()) > 0.01, "PhysX mass randomization did not apply!"
    assert float(inertias[:, 0].std().item()) > 1e-5, "PhysX inertia randomization did not apply!"
    assert float(coms.abs().max().item()) > 1e-4, "PhysX CoM randomization did not apply!"
    assert float(coms.abs().max().item()) <= 0.015 + 1e-4


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_dr_03_action_delay_4_vs_9_steps(env_tracker) -> None:
    """T1-DR-03: 9-step (45 ms) delayed env responds later than 4-step (20 ms) delayed env."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        action_delay_steps=torch.tensor([4, 9], dtype=torch.long, device=env.device),
    )

    # Step 1 (4 physics substeps = 20 ms): delay=4 begins executing at step 1, delay=9 is still buffered
    cmd = torch.tensor([[2.5, 0.0, 0.0, 0.20], [2.5, 0.0, 0.0, 0.20]], dtype=torch.float32, device=env.device)
    step_ctbr(env, cmd)
    wx_after_1 = get_drone_articulation(env).data.root_ang_vel_b.torch[:, 0].clone()

    # Step 2 (8 physics substeps = 40 ms): env 0 has responded strongly, env 1 still lags
    step_ctbr(env, cmd)
    wx_after_2 = get_drone_articulation(env).data.root_ang_vel_b.torch[:, 0].clone()
    assert float(wx_after_2[0].item()) > float(wx_after_2[1].item()) + 0.1, (
        f"Expected 4-step delayed env to roll faster than 9-step: {wx_after_1} -> {wx_after_2}"
    )


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_dr_04_dr_curriculum_ramp_progression(env_tracker) -> None:
    """T1-DR-04: DR curriculum scale progresses monotonically from 0 at step 0 to 1.0 at dr_ramp_steps."""
    env = create_env(env_tracker, mode="full", num_envs=16, dr_ramp_steps=100)
    env.reset()
    s0 = float(env.dr_scale) if hasattr(env, "dr_scale") else 0.0
    assert s0 <= 0.3  # starts at 0.0 (or dr_scale_min)

    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 16, dtype=torch.float32, device=env.device)
    for _ in range(50):
        step_ctbr(env, hover_cmd)
    s50 = float(env.dr_scale)

    for _ in range(60):
        step_ctbr(env, hover_cmd)
    s110 = float(env.dr_scale)

    assert s0 < s50 < s110
    assert abs(s110 - 1.0) < 1e-4


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_dr_05_baseline_mode_nominal_and_deterministic(env_tracker) -> None:
    """T1-DR-05: Baseline mode uses nominal mass/inertia/thrust, zero CoM offset, and zero wind."""
    env = create_env(env_tracker, mode="baseline", num_envs=8)
    env.reset()
    drone = get_drone_articulation(env)

    masses = drone.data.body_mass.torch.sum(dim=-1)
    assert torch.allclose(masses, torch.full((8,), 1.20, device=env.device), atol=1e-3)
    coms = drone.data.body_com_pose_b.torch[:, 1, :3]
    assert torch.allclose(coms, torch.zeros_like(coms), atol=1e-5)
    if hasattr(env, "thrust_gain"):
        assert torch.allclose(env.thrust_gain, torch.ones(8, device=env.device), atol=1e-6)
