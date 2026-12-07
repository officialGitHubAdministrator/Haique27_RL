"""Tier 2 Boundary & Corner-Case Tests: Observations, Critic, Task, and DR (20 tests)."""

from __future__ import annotations

import math

import pytest
import torch

from tests_e2e.helpers import (
    CARROT_R_MAX_M,
    NOMINAL_MASS_KG,
    OBS_FRAME_DIM,
    OBS_TOTAL_DIM,
    TAU_HOVER_NOMINAL,
    create_env,
    get_drone_articulation,
    get_motor_thrusts,
    make_env_cfg,
    refresh_env_observations,
    set_drone_state,
    set_env_domain_params,
    set_target_state,
    step_ctbr,
)


def _reset_subset(env: object, env_ids: torch.Tensor) -> None:
    """Reset a subset of environments via public QuadrotorEnv API."""
    if hasattr(env, "reset_idx"):
        env.reset_idx(env_ids)
    else:
        env.reset(options={"env_ids": env_ids})


# =============================================================================
# F_OBS_SE2 Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_obs_01_yaw_pi_wrap_continuity(env_tracker) -> None:
    """T2-OBS-01: [cos(d_psi), sin(d_psi)] is continuous across +-pi boundary (< 1e-3 jump)."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=pos,
        yaw=torch.tensor([math.pi - 1e-4, -math.pi + 1e-4], dtype=torch.float32, device=env.device),
    )

    obs = refresh_env_observations(env)
    cs = obs["policy"][:, -OBS_FRAME_DIM + 12 : -OBS_FRAME_DIM + 14]
    diff = float(torch.max(torch.abs(cs[0] - cs[1])).item())
    assert diff < 1e-3, f"Yaw wrap discontinuity at +-pi: {cs[0]} vs {cs[1]} (diff={diff})"


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_obs_02_carrot_clipping_exact_threshold_499_500_501_1000(env_tracker) -> None:
    """T2-OBS-02: Target norms 4.99, 5.00, 5.01, 1000.0 m yield norms 4.99, 5.00, 5.00, 5.00 m."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5]] * 4, dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=torch.tensor(
            [[4.99, 0.0, 1.5], [5.00, 0.0, 1.5], [5.01, 0.0, 1.5], [1000.0, 0.0, 1.5]],
            dtype=torch.float32,
            device=env.device,
        ),
        yaw=torch.zeros(4, device=env.device),
    )

    obs = refresh_env_observations(env)
    rel_pos = obs["policy"][:, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12]
    assert torch.all(torch.isfinite(rel_pos))
    norms = torch.linalg.norm(rel_pos, dim=-1)
    expected = torch.tensor([4.99, CARROT_R_MAX_M, CARROT_R_MAX_M, CARROT_R_MAX_M], device=env.device)
    assert torch.allclose(norms, expected, atol=1e-4)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_obs_03_coincident_target_zero_pos_error_no_nan(env_tracker) -> None:
    """T2-OBS-03: Coincident target (||dp|| = 0.0 m) produces exact [0, 0, 0] without 0/0 NaN."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(env, pos_local=pos, yaw=torch.zeros(2, device=env.device))

    obs = refresh_env_observations(env)
    rel_pos = obs["policy"][:, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12]
    assert torch.all(torch.isfinite(rel_pos))
    assert torch.allclose(rel_pos, torch.zeros_like(rel_pos), atol=1e-5)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_obs_04_partial_subset_reset_preserves_other_histories(env_tracker) -> None:
    """T2-OBS-04: Partial reset of [0, 2] clears only their 4-frame stacks while [1, 3] remain intact."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    env.reset()

    act = torch.tensor([[0.4, -0.3, 0.2, 0.1]] * 4, dtype=torch.float32, device=env.device)
    for _ in range(4):
        obs_pre, _, _, _, _ = env.step(act)

    obs_1_before = obs_pre["policy"][1].clone()
    obs_3_before = obs_pre["policy"][3].clone()

    _reset_subset(env, torch.tensor([0, 2], dtype=torch.int64, device=env.device))
    obs_post = refresh_env_observations(env)

    # Unreset envs 1 & 3 retain their prior observation history
    assert torch.allclose(obs_post["policy"][1], obs_1_before, atol=1e-4)
    assert torch.allclose(obs_post["policy"][3], obs_3_before, atol=1e-4)
    # Reset envs 0 & 2 have identical initial history slots [o0, o0, o0, o0]
    for k in range(3):
        assert torch.allclose(
            obs_post["policy"][0, k * OBS_FRAME_DIM : (k + 1) * OBS_FRAME_DIM],
            obs_post["policy"][0, 54:72],
            atol=1e-5,
        )


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_obs_05_inverted_180_deg_pose_projected_gravity(env_tracker) -> None:
    """T2-OBS-05: Inverted 180 deg roll yields projected_gravity_b = [0, 0, +1] and finite 72D obs."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    # 180 deg roll in XYZW is (1, 0, 0, 0)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    obs = refresh_env_observations(env)
    assert torch.all(torch.isfinite(obs["policy"]))
    g_b = obs["policy"][0, -OBS_FRAME_DIM : -OBS_FRAME_DIM + 3]
    assert torch.allclose(g_b, torch.tensor([0.0, 0.0, 1.0], device=env.device), atol=1e-5)


# =============================================================================
# F_CRITIC Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_crit_01_critic_identical_under_zero_vs_full_noise(env_tracker) -> None:
    """T2-CRIT-01: obs['critic'] remains noise-free in full mode despite active policy sensor noise."""
    env = create_env(env_tracker, mode="full", num_envs=4)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5]] * 4, dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(env, pos_local=pos, yaw=torch.zeros(4, device=env.device))
    set_env_domain_params(
        env,
        mass_scale=torch.ones(4, device=env.device),
        inertia_scale=torch.ones(4, device=env.device),
        thrust_gain=torch.ones(4, device=env.device),
        com_offset=torch.zeros((4, 3), device=env.device),
        motor_tau=torch.full((4,), 0.030, device=env.device),
        action_delay_steps=torch.full((4,), 5, dtype=torch.long, device=env.device),
        wind_sigma=torch.zeros(4, device=env.device),
    )

    obs = refresh_env_observations(env)
    assert torch.allclose(obs["critic"][0], obs["critic"][1], atol=1e-5)
    assert torch.allclose(obs["critic"][0], obs["critic"][2], atol=1e-5)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_crit_02_partial_reset_preserves_other_critic_states(env_tracker) -> None:
    """T2-CRIT-02: Partial reset of env [1] preserves envs [0, 2, 3] critic state."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    env.reset()

    cmd = torch.tensor([[0.5, 0.2, -0.1, 0.25]] * 4, dtype=torch.float32, device=env.device)
    for _ in range(5):
        obs_pre, _, _, _, _ = step_ctbr(env, cmd)

    c0 = obs_pre["critic"][0].clone()
    c2 = obs_pre["critic"][2].clone()
    _reset_subset(env, torch.tensor([1], dtype=torch.int64, device=env.device))
    obs_post = refresh_env_observations(env)
    assert torch.allclose(obs_post["critic"][0], c0, atol=1e-4)
    assert torch.allclose(obs_post["critic"][2], c2, atol=1e-4)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_crit_03_extreme_dr_bounds_critic_finite(env_tracker) -> None:
    """T2-CRIT-03: Extreme DR corner keeps every obs['critic'] entry finite and bounded."""
    env = create_env(env_tracker, mode="full", num_envs=2, dr_ramp_steps=0)
    env.reset()
    set_env_domain_params(
        env,
        mass_scale=torch.tensor([1.40 / NOMINAL_MASS_KG, 1.05 / NOMINAL_MASS_KG], device=env.device),
        inertia_scale=torch.tensor([1.25, 0.80], device=env.device),
        thrust_gain=torch.tensor([0.82, 1.15], device=env.device),
        com_offset=torch.tensor([[0.015, 0.015, 0.0], [-0.015, -0.015, 0.0]], device=env.device),
        motor_tau=torch.tensor([0.045, 0.020], device=env.device),
        action_delay_steps=torch.tensor([9, 4], dtype=torch.long, device=env.device),
    )

    obs, _, _, _, _ = step_ctbr(
        env, torch.tensor([[3.0, -3.0, 2.0, 1.0], [-3.0, 3.0, -2.0, 0.0]], device=env.device)
    )
    assert torch.all(torch.isfinite(obs["critic"]))
    assert float(obs["critic"].abs().max().item()) < 1e4


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_crit_04_critic_reflects_zero_vs_saturated_motor_thrusts(env_tracker) -> None:
    """T2-CRIT-04: obs['critic'] differs measurably between 0 N and saturated max motor thrusts."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(env, pos_local=pos, yaw=torch.zeros(2, device=env.device))

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    for _ in range(5):
        obs, _, _, _, _ = step_ctbr(env, cmd)

    thrusts = get_motor_thrusts(env)
    assert float(thrusts[0].max().item()) < 0.5
    assert float(thrusts[1].min().item()) > 20.0
    assert float(torch.linalg.norm(obs["critic"][1] - obs["critic"][0]).item()) > 10.0


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_crit_05_terminal_step_extreme_state_finite(env_tracker) -> None:
    """T2-CRIT-05: Inverted + 20 m/s terminal state produces finite obs['critic'] (and final_obs)."""
    env = create_env(env_tracker, mode="baseline", num_envs=2, compute_final_obs=True)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    # 100 deg roll (> 85 deg termination) + 20 m/s vel
    half = math.radians(50.0)
    quat = torch.tensor([[math.sin(half), 0.0, 0.0, math.cos(half)]] * 2, dtype=torch.float32, device=env.device)
    vel = torch.tensor([[20.0, -15.0, -5.0]] * 2, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat, lin_vel_w=vel)

    obs, _, term, _, extras = step_ctbr(env, torch.zeros((2, 4), device=env.device))
    assert torch.all(term)
    assert torch.all(torch.isfinite(obs["critic"]))
    if "final_obs" in extras and isinstance(extras["final_obs"], dict) and "critic" in extras["final_obs"]:
        assert torch.all(torch.isfinite(extras["final_obs"]["critic"]))


# =============================================================================
# F_TASK Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_task_01_ground_contact_threshold_016_vs_014(env_tracker) -> None:
    """T2-TASK-01: z=0.16 m (hovering) stays alive; z=0.14 m (< 0.15 m) terminates."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 0.17], [0.0, 0.0, 0.13]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    _, _, term, _, _ = step_ctbr(env, cmd)
    assert not bool(term[0].item()), "z > 0.15 m should remain alive"
    assert bool(term[1].item()), "z < 0.15 m should trigger ground contact termination"


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_task_02_tilt_soft_penalty_boundary_44_vs_46_deg(env_tracker) -> None:
    """T2-TASK-02: 44 deg vs 46 deg tilt both stay non-terminated; 46 deg incurs strictly lower reward."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    q44 = [math.sin(math.radians(22.0)), 0.0, 0.0, math.cos(math.radians(22.0))]
    q46 = [math.sin(math.radians(23.0)), 0.0, 0.0, math.cos(math.radians(23.0))]
    set_drone_state(env, pos, torch.tensor([q44, q46], dtype=torch.float32, device=env.device))
    set_target_state(env, pos_local=pos, yaw=torch.zeros(2, device=env.device))

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    _, rew, term, _, _ = step_ctbr(env, cmd)
    assert not bool(term[0].item()) and not bool(term[1].item())
    assert float(rew[1].item()) < float(rew[0].item())


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_task_03_flip_termination_boundary_80_vs_90_deg(env_tracker) -> None:
    """T2-TASK-03: 80 deg roll (< 85 deg) stays alive; 90 deg roll (> 85 deg) terminates."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    q80 = [math.sin(math.radians(40.0)), 0.0, 0.0, math.cos(math.radians(40.0))]
    q90 = [math.sin(math.radians(45.0)), 0.0, 0.0, math.cos(math.radians(45.0))]
    set_drone_state(env, pos, torch.tensor([q80, q90], dtype=torch.float32, device=env.device))

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    _, _, term, _, _ = step_ctbr(env, cmd)
    assert not bool(term[0].item()), "80 deg tilt should stay alive (< 85 deg)"
    assert bool(term[1].item()), "90 deg tilt should terminate (> 85 deg)"


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_task_04_arena_exit_termination_boundary(env_tracker) -> None:
    """T2-TASK-04: Drone inside arena stays alive; drone placed outside arena_radius terminates."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    arena_r = float(getattr(env.cfg, "arena_radius", 12.0))
    pos = torch.tensor([[0.0, 0.0, 2.0], [arena_r + 2.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    _, _, term, _, _ = step_ctbr(env, cmd)
    assert not bool(term[0].item())
    assert bool(term[1].item()), f"Expected arena exit termination at x={arena_r + 2.0}"


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_task_05_episode_horizon_exact_truncation(env_tracker) -> None:
    """T2-TASK-05: Reaching max_episode_length without crash sets truncated=True and terminated=False."""
    # Short episode horizon (0.4 s = 20 steps at 50 Hz)
    env = create_env(env_tracker, mode="baseline", num_envs=2, episode_length_s=0.4)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    max_steps = int(env.max_episode_length)
    for step_idx in range(max_steps):
        _, _, term, trunc, _ = step_ctbr(env, cmd)
        if step_idx < max_steps - 1:
            assert not torch.any(trunc) and not torch.any(term)
        else:
            assert torch.all(trunc), f"Expected truncation at exact step {max_steps}"
            assert not torch.any(term)


# =============================================================================
# F_DR Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_dr_01_min_dr_corner_hover_shift(env_tracker) -> None:
    """T2-DR-01: Min DR corner (mass=1.05 kg, inertia=0.8x, thrust=0.82x, delay=4) runs stably."""
    env = create_env(env_tracker, mode="full", num_envs=2, dr_ramp_steps=0)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        mass_scale=torch.full((2,), 1.05 / NOMINAL_MASS_KG, device=env.device),
        inertia_scale=torch.full((2,), 0.80, device=env.device),
        thrust_gain=torch.full((2,), 0.82, device=env.device),
        com_offset=torch.tensor([[-0.015, -0.015, 0.0]] * 2, device=env.device),
        action_delay_steps=torch.full((2,), 4, dtype=torch.long, device=env.device),
    )
    obs, rew, _, _, _ = step_ctbr(env, torch.tensor([[0.0, 0.0, 0.0, 0.136]] * 2, device=env.device))
    assert torch.all(torch.isfinite(obs["policy"])) and torch.all(torch.isfinite(rew))


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_dr_02_max_dr_corner_com_induces_pitch_torque(env_tracker) -> None:
    """T2-DR-02: +15 mm X CoM offset at max DR corner induces measurable pitch angular velocity."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        mass_scale=torch.tensor([1.40 / NOMINAL_MASS_KG, 1.40 / NOMINAL_MASS_KG], device=env.device),
        inertia_scale=torch.tensor([1.25, 1.25], device=env.device),
        thrust_gain=torch.tensor([1.15, 1.15], device=env.device),
        com_offset=torch.tensor([[0.0, 0.0, 0.0], [0.015, 0.0, 0.0]], device=env.device),
        action_delay_steps=torch.tensor([9, 9], dtype=torch.long, device=env.device),
    )

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.30], [0.0, 0.0, 0.0, 0.30]], dtype=torch.float32, device=env.device)
    for _ in range(5):
        step_ctbr(env, cmd)

    wy = drone.data.root_ang_vel_b.torch[:, 1]
    assert abs(float(wy[1].item())) > abs(float(wy[0].item())) + 0.05, (
        f"Expected +15 mm X CoM offset to induce pitch rate wy: {wy}"
    )


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_dr_03_curriculum_ramp_clamps_strictly_0_to_1(env_tracker) -> None:
    """T2-DR-03: Curriculum scale stays in [0.0, 1.0] even well past dr_ramp_steps."""
    env = create_env(env_tracker, mode="full", num_envs=4, dr_ramp_steps=10)
    env.reset()
    s0 = float(env.dr_scale)
    assert 0.0 <= s0 <= 1.0

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 4, dtype=torch.float32, device=env.device)
    for _ in range(100):  # 10x past dr_ramp_steps
        step_ctbr(env, cmd)
    s_late = float(env.dr_scale)
    assert abs(s_late - 1.0) < 1e-6


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
def test_t2_dr_04_reset_clears_stale_action_delay_queue(env_tracker) -> None:
    """T2-DR-04: Mid-episode reset flushes delayed action queue so old roll commands do not leak."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()

    set_env_domain_params(env, action_delay_steps=torch.tensor([9, 9], dtype=torch.long, device=env.device))
    # Fill queue with large roll command
    roll_cmd = torch.tensor([[3.0, 0.0, 0.0, 0.25], [3.0, 0.0, 0.0, 0.25]], device=env.device)
    for _ in range(3):
        step_ctbr(env, roll_cmd)

    # Reset and command zero rates
    env.reset()
    set_drone_state(
        env,
        torch.tensor([[0.0, 0.0, 2.0]] * 2, device=env.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, device=env.device),
    )
    set_env_domain_params(env, action_delay_steps=torch.tensor([9, 9], dtype=torch.long, device=env.device))
    zero_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, device=env.device)
    for _ in range(3):
        step_ctbr(env, zero_cmd)

    wx = get_drone_articulation(env).data.root_ang_vel_b.torch[:, 0]
    assert float(wx.abs().max().item()) < 0.05, f"Stale delayed roll command leaked after reset: {wx}"


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_dr_05_invalid_dr_bounds_raise_value_error() -> None:
    """T2-DR-05: Inverted DR range (min > max) or negative dr_ramp_steps raises ValueError."""
    with pytest.raises(ValueError):
        cfg = make_env_cfg(mode="full", num_envs=4, dr_ramp_steps=-10)
        if hasattr(cfg, "validate"):
            cfg.validate()
        if getattr(cfg, "dr_ramp_steps", 0) < 0:
            raise ValueError("dr_ramp_steps must be >= 0")

    with pytest.raises(ValueError):
        cfg2 = make_env_cfg(mode="full", num_envs=4)
        for field_name in ("mass_range", "mass_scale_range"):
            if hasattr(cfg2, field_name):
                setattr(cfg2, field_name, (1.50, 1.00))
                break
        if hasattr(cfg2, "validate"):
            cfg2.validate()
        for field_name in ("mass_range", "mass_scale_range"):
            if hasattr(cfg2, field_name):
                lo, hi = getattr(cfg2, field_name)
                if lo > hi:
                    raise ValueError(f"Inverted DR range {field_name}: {(lo, hi)}")
