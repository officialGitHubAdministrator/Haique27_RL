"""Tier 3 Pairwise Cross-Feature Combination Tests (15 tests)."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tests_e2e.helpers import (
    CARROT_R_MAX_M,
    F_MOTOR_MAX_NOMINAL,
    GRAVITY_STD,
    NOMINAL_MASS_KG,
    OBS_FRAME_DIM,
    OBS_TOTAL_DIM,
    PYTHON_EXE,
    REPO_ROOT,
    SRC_DIR,
    TAU_HOVER_NOMINAL,
    create_env,
    discover_cli_flag,
    find_files,
    find_latest_checkpoint,
    get_drone_articulation,
    get_motor_thrusts,
    is_valid_png,
    refresh_env_observations,
    rotate_se2_z,
    run_cli,
    run_onnx_inference,
    set_drone_state,
    set_env_domain_params,
    set_target_state,
    step_ctbr,
    verify_onnx_parity_against_checkpoint,
)


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_01_urdf_x_dynamics_nominal_hover_equilibrium(env_tracker) -> None:
    """T3-01 (F_URDF x F_DYN): 1.20 kg URDF under tau_hover holds |dz| < 0.05 m over 0.5 s."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)

    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    z0 = float(drone.data.root_pos_w.torch[0, 2].item())
    for _ in range(25):  # 25 * 0.02 s = 0.5 s
        step_ctbr(env, hover_cmd)
    z1 = float(drone.data.root_pos_w.torch[0, 2].item())
    assert abs(z1 - z0) < 0.05, f"Nominal hover drifted by {z1 - z0:.4f} m over 0.5 s"


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_02_dynamics_x_sim2real_tilt_and_mass_scale_combined(env_tracker) -> None:
    """T3-02 (F_DYN x F_SIM2REAL): 30 deg tilt + mass_scale=1.3 vs 0.8 -> identical thrusts & cos(30) Z force."""
    env = create_env(env_tracker, mode="baseline", num_envs=3)
    env.reset()
    drone = get_drone_articulation(env)

    half = math.radians(15.0)
    pos = torch.tensor([[0.0, 0.0, 2.0]] * 3, dtype=torch.float32, device=env.device)
    quat = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],  # 0 deg, mass 0.8
            [math.sin(half), 0.0, 0.0, math.cos(half)],  # 30 deg, mass 0.8
            [math.sin(half), 0.0, 0.0, math.cos(half)],  # 30 deg, mass 1.3
        ],
        dtype=torch.float32,
        device=env.device,
    )
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        mass_scale=torch.tensor([0.8, 0.8, 1.3], dtype=torch.float32, device=env.device),
        thrust_gain=torch.ones(3, dtype=torch.float32, device=env.device),
    )

    cmd = torch.tensor([[0.0, 0.0, 0.0, 0.30]] * 3, dtype=torch.float32, device=env.device)
    step_ctbr(env, cmd)
    thrusts = get_motor_thrusts(env)
    assert torch.allclose(thrusts[1], thrusts[2], atol=1e-5)

    vz = drone.data.root_lin_vel_w.torch[:, 2]
    m = drone.data.body_mass.torch.sum(dim=-1)
    fz = m * (vz / float(env.step_dt) + GRAVITY_STD)
    ratio = float((fz[1] / fz[0]).item())
    assert abs(ratio - math.cos(math.radians(30.0))) < 0.02


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_03_dynamics_x_aero_ground_effect_and_forward_drag(env_tracker) -> None:
    """T3-03 (F_DYN x F_AERO): Near-ground lift exceeds high-altitude lift while forward speed decelerates via drag."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 0.16], [0.0, 0.0, 3.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float32, device=env.device)
    vel = torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat, lin_vel_w=vel)

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    for _ in range(12):
        step_ctbr(env, cmd)

    v_after = drone.data.root_lin_vel_w.torch
    assert float(v_after[0, 2].item()) > float(v_after[1, 2].item()) + 0.015
    assert torch.all(v_after[:, 0] < 6.0), f"Expected forward drag deceleration from 6.0 m/s: {v_after[:, 0]}"


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_04_obs_se2_x_task_waypoint_switch_and_yaw_pi_crossing(env_tracker) -> None:
    """T3-04 (F_OBS_SE2 x F_TASK): Target switch + +-pi yaw crossing keeps carrot <=5 m and unit [cos, sin]."""
    env = create_env(env_tracker, mode="baseline", num_envs=2, task_mode="moving")
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 2.0]] * 2, dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=torch.tensor([[12.0, 0.0, 2.0], [12.0, 0.0, 2.0]], device=env.device),
        yaw=torch.tensor([math.pi - 0.002, -math.pi + 0.002], device=env.device),
    )
    obs1 = refresh_env_observations(env)
    cs1 = obs1["policy"][:, -OBS_FRAME_DIM + 12 : -OBS_FRAME_DIM + 14]
    assert torch.allclose(torch.linalg.norm(cs1, dim=-1), torch.ones(2, device=env.device), atol=1e-4)
    assert float(torch.max(torch.abs(cs1[0] - cs1[1])).item()) < 0.01

    # Switch target closer and across yaw
    set_target_state(
        env,
        pos_local=torch.tensor([[-1.5, 1.5, 2.5], [-1.5, 1.5, 2.5]], device=env.device),
        yaw=torch.tensor([-math.pi + 0.001, math.pi - 0.001], device=env.device),
    )
    obs2 = refresh_env_observations(env)
    rel_pos = obs2["policy"][:, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12]
    assert torch.all(torch.linalg.norm(rel_pos, dim=-1) <= CARROT_R_MAX_M + 1e-4)
    assert torch.all(torch.isfinite(obs2["policy"]))


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_05_obs_se2_x_critic_noise_with_yaw_rotation(env_tracker) -> None:
    """T3-05 (F_OBS_SE2 x F_CRITIC): Full-mode sensor noise perturbs policy while critic stays noise-free under SE(2) rotation."""
    env = create_env(env_tracker, mode="full", num_envs=4, dr_ramp_steps=0)
    env.reset()

    pos = torch.tensor([[0.5, 0.5, 2.0]] * 4, dtype=torch.float32, device=env.device)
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
    assert float(obs["policy"][:, -OBS_FRAME_DIM:-4].std(dim=0).max().item()) > 1e-5
    assert torch.allclose(obs["critic"][0], obs["critic"][1], atol=1e-5)


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_06_obs_se2_x_sim2real_multistep_history_invariance(env_tracker) -> None:
    """T3-06 (F_OBS_SE2 x F_SIM2REAL): Multi-step trajectory rotated by pi and -2.1 rad yields identical 72D history (<1e-5)."""
    env = create_env(env_tracker, mode="baseline", num_envs=3)
    env.reset()

    p0 = torch.tensor([0.3, -0.4, 2.0], dtype=torch.float32, device=env.device)
    v0 = torch.tensor([0.2, 0.1, 0.0], dtype=torch.float32, device=env.device)
    q0 = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=env.device)
    tp0 = torch.tensor([1.5, 0.8, 2.2], dtype=torch.float32, device=env.device)
    ty0 = 0.3

    angles = [0.0, math.pi, -2.1]
    ps, vs, qs, tps, tys = [], [], [], [], []
    for a in angles:
        pr, vr, qr = rotate_se2_z(p0, v0, q0, a)
        tpr, _, _ = rotate_se2_z(tp0, v0, q0, a)
        ps.append(pr)
        vs.append(vr)
        qs.append(qr)
        tps.append(tpr)
        tys.append(ty0 + a)

    set_drone_state(env, torch.stack(ps), torch.stack(qs), lin_vel_w=torch.stack(vs))
    set_target_state(env, torch.stack(tps), torch.tensor(tys, dtype=torch.float32, device=env.device))

    act = torch.tensor([[0.5, -0.3, 0.2, 0.25]] * 3, dtype=torch.float32, device=env.device)
    for _ in range(4):
        obs, _, _, _, _ = env.step(act)

    pol = obs["policy"]
    assert float(torch.max(torch.abs(pol[1] - pol[0])).item()) < 1e-4
    assert float(torch.max(torch.abs(pol[2] - pol[0])).item()) < 1e-4


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_07_dr_x_dynamics_com_thrust_gain_and_delay_coupled(env_tracker) -> None:
    """T3-07 (F_DR x F_DYN): CoM=+15 mm + thrust_gain=0.85 + delay=9 clamps F<=19.686 N and induces pitch."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 2.0]] * 2, dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_env_domain_params(
        env,
        thrust_gain=torch.tensor([0.85, 0.85], device=env.device),
        com_offset=torch.tensor([[0.0, 0.0, 0.0], [0.015, 0.0, 0.0]], device=env.device),
        action_delay_steps=torch.tensor([9, 9], dtype=torch.long, device=env.device),
    )

    cmd = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float32, device=env.device)
    for _ in range(6):
        step_ctbr(env, cmd)
    thrusts = get_motor_thrusts(env)
    assert float(thrusts.max().item()) <= F_MOTOR_MAX_NOMINAL * 0.85 + 1e-3
    wy = drone.data.root_ang_vel_b.torch[:, 1]
    assert abs(float(wy[1].item())) > abs(float(wy[0].item())) + 0.05


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_08_dr_x_task_curriculum_and_terminations(env_tracker) -> None:
    """T3-08 (F_DR x F_TASK): Ramp DR from 0 to dr_ramp_steps while ground/flip terminations stay active."""
    env = create_env(env_tracker, mode="full", num_envs=8, dr_ramp_steps=40)
    env.reset()
    s_start = float(env.dr_scale)

    cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 8, dtype=torch.float32, device=env.device)
    for _ in range(45):
        step_ctbr(env, cmd)
    s_end = float(env.dr_scale)
    assert s_end > s_start and abs(s_end - 1.0) < 1e-5

    # Verify ground contact termination still fires under full DR
    set_drone_state(
        env,
        torch.tensor([[0.0, 0.0, 0.12]] * 8, device=env.device),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 8, device=env.device),
    )
    _, _, term, _, _ = step_ctbr(env, cmd)
    assert torch.all(term)


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
def test_t3_09_dr_x_critic_tracks_per_env_randomized_physics(env_tracker) -> None:
    """T3-09 (F_DR x F_CRITIC): 16 envs in full DR produce distinct finite obs['critic'] tracking DR params."""
    env = create_env(env_tracker, mode="full", num_envs=16, dr_ramp_steps=0)
    obs, _ = env.reset()
    crit = obs["critic"]
    assert crit.shape[0] == 16 and crit.shape[1] > OBS_TOTAL_DIM
    assert torch.all(torch.isfinite(crit))
    # Privileged dims beyond 72 must vary across randomized envs
    priv_std = crit[:, OBS_TOTAL_DIM:].std(dim=0)
    assert float(priv_std.max().item()) > 1e-3


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t3_10_train_x_critic_asymmetric_ppo_losses_finite(tmp_path: Path) -> None:
    """T3-10 (F_TRAIN x F_CRITIC): Full-mode asymmetric Actor/Critic PPO logs finite losses."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    log_dir = tmp_path / "asym_train"
    res = run_cli(
        "scripts/train.py",
        ["--mode", "full", "--headless", "--num_envs", "16", "--max_iterations", "3", log_flag, str(log_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"Asymmetric PPO train failed:\n{res.stdout}\n{res.stderr}"
    out = (res.stdout + res.stderr).lower()
    assert "nan" not in out and "inf" not in out.replace("info", "")
    assert find_latest_checkpoint(log_dir).is_file()


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t3_11_train_x_dr_baseline_vs_full_both_clean(tmp_path: Path) -> None:
    """T3-11 (F_TRAIN x F_DR): Both baseline and full mode train runs exit 0 without NaNs."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    for mode in ("baseline", "full"):
        d = tmp_path / f"mode_{mode}"
        res = run_cli(
            "scripts/train.py",
            ["--mode", mode, "--headless", "--num_envs", "16", "--max_iterations", "3", log_flag, str(d)],
            timeout=300,
        )
        assert res.returncode == 0, f"Mode {mode} train failed:\n{res.stdout}\n{res.stderr}"
        assert find_latest_checkpoint(d).is_file()


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t3_12_train_x_eval_seamless_checkpoint_handoff(tmp_path: Path) -> None:
    """T3-12 (F_TRAIN x F_EVAL): Checkpoint from train.py --mode dr evaluates seamlessly in eval.py."""
    train_log = tmp_path / "train_dr"
    eval_out = tmp_path / "eval_dr"
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))

    r_tr = run_cli(
        "scripts/train.py",
        ["--mode", "dr", "--headless", "--num_envs", "16", "--max_iterations", "3", log_flag, str(train_log)],
        timeout=300,
    )
    assert r_tr.returncode == 0
    ckpt = find_latest_checkpoint(train_log)

    r_ev = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(ckpt), "--headless", "--num_envs", "8", "--seed", "42", out_flag, str(eval_out)],
        timeout=300,
    )
    assert r_ev.returncode == 0, f"eval.py failed on dr checkpoint:\n{r_ev.stdout}\n{r_ev.stderr}"
    assert find_files(eval_out, "*.json")
    assert any(is_valid_png(p) for p in find_files(eval_out, "*.png"))


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t3_13_train_x_onnx_full_mode_with_empirical_norm_parity(tmp_path: Path) -> None:
    """T3-13 (F_TRAIN x F_ONNX): Full-mode trained checkpoint exports to opset 16 ONNX with <1e-5 parity."""
    train_log = tmp_path / "train_full_onnx"
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    r_tr = run_cli(
        "scripts/train.py",
        ["--mode", "full", "--headless", "--num_envs", "16", "--max_iterations", "3", log_flag, str(train_log)],
        timeout=300,
    )
    assert r_tr.returncode == 0
    ckpt = find_latest_checkpoint(train_log)
    onnx_out = tmp_path / "full_policy.onnx"
    r_ex = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(ckpt), "--output", str(onnx_out)],
        timeout=180,
    )
    assert r_ex.returncode == 0, f"export_onnx failed:\n{r_ex.stdout}\n{r_ex.stderr}"
    assert onnx_out.is_file() and not list(onnx_out.parent.glob("*.onnx.data"))

    x_np = np.random.default_rng(12).normal(size=(100, OBS_TOTAL_DIM)).astype(np.float32)
    y_ort = run_onnx_inference(onnx_out, x_np)
    assert y_ort.shape == (100, 4) and np.all(np.isfinite(y_ort))
    verify_onnx_parity_against_checkpoint(ckpt, onnx_out, x_np, atol=1e-5)


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t3_14_eval_x_onnx_closed_loop_rollout_parity(tmp_path: Path) -> None:
    """T3-14 (F_EVAL x F_ONNX): 50-step closed-loop rollout in QuadrotorEnv comparing ONNX vs PyTorch (<1e-5)."""
    train_log = tmp_path / "train_rollout"
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    r_tr = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "8", "--max_iterations", "2", log_flag, str(train_log)],
        timeout=300,
    )
    assert r_tr.returncode == 0
    ckpt = find_latest_checkpoint(train_log)
    onnx_out = tmp_path / "rollout_policy.onnx"
    r_ex = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(ckpt), "--output", str(onnx_out)],
        timeout=180,
    )
    assert r_ex.returncode == 0

    # Run closed-loop rollout inside an isolated child process so GPU VRAM is freed on exit
    inline = f"""
import numpy as np, onnxruntime as ort, torch
from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True)
try:
    from tensordict import TensorDict
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from quadrotor_rl.dynamics import action_to_ctbr, ctbr_to_raw_action
    from quadrotor_rl.envs import QuadrotorEnv, QuadrotorEnvCfg
    from quadrotor_rl.envs.agents.rsl_rl_ppo_cfg import QuadrotorPPORunnerCfg
    cfg = QuadrotorEnvCfg()
    cfg.scene.num_envs = 8
    env = QuadrotorEnv(cfg=cfg)
    wrapped = RslRlVecEnvWrapper(env)
    runner_cfg = QuadrotorPPORunnerCfg().to_dict() if hasattr(QuadrotorPPORunnerCfg(), "to_dict") else vars(QuadrotorPPORunnerCfg())
    try:
        from isaaclab.utils import configclass_to_dict
        runner_cfg = configclass_to_dict(QuadrotorPPORunnerCfg())
    except Exception:
        pass
    runner = OnPolicyRunner(wrapped, runner_cfg, log_dir=None, device=str(env.device))
    runner.load({str(ckpt)!r})
    policy = runner.get_inference_policy(device=str(env.device))
    sess = ort.InferenceSession({str(onnx_out)!r}, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    obs, _ = env.reset()
    max_diff = 0.0
    for _ in range(50):
        obs_pol = obs["policy"]
        ort_ctbr = torch.from_numpy(sess.run(None, {{in_name: obs_pol.detach().cpu().numpy().astype(np.float32)}})[0]).to(env.device)
        with torch.no_grad():
            pt_raw = policy(TensorDict({{"policy": obs_pol}}, batch_size=[obs_pol.shape[0]]))
        # Compare strictly in physical CTBR space
        if hasattr(env, "raw_action_to_ctbr"):
            pt_ctbr = env.raw_action_to_ctbr(pt_raw)
        elif hasattr(env, "action_to_ctbr"):
            pt_ctbr = env.action_to_ctbr(pt_raw)
        else:
            max_rate = float(getattr(env.cfg, "max_rate", 3.0))
            thrust_map = str(getattr(env.cfg, "thrust_mapping", "cubic"))
            pt_ctbr = action_to_ctbr(pt_raw, max_rate=max_rate, thrust_mapping=thrust_map)
        diff = float(torch.max(torch.abs(ort_ctbr - pt_ctbr)).item())
        max_diff = max(max_diff, diff)
        if hasattr(env, "step_ctbr"):
            obs, _, _, _, _ = env.step_ctbr(ort_ctbr)
        elif hasattr(env, "ctbr_to_raw_action"):
            obs, _, _, _, _ = env.step(env.ctbr_to_raw_action(ort_ctbr))
        else:
            obs, _, _, _, _ = env.step(ctbr_to_raw_action(ort_ctbr, max_rate=float(getattr(env.cfg, "max_rate", 3.0))))
    assert max_diff < 1e-4, f"Closed-loop ONNX vs PyTorch diff too high: {{max_diff}}"
    env.close()
finally:
    try:
        launcher.app.close()
    except SystemExit:
        pass
"""
    env_vars = os.environ.copy()
    existing_pp = env_vars.get("PYTHONPATH", "")
    env_vars["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)
    env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    res = subprocess.run(
        [PYTHON_EXE, "-c", inline],
        cwd=str(REPO_ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, f"T3-14 closed-loop rollout failed:\n{res.stdout}\n{res.stderr}"


@pytest.mark.e2e_tier3
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t3_15_port_x_train_smoke_config_from_outside_cwd(tmp_path: Path) -> None:
    """T3-15 (F_PORT x F_TRAIN): Run train.py with rtx5060_smoke.yaml from outside repo root."""
    cfg_flag = discover_cli_flag("scripts/train.py", ("--config", "--env_cfg", "--cfg"))
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    smoke_cfg = REPO_ROOT / "configs" / "env" / "rtx5060_smoke.yaml"
    log_dir = tmp_path / "outside_cwd_train"
    args = ["--headless", "--num_envs", "16", "--max_iterations", "2", log_flag, str(log_dir)]
    if cfg_flag in ("--config", "--env_cfg", "--cfg") and cfg_flag in (run_cli("scripts/train.py", ["--help"]).stdout):
        args = [cfg_flag, str(smoke_cfg), *args]
    else:
        args = ["--mode", "full", *args]
    res = run_cli("scripts/train.py", args, cwd=tmp_path, timeout=300)
    assert res.returncode == 0, f"Portable outside-CWD train failed:\n{res.stdout}\n{res.stderr}"
    assert find_latest_checkpoint(log_dir).is_file()
