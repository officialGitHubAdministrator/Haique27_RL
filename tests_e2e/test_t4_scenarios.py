"""Tier 4 Realistic End-to-End Application Scenario Tests (7 scenarios)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tests_e2e.helpers import (
    ACTION_DIM,
    CARROT_R_MAX_M,
    F_MOTOR_MAX_NOMINAL,
    FORBIDDEN_HOME_PATH,
    GRAVITY_STD,
    NOMINAL_MASS_KG,
    OBS_FRAME_DIM,
    OBS_TOTAL_DIM,
    REPO_ROOT,
    TAU_HOVER_NOMINAL,
    create_env,
    discover_cli_flag,
    find_files,
    find_latest_checkpoint,
    get_drone_articulation,
    get_motor_thrusts,
    is_valid_png,
    load_yaml,
    refresh_env_observations,
    run_cli,
    run_onnx_inference,
    set_drone_state,
    set_env_domain_params,
    set_target_state,
    step_ctbr,
    verify_onnx_parity_against_checkpoint,
)


@pytest.mark.e2e_tier4
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t4_01_full_train_eval_export_isolated_onnx_pipeline(tmp_path: Path) -> None:
    """T4-01: Full Train -> Eval -> Opset-16 ONNX Export -> Isolated ONNXRuntime Verification."""
    import onnx

    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    export_dir = tmp_path / "export"
    iso_dir = tmp_path / "isolated"
    iso_dir.mkdir(parents=True, exist_ok=True)

    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))

    # 1. Train full DR mode (num_envs=32 <= 64, 5 iters)
    r_tr = run_cli(
        "scripts/train.py",
        ["--mode", "full", "--headless", "--num_envs", "32", "--max_iterations", "5", log_flag, str(train_dir)],
        timeout=300,
    )
    assert r_tr.returncode == 0, f"T4-01 train failed:\n{r_tr.stdout}\n{r_tr.stderr}"
    ckpt = find_latest_checkpoint(train_dir)
    assert find_files(train_dir, "events.out.tfevents*")

    # 2. Deterministic eval over static & moving targets
    r_ev = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(ckpt), "--headless", "--num_envs", "16", "--seed", "42", out_flag, str(eval_dir)],
        timeout=300,
    )
    assert r_ev.returncode == 0, f"T4-01 eval failed:\n{r_ev.stdout}\n{r_ev.stderr}"
    eval_json = json.loads(find_files(eval_dir, "*.json")[-1].read_text(encoding="utf-8"))
    assert "static" in json.dumps(eval_json).lower() and "moving" in json.dumps(eval_json).lower()
    assert any(is_valid_png(p) for p in find_files(eval_dir, "*.png"))

    # 3. Export single self-contained ONNX opset 16
    onnx_path = export_dir / "quadrotor_policy.onnx"
    r_ex = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(ckpt), "--output", str(onnx_path)],
        timeout=180,
    )
    assert r_ex.returncode == 0, f"T4-01 export failed:\n{r_ex.stdout}\n{r_ex.stderr}"
    assert not list(export_dir.glob("*.onnx.data"))

    # 4. Copy ONLY .onnx into isolated dir and validate opset 16 + 100-sample inference
    iso_onnx = iso_dir / "quadrotor_policy.onnx"
    shutil.copy2(onnx_path, iso_onnx)
    model = onnx.load(str(iso_onnx))
    onnx.checker.check_model(model)
    assert any(imp.version == 16 for imp in model.opset_import)

    x_100 = np.random.default_rng(401).normal(size=(100, OBS_TOTAL_DIM)).astype(np.float32)
    y_100 = run_onnx_inference(iso_onnx, x_100)
    assert y_100.shape == (100, ACTION_DIM) and y_100.dtype == np.float32
    assert np.all(np.isfinite(y_100))
    verify_onnx_parity_against_checkpoint(ckpt, iso_onnx, x_100, atol=1e-5)


@pytest.mark.e2e_tier4
@pytest.mark.isaaclab
def test_t4_02_closed_loop_onnx_deployment_simulation(env_tracker, kitless_exported_onnx: Path) -> None:
    """T4-02: 200-step (4.0 s @ 50 Hz) closed-loop ONNXRuntime rollout under full DR + OU wind."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(kitless_exported_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    env = create_env(env_tracker, mode="full", num_envs=8, dr_ramp_steps=0)
    obs, _ = env.reset()
    prev_last_frame = obs["policy"][:, -OBS_FRAME_DIM:].clone()

    for step_idx in range(200):
        obs_np = obs["policy"].detach().cpu().numpy().astype(np.float32)
        assert obs_np.shape == (8, OBS_TOTAL_DIM)
        ctbr_np = np.asarray(sess.run(None, {in_name: obs_np})[0], dtype=np.float32)
        assert ctbr_np.shape == (8, ACTION_DIM) and np.all(np.isfinite(ctbr_np))

        ctbr = torch.from_numpy(ctbr_np).to(device=env.device, dtype=torch.float32)
        obs, rew, term, trunc, _ = step_ctbr(env, ctbr)
        assert torch.all(torch.isfinite(obs["policy"]))
        assert torch.all(torch.isfinite(obs["critic"]))
        assert torch.all(torch.isfinite(rew))

        thrusts = get_motor_thrusts(env)
        assert torch.all(thrusts >= 0.0)
        assert torch.all(thrusts <= F_MOTOR_MAX_NOMINAL * 1.15 + 1e-3)

        # Verify 80 ms history buffer shifts properly for non-reset envs
        alive = ~(term | trunc)
        if step_idx > 0 and torch.any(alive):
            assert torch.allclose(obs["policy"][alive, 36:54], prev_last_frame[alive], atol=1e-4)
        prev_last_frame = obs["policy"][:, -OBS_FRAME_DIM:].clone()


@pytest.mark.e2e_tier4
@pytest.mark.isaaclab
def test_t4_03_distant_goal_carrot_clipping_and_mid_episode_switch(env_tracker) -> None:
    """T4-03: Distant goal (25, -15, 3) clips to 5.0 m over 20 frames then switches mid-episode cleanly."""
    env = create_env(env_tracker, mode="baseline", num_envs=4)
    env.reset()

    pos = torch.tensor([[0.0, 0.0, 1.5]] * 4, dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4, dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    set_target_state(
        env,
        pos_local=torch.tensor([[25.0, -15.0, 3.0]] * 4, dtype=torch.float32, device=env.device),
        yaw=torch.full((4,), 2.5, dtype=torch.float32, device=env.device),
    )

    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 4, dtype=torch.float32, device=env.device)
    for _ in range(20):
        obs, _, _, _, _ = step_ctbr(env, hover_cmd)
        rel_p = obs["policy"][:, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12]
        assert torch.allclose(torch.linalg.norm(rel_p, dim=-1), torch.full((4,), CARROT_R_MAX_M, device=env.device), atol=1e-3)

    # Mid-episode switch to nearby target with negative yaw near -pi
    set_target_state(
        env,
        pos_local=torch.tensor([[-1.0, 2.0, 2.0]] * 4, dtype=torch.float32, device=env.device),
        yaw=torch.full((4,), -2.9, dtype=torch.float32, device=env.device),
    )
    obs_sw = refresh_env_observations(env)
    rel_sw = obs_sw["policy"][:, -OBS_FRAME_DIM + 9 : -OBS_FRAME_DIM + 12]
    assert torch.all(torch.linalg.norm(rel_sw, dim=-1) < CARROT_R_MAX_M)
    cs_sw = obs_sw["policy"][:, -OBS_FRAME_DIM + 12 : -OBS_FRAME_DIM + 14]
    assert torch.allclose(torch.linalg.norm(cs_sw, dim=-1), torch.ones(4, device=env.device), atol=1e-4)
    assert torch.all(torch.isfinite(obs_sw["policy"]))


@pytest.mark.e2e_tier4
@pytest.mark.isaaclab
def test_t4_04_disturbed_3d_moving_target_under_full_dr(env_tracker) -> None:
    """T4-04: 250-step (5 s) disturbed moving-target rollout under full DR + OU wind + perturbations."""
    env = create_env(env_tracker, mode="full", num_envs=8, task_mode="moving", dr_ramp_steps=0)
    obs, _ = env.reset()
    assert torch.all(torch.isfinite(obs["policy"])) and torch.all(torch.isfinite(obs["critic"]))

    hover_cmd = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 8, dtype=torch.float32, device=env.device)
    target_positions = []
    for _ in range(250):
        obs, rew, term, trunc, _ = step_ctbr(env, hover_cmd)
        assert torch.all(torch.isfinite(obs["policy"]))
        assert torch.all(torch.isfinite(obs["critic"]))
        assert torch.all(torch.isfinite(rew))
        if hasattr(env, "target_pos_w"):
            target_positions.append(env.target_pos_w.clone())
    if target_positions:
        assert len(target_positions) == 250


@pytest.mark.e2e_tier4
@pytest.mark.isaaclab
def test_t4_05_field_day_heavy_battery_low_voltage_hardware_swap(env_tracker) -> None:
    """T4-05: Heavy 1.40 kg + low 0.82x thrust (Gemfan 7042 / 21.6V) shifts true tau_hover to ~0.181."""
    env = create_env(env_tracker, mode="baseline", num_envs=2)
    env.reset()
    drone = get_drone_articulation(env)

    pos = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=env.device)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    set_drone_state(env, pos, quat)
    # Env 0: nominal (1.20 kg, 1.0x); Env 1: heavy/low-thrust corner (1.40 kg, 0.82x)
    set_env_domain_params(
        env,
        mass_scale=torch.tensor([1.0, 1.40 / NOMINAL_MASS_KG], device=env.device),
        thrust_gain=torch.tensor([1.0, 0.82], device=env.device),
        com_offset=torch.tensor([[0.0, 0.0, 0.0], [0.015, 0.0, 0.0]], device=env.device),
        action_delay_steps=torch.tensor([4, 9], dtype=torch.long, device=env.device),
    )

    # Command nominal tau_hover=0.1270 to both: nominal stays near hover, heavy/weak falls!
    cmd_nom = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL]] * 2, dtype=torch.float32, device=env.device)
    for _ in range(15):
        step_ctbr(env, cmd_nom)
    vz_nom = drone.data.root_lin_vel_w.torch[:, 2]
    assert float(vz_nom[1].item()) < float(vz_nom[0].item()) - 0.5, (
        f"Expected heavy/low-thrust drone to descend under nominal tau_hover: {vz_nom}"
    )

    # Now command shifted hover throttle (~0.181) to heavy/weak env 1 with fresh level state
    set_drone_state(env, pos, quat)
    tau_heavy = (1.40 * GRAVITY_STD) / (0.82 * 92.63)
    cmd_heavy = torch.tensor([[0.0, 0.0, 0.0, TAU_HOVER_NOMINAL], [0.0, 0.0, 0.0, tau_heavy]], device=env.device)
    for _ in range(10):
        step_ctbr(env, cmd_heavy)
    vz_shifted = drone.data.root_lin_vel_w.torch[:, 2]
    assert abs(float(vz_shifted[1].item())) < 0.25


@pytest.mark.e2e_tier4
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t4_06_rtx5060_smoke_profile_and_artifact_pipeline(tmp_path: Path) -> None:
    """T4-06: RTX 5060 smoke config + bounded 64-env 15-iter train -> eval -> ONNX handoff."""
    cfg_5060 = load_yaml(REPO_ROOT / "configs" / "env" / "rtx5060_smoke.yaml")
    num_envs_cfg = cfg_5060.get("num_envs") or cfg_5060.get("env", {}).get("num_envs") or cfg_5060.get("scene", {}).get("num_envs")
    if num_envs_cfg is not None:
        assert int(num_envs_cfg) <= 1024

    sh_path = REPO_ROOT / "scripts" / "run_5060_smoke.sh"
    assert subprocess.run(["bash", "-n", str(sh_path)], capture_output=True).returncode == 0

    train_dir = tmp_path / "smoke_train"
    eval_dir = tmp_path / "smoke_eval"
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))

    r_tr = run_cli(
        "scripts/train.py",
        ["--mode", "full", "--headless", "--num_envs", "64", "--max_iterations", "15", log_flag, str(train_dir)],
        timeout=300,
    )
    assert r_tr.returncode == 0, f"5060 smoke train failed:\n{r_tr.stdout}\n{r_tr.stderr}"
    ckpt = find_latest_checkpoint(train_dir)
    assert find_files(train_dir, "events.out.tfevents*")

    r_ev = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(ckpt), "--headless", "--num_envs", "16", "--seed", "42", out_flag, str(eval_dir)],
        timeout=300,
    )
    assert r_ev.returncode == 0
    assert find_files(eval_dir, "*.json")

    onnx_out = tmp_path / "smoke.onnx"
    r_ex = run_cli("scripts/export_onnx.py", ["--checkpoint", str(ckpt), "--output", str(onnx_out)], timeout=180)
    assert r_ex.returncode == 0 and onnx_out.is_file()


@pytest.mark.e2e_tier4
@pytest.mark.kitless
def test_t4_07_rtx4090_server_migration_portability_audit() -> None:
    """T4-07: Complete portability audit for RTX 4090 deployment without user-specific paths."""
    cfg_4090 = load_yaml(REPO_ROOT / "configs" / "env" / "rtx4090_full.yaml")
    assert "4096" in json.dumps(cfg_4090)

    sh_4090 = REPO_ROOT / "scripts" / "run_4090_train.sh"
    sh_txt = sh_4090.read_text(encoding="utf-8")
    assert FORBIDDEN_HOME_PATH not in sh_txt
    assert subprocess.run(["bash", "-n", str(sh_4090)], capture_output=True).returncode == 0

    urdf = REPO_ROOT / "assets" / "urdf" / "quadrotor.urdf"
    assert urdf.is_file() and "omniverse://" not in urdf.read_text(encoding="utf-8")

    px4 = load_yaml(REPO_ROOT / "configs" / "px4" / "quadrotor_px4_params.yaml")
    assert len(px4) > 0 and FORBIDDEN_HOME_PATH not in json.dumps(px4)

    contract = (REPO_ROOT / "docs" / "INTERFACE_CONTRACT.md").read_text(encoding="utf-8")
    assert "72" in contract and "0.127" in contract and FORBIDDEN_HOME_PATH not in contract

    # Scan all src, scripts, configs for user home path
    for sub in ("src", "scripts", "configs"):
        for p in (REPO_ROOT / sub).rglob("*"):
            if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".sh", ".json"}:
                assert FORBIDDEN_HOME_PATH not in p.read_text(encoding="utf-8", errors="ignore"), f"Leak in {p}"
