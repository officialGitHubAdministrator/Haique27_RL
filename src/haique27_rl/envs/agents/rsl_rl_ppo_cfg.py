"""Smoke test and 3-stage warm-started RSL-RL 5.5.1 PPO trainer for Haique27 hierarchical control."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from haique27_rl.utils.sysinfo import collect_system_info

from haique27_rl.envs.config import ACTION_DIM, CRITIC_DIM, STATE_HISTORY_FRAMES, HierarchicalConfig


def build_flu_symmetry_masks(
    action_history: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FLU rigid-body mirror masks for Left-Right (XZ plane, y->-y) and Front-Back (YZ plane, x->-x)."""
    frame_lr = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0]
    act_lr = [-1.0, 1.0, -1.0, 1.0]
    frame_fb = [-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
    act_fb = [1.0, -1.0, -1.0, 1.0]
    obs_lr = frame_lr * STATE_HISTORY_FRAMES + act_lr * int(action_history)
    obs_fb = frame_fb * STATE_HISTORY_FRAMES + act_fb * int(action_history)
    dev = torch.device(device)
    return (
        torch.tensor(obs_lr, dtype=torch.float32, device=dev),
        torch.tensor(act_lr, dtype=torch.float32, device=dev),
        torch.tensor(obs_fb, dtype=torch.float32, device=dev),
        torch.tensor(act_fb, dtype=torch.float32, device=dev),
    )
from haique27_rl.envs.haique27_env_cfg import build_ppo_runner_cfg


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def isaac_sim_context(env_cfg):
    import warp as wp

    wp.config.enable_backward = False
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    from isaaclab.app import launch_simulation

    with launch_simulation(env_cfg, {"headless": True}) as physics_cfg:
        if physics_cfg is not None:
            env_cfg.sim.physics = physics_cfg
        yield


def _warm_start_weights(runner, ckpt_path: Path, init_std: float, device: str) -> None:
    """Load Actor & Critic MLP weights cleanly while resetting optimizer and exploration std."""
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    actor_sd = ckpt["actor_state_dict"]
    critic_sd = ckpt["critic_state_dict"]
    runner.alg.actor.load_state_dict(actor_sd, strict=True)
    runner.alg.critic.load_state_dict(critic_sd, strict=True)
    # Reset action exploration std cleanly for the new stage's DR/task distribution
    with torch.no_grad():
        if hasattr(runner.alg.actor, "distribution") and hasattr(runner.alg.actor.distribution, "std_param"):
            runner.alg.actor.distribution.std_param.fill_(float(init_std))
    print(f"[WARM START] Loaded actor+critic weights from {ckpt_path} (reset std={init_std})", flush=True)


def run_smoke(run_root: Path, seed: int = 11, num_envs: int = 16) -> dict[str, Any]:
    """Real Isaac Lab 3.0 smoke check: 4D CTBR env, 3 PPO updates, zero-residual P2P hover check, ONNX export."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

    from haique27_rl.envs.haique27_env import EvalScenarioSpec, HierarchicalFlightEnv
    from haique27_rl.envs.haique27_env_cfg import build_env_cfg, build_ppo_runner_cfg
    from haique27_rl.models.onnx_export import export_and_verify_onnx

    _set_seeds(seed)
    h_cfg = HierarchicalConfig.for_stage(3)
    smoke_dir = run_root / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = build_env_cfg(h_cfg, num_envs=num_envs, eval_mode=False, enable_sensor_noise=True, seed=seed)

    rep: dict[str, Any] = {"system": collect_system_info(), "config_hash": h_cfg.config_hash(), "checks": {}}
    with isaac_sim_context(env_cfg):
        env = HierarchicalFlightEnv(env_cfg)
        obs, _ = env.reset()
        assert tuple(obs["policy"].shape) == (num_envs, h_cfg.actor_dim)
        assert tuple(obs["critic"].shape) == (num_envs, CRITIC_DIM)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()

        # 3 PPO iterations
        vec_env = RslRlVecEnvWrapper(env, clip_actions=h_cfg.ppo.clip_actions)
        ppo_cfg = build_ppo_runner_cfg(
            h_cfg,
            experiment_name="hier_smoke",
            run_name=f"s{seed}",
            seed=seed,
            max_iterations=3,
            device=str(env.device),
        )
        ppo_cfg.num_steps_per_env = 16
        ppo_cfg.save_interval = 3
        runner = create_rsl_rl_runner(vec_env, ppo_cfg, log_dir=str(smoke_dir / "tb"))
        runner.learn(num_learning_iterations=3, init_at_random_ep_len=False)

        ckpt_path = smoke_dir / "smoke_model.pt"
        runner.save(str(ckpt_path))
        onnx_rep = export_and_verify_onnx(ckpt_path, h_cfg, smoke_dir / "smoke_policy.onnx")
        assert onnx_rep["parity_passed"], f"ONNX parity failed: {onnx_rep}"
        rep["checks"]["ppo_and_onnx"] = {
            "passed": True,
            "actor_dim": h_cfg.actor_dim,
            "critic_dim": CRITIC_DIM,
            "onnx_max_abs_diff": onnx_rep["max_abs_diff"],
            "onnx_cpu_latency_ms": onnx_rep["cpu_1thread_latency_ms"],
        }

        # Zero-residual outer-loop P2P hover check (fly from (0,0,2.5) to (2.0, -1.0, 3.0) and settle!)
        env.cfg.eval_mode = True
        env.obs_adapter.enable_sensor_noise = False
        T = h_cfg.episode_steps
        pos_traj = np.tile(np.array([[2.0, -1.0, 3.0]], dtype=np.float32), (T, 1))
        spec = EvalScenarioSpec(
            scenario_id="smoke_p2p",
            group="F2",
            label="p2p_2m",
            is_bench=False,
            duration_s=8.0,
            init_pos=(0.0, 0.0, 2.5),
            init_rpy_deg=(0.0, 0.0, 0.0),
            pos_ref_traj=pos_traj,
        )
        env.set_eval_specs([spec])
        env.reset()
        zero_a = torch.zeros(num_envs, ACTION_DIM, device=env.device)
        final_err = 999.0
        final_spd = 999.0
        crashed = False
        with torch.inference_mode():
            for st in range(800):
                env.step(zero_a)
                tel = env.last_telemetry
                if bool(tel["terminated"][0].item()):
                    crashed = True
                    break
                if st == 799:
                    p = tel["pos_local"][0].detach().cpu().numpy()
                    v = tel["vel_w"][0].detach().cpu().numpy()
                    final_err = float(np.linalg.norm(p - np.array([2.0, -1.0, 3.0])))
                    final_spd = float(np.linalg.norm(v))

        assert not crashed, "Zero-residual outer loop crashed during P2P hover!"
        assert final_err < 0.10, f"Zero-residual P2P final pos error too large: {final_err:.3f} m"
        rep["checks"]["zero_residual_outer_loop_p2p"] = {
            "passed": True,
            "crashed": crashed,
            "final_pos_err_m": round(final_err, 4),
            "final_speed_m_s": round(final_spd, 4),
        }

        (smoke_dir / "smoke_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("=== HIERARCHICAL SMOKE PASSED ===", flush=True)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        env.close()

    return rep


def train_stage(
    stage: int,
    *,
    run_root: Path,
    seed: int = 11,
    action_history: int = 2,
    init_checkpoint: Path | None = None,
    max_iterations: int | None = None,
    num_envs: int | None = None,
    resume: bool = True,
    h_cfg_override: HierarchicalConfig | None = None,
) -> dict[str, Any]:
    """Train one curriculum stage (1=Baseline, 2=DR+Disturbance, 3=Waypoints+Traj+Hover)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

    from haique27_rl.envs.haique27_env import HierarchicalFlightEnv
    from haique27_rl.envs.haique27_env_cfg import build_env_cfg, build_ppo_runner_cfg

    h_cfg = h_cfg_override if h_cfg_override is not None else HierarchicalConfig.for_stage(stage, action_history=action_history)
    if num_envs is not None:
        h_cfg.ppo.num_envs = int(num_envs)
    default_iters = {1: h_cfg.ppo.stage1_iters, 2: h_cfg.ppo.stage2_iters, 3: h_cfg.ppo.stage3_iters}[stage]
    iters = int(default_iters if max_iterations is None else max_iterations)

    stage_dir = run_root / f"stage{stage}"
    status_path = stage_dir / "status.json"
    cfg_hash = h_cfg.config_hash()

    if resume and status_path.exists():
        prev = json.loads(status_path.read_text(encoding="utf-8"))
        if prev.get("status") == "completed" and prev.get("config_hash") == cfg_hash and prev.get("iterations") == iters:
            print(f"[SKIP] Stage {stage} already completed (hash={cfg_hash}, iters={iters}).", flush=True)
            return prev

    stage_dir.mkdir(parents=True, exist_ok=True)
    _set_seeds(seed + stage * 100)

    env_cfg = build_env_cfg(h_cfg, num_envs=h_cfg.ppo.num_envs, eval_mode=False, seed=seed + stage * 100)
    warm_std = {1: h_cfg.ppo.init_noise_std, 2: 0.22, 3: 0.10}[stage]

    t0 = time.perf_counter()
    status: dict[str, Any] = {}
    with isaac_sim_context(env_cfg):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        env = HierarchicalFlightEnv(env_cfg)
        (stage_dir / "resolved_config.json").write_text(json.dumps(h_cfg.to_dict(), indent=2), encoding="utf-8")

        vec_env = RslRlVecEnvWrapper(env, clip_actions=h_cfg.ppo.clip_actions)
        ppo_cfg = build_ppo_runner_cfg(
            h_cfg,
            experiment_name="haique27_hierarchical",
            run_name=f"stage{stage}_s{seed}",
            seed=seed + stage * 100,
            max_iterations=iters,
            device=str(env.device),
            init_std_override=warm_std,
        )
        # Flat LR for first 65% of stage (fast feature learning), smooth cosine decay to 25% in final 35% (zero late drift)
        stage_lr = {1: 3.0e-4, 2: 3.0e-4, 3: 1.0e-4}[stage]
        ppo_cfg.algorithm.learning_rate = stage_lr
        tb_dir = stage_dir / "tb"
        runner = create_rsl_rl_runner(vec_env, ppo_cfg, log_dir=str(tb_dir))
        if init_checkpoint is not None:
            _warm_start_weights(runner, init_checkpoint, init_std=warm_std, device=str(env.device))

        orig_update = runner.alg.update
        upd_step = [0]
        caps_t = float(h_cfg.ppo.caps_temporal_coef)
        caps_s = float(h_cfg.ppo.caps_spatial_coef)
        caps_std = float(h_cfg.ppo.caps_spatial_std)
        caps_sym = float(h_cfg.ppo.caps_symmetry_coef)
        obs_lr, act_lr, obs_fb, act_fb = build_flu_symmetry_masks(h_cfg.action_history, device=str(env.device))

        def _cosine_lr_and_caps_update():
            obs_seq = None
            dones_seq = None
            if (caps_t > 0.0 or caps_s > 0.0 or caps_sym > 0.0) and hasattr(runner.alg, "storage"):
                try:
                    obs_seq = runner.alg.storage.observations["policy"].detach().clone()
                    dones_seq = runner.alg.storage.dones.detach().clone()
                except Exception:
                    obs_seq = None

            res = orig_update()

            if obs_seq is not None and obs_seq.ndim == 3 and obs_seq.shape[0] >= 2 and hasattr(runner.alg.actor, "mlp"):
                T_s, N_s, D_s = obs_seq.shape
                mlp = runner.alg.actor.mlp
                flat_obs = obs_seq.reshape(T_s * N_s, D_s)
                mu_flat = mlp(flat_obs)
                mu_all = mu_flat.reshape(T_s, N_s, -1)
                loss_caps = torch.tensor(0.0, device=obs_seq.device)
                if caps_t > 0.0:
                    not_done = (1.0 - dones_seq[:-1].float()).reshape(T_s - 1, N_s, 1)
                    diff_t = (mu_all[1:] - mu_all[:-1]).pow(2) * not_done
                    loss_caps = loss_caps + caps_t * (diff_t.sum() / not_done.sum().clamp(min=1.0) / mu_all.shape[-1])
                if caps_s > 0.0:
                    noise = torch.randn_like(flat_obs) * caps_std
                    mu_pert = mlp(flat_obs + noise)
                    loss_caps = loss_caps + caps_s * (mu_flat - mu_pert).pow(2).mean()
                if caps_sym > 0.0:
                    mu_lr = mlp(flat_obs * obs_lr)
                    mu_fb = mlp(flat_obs * obs_fb)
                    loss_sym = 0.5 * (
                        (mu_lr - mu_flat * act_lr).pow(2).mean()
                        + (mu_fb - mu_flat * act_fb).pow(2).mean()
                    )
                    loss_caps = loss_caps + caps_sym * loss_sym
                runner.alg.optimizer.zero_grad()
                loss_caps.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), h_cfg.ppo.max_grad_norm)
                runner.alg.optimizer.step()

            upd_step[0] += 1
            frac = min(1.0, upd_step[0] / max(iters, 1))
            if frac <= 0.65:
                lr_now = stage_lr
            else:
                d = (frac - 0.65) / 0.35
                lr_now = stage_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * d)))
            runner.alg.learning_rate = lr_now
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = lr_now
            return res

        runner.alg.update = _cosine_lr_and_caps_update
        # Stagger initial episode lengths across 512 envs so rollout batches stay smooth & stationary
        runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
        final_ckpt = stage_dir / "model_final.pt"
        runner.save(
            str(final_ckpt),
            infos={"stage": stage, "seed": seed, "config_hash": cfg_hash, "action_history": action_history},
        )
        peak_vram = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        elapsed = time.perf_counter() - t0
        transitions = h_cfg.ppo.num_envs * h_cfg.ppo.num_steps_per_env * iters
        status = {
            "status": "completed",
            "stage": stage,
            "seed": seed,
            "config_hash": cfg_hash,
            "actor_dim": h_cfg.actor_dim,
            "critic_dim": CRITIC_DIM,
            "action_history": action_history,
            "init_checkpoint": None if init_checkpoint is None else str(init_checkpoint),
            "checkpoint_path": str(final_ckpt),
            "tb_dir": str(tb_dir),
            "num_envs": h_cfg.ppo.num_envs,
            "iterations": iters,
            "transitions": transitions,
            "train_duration_s": round(elapsed, 2),
            "transitions_per_sec": round(transitions / max(elapsed, 1e-6), 1),
            "peak_vram_mib": round(peak_vram, 1),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(
            f"[STAGE {stage} DONE] {transitions:,} steps in {elapsed:.1f}s ({status['transitions_per_sec']} tps, {peak_vram:.1f} MiB)",
            flush=True,
        )
        env.close()

    return status
