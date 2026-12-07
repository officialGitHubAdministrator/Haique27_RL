#!/usr/bin/env python3
"""Deterministic quantitative evaluation script for Quadrotor_RL policies.

Evaluates a trained RSL-RL 5.5.1 `.pt` checkpoint (or exported `.onnx` model)
across both static 4-DoF waypoints and moving 3D targets, writes a machine-readable
JSON summary (position RMSE, yaw error in degrees, survival/timeout rate, crash
breakdown by cause), and saves diagnostic trajectory PNG plots.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import yaml

from export_onnx import load_rsl_rl_actor_from_checkpoint
from quadrotor_rl.dynamics import action_to_ctbr, ctbr_to_raw_action
from quadrotor_rl.utils.math_utils import (
    euler_xyz_from_quat_xyzw,
    projected_gravity_from_quat_xyzw,
    wrap_angle_pi,
    yaw_from_quat_xyzw,
)
from train import _resolve_repo_path, apply_yaml_to_env_cfg, load_yaml_config


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_checkpoint_file(ckpt_path: Path) -> None:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint must be a dict, got {type(ckpt)}")
    if "actor_state_dict" not in ckpt and "model_state_dict" not in ckpt:
        raise KeyError(
            f"Checkpoint missing actor_state_dict or model_state_dict: {list(ckpt.keys())}"
        )


def _get_drone(env: Any) -> Any:
    if hasattr(env, "drone"):
        return env.drone
    if hasattr(env, "scene"):
        return env.scene["drone"]
    raise AttributeError("Unable to locate drone articulation on QuadrotorEnv")


def _classify_crashes(
    env: Any,
    term_mask: torch.Tensor,
    pre_pos_local: torch.Tensor,
    pre_quat_xyzw: torch.Tensor,
    pre_lin_vel_w: torch.Tensor,
    pre_ang_vel_b: torch.Tensor,
    dt_policy: float,
    extras: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Classify terminated envs using pre-reset termination flags or pre-step kinematics."""
    counts = {"ground_contact": 0, "flip": 0, "arena_exit": 0, "other": 0}
    if not bool(torch.any(term_mask).item()):
        return counts

    # 1. Prefer explicit pre-reset boolean termination masks if exposed by env or extras
    cause_masks: dict[str, torch.Tensor | None] = {}
    extra_causes = extras.get("termination_causes") if isinstance(extras, dict) else None
    for cause_key, attr_names in (
        ("ground_contact", ("term_ground_contact", "_last_term_ground", "ground_contact")),
        ("flip", ("term_flip", "_last_term_flip", "flip")),
        ("arena_exit", ("term_arena_exit", "_last_term_arena_exit", "arena_exit")),
    ):
        found = None
        if isinstance(extra_causes, dict) and cause_key in extra_causes:
            found = extra_causes[cause_key]
        else:
            for attr in attr_names:
                val = getattr(env, attr, None)
                if isinstance(val, torch.Tensor) and val.shape[:1] == term_mask.shape[:1]:
                    found = val
                    break
        cause_masks[cause_key] = found.to(dtype=torch.bool).reshape(-1) if isinstance(found, torch.Tensor) else None

    z_thresh = float(getattr(env.cfg, "ground_z_threshold", getattr(env.cfg, "min_height", 0.15)))
    arena_r = float(getattr(env.cfg, "arena_radius", 12.0))
    arena_z = float(getattr(env.cfg, "arena_z_max", 8.0))
    max_tilt_rad = math.radians(float(getattr(env.cfg, "max_tilt_deg", 85.0)))

    # 2. Pre-step + 1-step kinematic lookahead (avoids post-reset spawn pose distortion)
    pred_pos_local = pre_pos_local + pre_lin_vel_w * dt_policy
    min_z = torch.minimum(pre_pos_local[:, 2], pred_pos_local[:, 2])
    max_z = torch.maximum(pre_pos_local[:, 2], pred_pos_local[:, 2])
    max_xy = torch.maximum(
        torch.linalg.norm(pre_pos_local[:, :2], dim=-1),
        torch.linalg.norm(pred_pos_local[:, :2], dim=-1),
    )

    qx, qy = pre_quat_xyzw[:, 0], pre_quat_xyzw[:, 1]
    cos_tilt = torch.clamp(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)
    pre_tilt_rad = torch.acos(cos_tilt)
    ang_speed_xy = torch.linalg.norm(pre_ang_vel_b[:, :2], dim=-1)
    pred_tilt_rad = pre_tilt_rad + ang_speed_xy * dt_policy

    term_ids = torch.nonzero(term_mask, as_tuple=False).reshape(-1)
    for idx in term_ids.tolist():
        if cause_masks["ground_contact"] is not None and bool(cause_masks["ground_contact"][idx].item()):
            counts["ground_contact"] += 1
        elif cause_masks["flip"] is not None and bool(cause_masks["flip"][idx].item()):
            counts["flip"] += 1
        elif cause_masks["arena_exit"] is not None and bool(cause_masks["arena_exit"][idx].item()):
            counts["arena_exit"] += 1
        elif float(min_z[idx].item()) < z_thresh + 0.08:
            counts["ground_contact"] += 1
        elif float(pred_tilt_rad[idx].item()) > max_tilt_rad - math.radians(5.0):
            counts["flip"] += 1
        elif float(max_xy[idx].item()) > arena_r - 0.15 or float(max_z[idx].item()) > arena_z - 0.15:
            counts["arena_exit"] += 1
        else:
            counts["other"] += 1
    return counts


class CTBRSmoothnessAccumulator:
    """Streaming accumulator for quantitative CTBR action smoothness metrics."""

    def __init__(self, num_envs: int, max_rate: float, device: torch.device | str = "cpu") -> None:
        self.num_envs = int(num_envs)
        self.max_rate = float(max_rate)
        self.device = device
        self.prev_ctbr: torch.Tensor | None = None
        self.valid_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.rate_sq_sum = 0.0
        self.sat_count = 0
        self.sample_count = 0
        self.delta_rate_abs_sum = 0.0
        self.delta_thrust_abs_sum = 0.0
        self.delta_count = 0

    def update(self, ctbr: torch.Tensor, done_after_step: torch.Tensor | None = None) -> None:
        rates = ctbr[:, :3]
        self.rate_sq_sum += float(torch.sum(rates * rates).item())
        max_abs_rate = torch.max(torch.abs(rates), dim=-1).values
        self.sat_count += int(torch.sum(max_abs_rate >= 0.98 * self.max_rate).item())
        self.sample_count += int(ctbr.shape[0])

        if self.prev_ctbr is not None and bool(torch.any(self.valid_prev).item()):
            diff = torch.abs(ctbr[self.valid_prev] - self.prev_ctbr[self.valid_prev])
            self.delta_rate_abs_sum += float(torch.sum(diff[:, :3]).item())
            self.delta_thrust_abs_sum += float(torch.sum(diff[:, 3]).item())
            self.delta_count += int(diff.shape[0])

        self.prev_ctbr = ctbr.detach().clone()
        if done_after_step is not None:
            self.valid_prev = ~done_after_step.to(device=self.device, dtype=torch.bool).reshape(-1)
        else:
            self.valid_prev = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def summarize(self) -> dict[str, float]:
        denom_samples = max(1, self.sample_count)
        denom_deltas = max(1, self.delta_count)
        return {
            "mean_action_delta_rate_rad_s": float(self.delta_rate_abs_sum / (3.0 * denom_deltas))
            if self.delta_count > 0
            else 0.0,
            "mean_action_delta_thrust": float(self.delta_thrust_abs_sum / denom_deltas)
            if self.delta_count > 0
            else 0.0,
            "rms_rate_cmd_rad_s": float(math.sqrt(self.rate_sq_sum / (3.0 * denom_samples))),
            "rail_saturation_frac": float(self.sat_count / denom_samples),
        }


def _collect_active_dr_summary(env: Any, drone: Any) -> dict[str, Any]:
    """Capture actual active DR and transport delay statistics from the live environment."""
    dt_phys = float(getattr(env, "physics_dt", 0.005))
    masses = drone.data.body_mass.torch.sum(dim=-1)
    summary: dict[str, Any] = {
        "enable_domain_randomization": bool(getattr(env.cfg, "enable_domain_randomization", False)),
        "enable_action_delay": bool(getattr(env.cfg, "enable_action_delay", False)),
        "enable_wind": bool(getattr(env.cfg, "enable_wind", False)),
        "enable_obs_noise": bool(getattr(env.cfg, "enable_obs_noise", False)),
        "dr_scale": float(getattr(env, "dr_scale", 0.0)),
        "mass_kg_min": float(masses.min().item()),
        "mass_kg_mean": float(masses.mean().item()),
        "mass_kg_max": float(masses.max().item()),
    }
    if hasattr(env, "thrust_gain"):
        tg = env.thrust_gain
        summary["thrust_gain_min"] = float(tg.min().item())
        summary["thrust_gain_max"] = float(tg.max().item())
    if hasattr(env, "com_offset"):
        summary["com_offset_xy_mm_max"] = float(env.com_offset[:, :2].abs().max().item() * 1000.0)
    if hasattr(env, "action_delay_steps"):
        ds = env.action_delay_steps.float()
        summary["action_delay_steps_min"] = int(ds.min().item())
        summary["action_delay_steps_mean"] = float(ds.mean().item())
        summary["action_delay_steps_max"] = int(ds.max().item())
        summary["action_delay_ms_min"] = float(ds.min().item() * dt_phys * 1000.0)
        summary["action_delay_ms_mean"] = float(ds.mean().item() * dt_phys * 1000.0)
        summary["action_delay_ms_max"] = float(ds.max().item() * dt_phys * 1000.0)
    if hasattr(env, "wind_sigma"):
        summary["wind_sigma_max_n"] = float(env.wind_sigma.max().item())
    return summary


def evaluate_scenario(
    env: Any,
    scenario_name: str,
    steps: int,
    seed: int,
    actor_pt: torch.nn.Module | None = None,
    onnx_session: Any | None = None,
    realtime: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run one deterministic scenario ('static' or 'moving') and return (metrics, traj_env0)."""
    set_deterministic_seed(seed)
    if hasattr(env, "cfg") and hasattr(env.cfg, "task_mode"):
        env.cfg.task_mode = scenario_name

    obs, _ = env.reset(seed=seed)
    drone = _get_drone(env)
    active_dr = _collect_active_dr_summary(env, drone)
    device = env.device
    num_envs = int(env.num_envs)
    dt_policy = float(getattr(env, "step_dt", 0.02))
    max_rate = float(getattr(env.cfg, "max_rate", 3.0))
    thrust_mapping = str(getattr(env.cfg, "thrust_mapping", "cubic"))

    in_name = onnx_session.get_inputs()[0].name if onnx_session is not None else None

    sq_pos_err_sum = 0.0
    abs_pos_err_sum = 0.0
    sq_yaw_err_sum = 0.0
    abs_yaw_err_sum = 0.0
    sample_count = 0

    steady_start_step = min(int(round(2.0 / dt_policy)), max(0, steps // 3))
    steady_tilt_series: list[np.ndarray] = []
    steady_rp_omega_sq_sum = 0.0
    steady_omega_sq_sum = 0.0
    steady_pos_err_sum = 0.0
    steady_sample_count = 0

    completed_timeouts = 0
    completed_crashes = 0
    crash_breakdown = {"ground_contact": 0, "flip": 0, "arena_exit": 0, "other": 0}
    ever_done = torch.zeros(num_envs, dtype=torch.bool, device=device)
    smoothness = CTBRSmoothnessAccumulator(num_envs=num_envs, max_rate=max_rate, device=device)

    traj_t: list[float] = []
    traj_pos: list[np.ndarray] = []
    traj_tgt: list[np.ndarray] = []
    traj_rpy_deg: list[np.ndarray] = []
    traj_yaw_deg: list[float] = []
    traj_tgt_yaw_deg: list[float] = []
    traj_pos_err: list[float] = []
    traj_yaw_err_deg: list[float] = []
    traj_ctbr: list[np.ndarray] = []

    last_pos_err_mean = 0.0

    for step_idx in range(steps):
        step_t0 = time.perf_counter()
        obs_pol = obs["policy"]
        if onnx_session is not None:
            obs_np = obs_pol.detach().cpu().numpy().astype(np.float32)
            ctbr_np = np.asarray(onnx_session.run(None, {in_name: obs_np})[0], dtype=np.float32)
            ctbr_t = torch.from_numpy(ctbr_np).to(device=device, dtype=torch.float32)
            raw_act = ctbr_to_raw_action(ctbr_t, max_rate=max_rate, thrust_mapping=thrust_mapping)
        else:
            assert actor_pt is not None
            with torch.no_grad():
                raw_act = actor_pt(obs_pol)
            ctbr_t = action_to_ctbr(raw_act, max_rate=max_rate, thrust_mapping=thrust_mapping)

        # Record pre-step state (cloned so DirectRLEnv auto-reset inside step() cannot overwrite it)
        pos_local_all = (drone.data.root_link_pos_w.torch - env.scene.env_origins).clone()
        quat_all = drone.data.root_link_quat_w.torch.clone()
        lin_vel_w_all = drone.data.root_link_lin_vel_w.torch.clone()
        ang_vel_b_all = drone.data.root_link_ang_vel_b.torch.clone()
        roll_all, pitch_all, yaw_all = euler_xyz_from_quat_xyzw(quat_all)
        g_b_all = projected_gravity_from_quat_xyzw(quat_all)
        tilt_deg_all = torch.rad2deg(torch.acos(torch.clamp(-g_b_all[:, 2], min=-1.0, max=1.0)))

        tgt_pos_w = getattr(env, "target_pos_w", env.scene.env_origins)
        tgt_pos_local_all = tgt_pos_w - env.scene.env_origins
        tgt_yaw_all = getattr(env, "target_yaw", torch.zeros(num_envs, device=device))

        pos_err_vec = tgt_pos_local_all - pos_local_all
        pos_err_norm = torch.linalg.norm(pos_err_vec, dim=-1)
        yaw_err_rad = wrap_angle_pi(tgt_yaw_all - yaw_all)
        yaw_err_deg = torch.rad2deg(torch.abs(yaw_err_rad))

        sq_pos_err_sum += float(torch.sum(pos_err_norm * pos_err_norm).item())
        abs_pos_err_sum += float(torch.sum(pos_err_norm).item())
        sq_yaw_err_sum += float(torch.sum(yaw_err_deg * yaw_err_deg).item())
        abs_yaw_err_sum += float(torch.sum(yaw_err_deg).item())
        sample_count += num_envs
        last_pos_err_mean = float(torch.mean(pos_err_norm).item())

        if step_idx >= steady_start_step:
            steady_tilt_series.append(tilt_deg_all.detach().cpu().numpy().copy())
            steady_rp_omega_sq_sum += float(torch.sum(ang_vel_b_all[:, :2] ** 2).item())
            steady_omega_sq_sum += float(torch.sum(ang_vel_b_all ** 2).item())
            steady_pos_err_sum += float(torch.sum(pos_err_norm).item())
            steady_sample_count += num_envs

        traj_t.append(step_idx * dt_policy)
        traj_pos.append(pos_local_all[0].detach().cpu().numpy().copy())
        traj_tgt.append(tgt_pos_local_all[0].detach().cpu().numpy().copy())
        traj_rpy_deg.append(
            np.array(
                [
                    math.degrees(float(roll_all[0].item())),
                    math.degrees(float(pitch_all[0].item())),
                    math.degrees(float(yaw_all[0].item())),
                ],
                dtype=np.float32,
            )
        )
        traj_yaw_deg.append(float(math.degrees(yaw_all[0].item())))
        traj_tgt_yaw_deg.append(float(math.degrees(tgt_yaw_all[0].item())))
        traj_pos_err.append(float(pos_err_norm[0].item()))
        traj_yaw_err_deg.append(float(yaw_err_deg[0].item()))
        traj_ctbr.append(ctbr_t[0].detach().cpu().numpy().copy())

        obs, _rew, terminated, truncated, extras = env.step(raw_act)
        if realtime:
            sleep_s = dt_policy - (time.perf_counter() - step_t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

        term_b = terminated.to(dtype=torch.bool).reshape(-1)
        trunc_b = truncated.to(dtype=torch.bool).reshape(-1)
        # If an env crashed, count as crash; otherwise if truncated, count as timeout/survival
        crashed_now = term_b
        timed_out_now = trunc_b & (~term_b)
        smoothness.update(ctbr_t, done_after_step=(crashed_now | timed_out_now))

        if bool(torch.any(crashed_now).item()):
            step_causes = _classify_crashes(
                env=env,
                term_mask=crashed_now,
                pre_pos_local=pos_local_all,
                pre_quat_xyzw=quat_all,
                pre_lin_vel_w=lin_vel_w_all,
                pre_ang_vel_b=ang_vel_b_all,
                dt_policy=dt_policy,
                extras=extras,
            )
            for k, v in step_causes.items():
                crash_breakdown[k] += v
            completed_crashes += int(torch.sum(crashed_now).item())
        if bool(torch.any(timed_out_now).item()):
            completed_timeouts += int(torch.sum(timed_out_now).item())
        ever_done |= crashed_now | timed_out_now

    # Count any env that survived the entire rollout without terminating as a survival/timeout
    survived_without_reset = int(torch.sum(~ever_done).item())
    completed_timeouts += survived_without_reset

    total_episodes = max(1, completed_timeouts + completed_crashes)
    timeout_rate = float(completed_timeouts) / float(total_episodes)
    crash_rate = float(completed_crashes) / float(total_episodes)

    denom = max(1, sample_count)
    steady_denom = max(1, steady_sample_count)
    if steady_tilt_series:
        tilt_arr = np.stack(steady_tilt_series, axis=0)  # (T_steady, num_envs)
        steady_tilt_mean_deg = float(np.mean(tilt_arr))
        steady_tilt_std_deg = float(np.mean(np.std(tilt_arr, axis=0)))
    else:
        steady_tilt_mean_deg = 0.0
        steady_tilt_std_deg = 0.0
    steady_rp_omega_rms = float(math.sqrt(steady_rp_omega_sq_sum / (2.0 * steady_denom)))
    steady_omega_rms = float(math.sqrt(steady_omega_sq_sum / (3.0 * steady_denom)))
    steady_pos_err = float(steady_pos_err_sum / steady_denom)

    smooth_metrics = smoothness.summarize()
    metrics = {
        "scenario": scenario_name,
        "steps": int(steps),
        "num_envs": num_envs,
        "episodes_evaluated": int(total_episodes),
        "pos_rmse_m": float(math.sqrt(sq_pos_err_sum / denom)),
        "mean_pos_error_m": float(abs_pos_err_sum / denom),
        "final_pos_error_m": float(last_pos_err_mean),
        "steady_pos_error_m": steady_pos_err,
        "steady_tilt_mean_deg": steady_tilt_mean_deg,
        "steady_tilt_std_deg": steady_tilt_std_deg,
        "steady_rp_omega_rms_rad_s": steady_rp_omega_rms,
        "steady_omega_rms_rad_s": steady_omega_rms,
        "yaw_rmse_deg": float(math.sqrt(sq_yaw_err_sum / denom)),
        "mean_yaw_error_deg": float(abs_yaw_err_sum / denom),
        "timeout_rate": timeout_rate,
        "survival_rate": timeout_rate,
        "crash_rate": crash_rate,
        "crash_count": int(completed_crashes),
        "timeout_count": int(completed_timeouts),
        "crash_breakdown": crash_breakdown,
        "active_dr": active_dr,
        **smooth_metrics,
    }

    traj = {
        "t": np.asarray(traj_t, dtype=np.float32),
        "pos": np.asarray(traj_pos, dtype=np.float32),
        "target_pos": np.asarray(traj_tgt, dtype=np.float32),
        "rpy_deg": np.asarray(traj_rpy_deg, dtype=np.float32),
        "yaw_deg": np.asarray(traj_yaw_deg, dtype=np.float32),
        "target_yaw_deg": np.asarray(traj_tgt_yaw_deg, dtype=np.float32),
        "pos_err_m": np.asarray(traj_pos_err, dtype=np.float32),
        "yaw_err_deg": np.asarray(traj_yaw_err_deg, dtype=np.float32),
        "ctbr": np.asarray(traj_ctbr, dtype=np.float32),
    }
    return metrics, traj


def save_eval_trajectory_plots(
    trajectories: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
) -> Path:
    """Save diagnostic trajectory and CTBR command PNG plots using Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    out_png = output_dir / "eval_trajectories.png"

    fig, axes = plt.subplots(3, 2, figsize=(13, 12.0), dpi=120)

    # Panel 1: Static XYZ tracking (or first available scenario)
    primary_key = "static" if "static" in trajectories else next(iter(trajectories))
    tr_p = trajectories[primary_key]
    ax = axes[0, 0]
    for i, label in enumerate(("x", "y", "z")):
        ax.plot(tr_p["t"], tr_p["pos"][:, i], label=f"drone_{label}")
        ax.plot(tr_p["t"], tr_p["target_pos"][:, i], linestyle="--", alpha=0.8, label=f"target_{label}")
    ax.set_title(f"{primary_key.capitalize()} Target Position Tracking (env 0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.legend(ncol=3, fontsize=7)
    ax.grid(True, alpha=0.3)

    # Panel 2: Moving XYZ tracking (or yaw tracking if only one scenario)
    ax = axes[0, 1]
    if "moving" in trajectories:
        tr_m = trajectories["moving"]
        for i, label in enumerate(("x", "y", "z")):
            ax.plot(tr_m["t"], tr_m["pos"][:, i], label=f"drone_{label}")
            ax.plot(tr_m["t"], tr_m["target_pos"][:, i], linestyle="--", alpha=0.8, label=f"target_{label}")
        ax.set_title("Moving Target Position Tracking (env 0)")
        ax.set_ylabel("Position (m)")
        ax.legend(ncol=3, fontsize=7)
    else:
        ax.plot(tr_p["t"], tr_p["yaw_deg"], label="drone_yaw")
        ax.plot(tr_p["t"], tr_p["target_yaw_deg"], linestyle="--", label="target_yaw")
        ax.set_title(f"{primary_key.capitalize()} Yaw Tracking (env 0)")
        ax.set_ylabel("Yaw (deg)")
        ax.legend(fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.3)

    # Panel 3: Position & Yaw Error over time
    ax = axes[1, 0]
    for name, tr in trajectories.items():
        ax.plot(tr["t"], tr["pos_err_m"], label=f"{name} pos_err (m)")
    ax.set_title("Position Tracking Error (env 0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: Commanded CTBR [wx, wy, wz] on left axis, thrust [0, 1] on right twin axis
    ax = axes[1, 1]
    tr_cmd = trajectories.get("moving", tr_p)
    rate_lines = []
    for i, label in enumerate(("wx (rad/s)", "wy (rad/s)", "wz (rad/s)")):
        rate_lines.extend(ax.plot(tr_cmd["t"], tr_cmd["ctbr"][:, i], label=label))
    ax.set_title("Commanded FLU CTBR Actions (env 0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Body Rate (rad/s)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    thrust_series = tr_cmd["ctbr"][:, 3]
    thrust_lines = ax2.plot(
        tr_cmd["t"],
        thrust_series,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label="thrust [0,1]",
    )
    ax2.set_ylabel("Normalized Thrust [0, 1]", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    if thrust_series.size > 0:
        t_min = float(np.min(thrust_series))
        t_max = float(np.max(thrust_series))
        pad = max(0.05, 0.25 * (t_max - t_min))
        lo = max(0.0, t_min - pad)
        hi = min(1.0, max(t_max + pad, lo + 0.15))
        ax2.set_ylim(lo, hi)

    all_lines = rate_lines + thrust_lines
    all_labels = [line.get_label() for line in all_lines]
    ax.legend(all_lines, all_labels, ncol=2, fontsize=8, loc="upper right")

    # Panel 5: Primary scenario Roll / Pitch / Yaw attitude angles (deg)
    ax = axes[2, 0]
    if "rpy_deg" in tr_p and tr_p["rpy_deg"].size > 0:
        ax.plot(tr_p["t"], tr_p["rpy_deg"][:, 0], label="roll (deg)")
        ax.plot(tr_p["t"], tr_p["rpy_deg"][:, 1], label="pitch (deg)")
    ax.set_title(f"{primary_key.capitalize()} Attitude Roll / Pitch (env 0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 6: Secondary scenario Roll / Pitch (or Yaw tracking if single scenario)
    ax = axes[2, 1]
    if "moving" in trajectories and "rpy_deg" in trajectories["moving"] and trajectories["moving"]["rpy_deg"].size > 0:
        tr_m = trajectories["moving"]
        ax.plot(tr_m["t"], tr_m["rpy_deg"][:, 0], label="roll (deg)")
        ax.plot(tr_m["t"], tr_m["rpy_deg"][:, 1], label="pitch (deg)")
        ax.set_title("Moving Attitude Roll / Pitch (env 0)")
        ax.set_ylabel("Angle (deg)")
        ax.legend(fontsize=8)
    else:
        ax.plot(tr_p["t"], tr_p["yaw_deg"], label="drone_yaw")
        ax.plot(tr_p["t"], tr_p["target_yaw_deg"], linestyle="--", label="target_yaw")
        ax.set_title(f"{primary_key.capitalize()} Yaw Tracking (env 0)")
        ax.set_ylabel("Yaw (deg)")
        ax.legend(fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Quadrotor_RL Deterministic Evaluation Diagnostics", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(str(out_png))
    plt.close(fig)
    return out_png


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic evaluation for Quadrotor_RL across static and moving 4-DoF targets."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to the RSL-RL .pt checkpoint file.",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="Optional path to an exported .onnx policy for closed-loop ONNXRuntime evaluation.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("baseline", "dr", "full"),
        default=None,
        help="Evaluation physics/DR mode (defaults to YAML mode or 'full').",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional environment YAML config.",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=16,
        help="Number of parallel evaluation environments (default: 16).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Number of 50 Hz RL steps per scenario (default: 300 = 6.0 s).",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=None,
        help="Optional episode count hint (maps to steps if specified).",
    )
    parser.add_argument(
        "--task_mode",
        type=str,
        choices=("both", "static", "moving", "hybrid"),
        default="both",
        help="Evaluation task suite: 'both' runs static + moving (default: both).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic evaluation seed (default: 42).",
    )
    parser.add_argument(
        "--output_dir",
        "--output",
        "--log_dir",
        dest="output_dir",
        type=Path,
        default=None,
        help="Directory to write JSON summary and trajectory PNG plots.",
    )
    parser.add_argument(
        "--dr_ramp_steps",
        type=int,
        default=0,
        help="DR ramp steps during evaluation (default: 0 for immediate full DR).",
    )
    parser.add_argument(
        "--enable_delay",
        action="store_true",
        default=False,
        help="Force-enable action delay even in baseline mode.",
    )
    parser.add_argument(
        "--disable_delay",
        action="store_true",
        default=False,
        help="Force-disable action delay (0 ms) even in dr/full mode.",
    )
    parser.add_argument(
        "--delay_steps",
        type=int,
        default=None,
        help="Force an exact fixed action delay in 200 Hz physics steps (0..9, i.e. 0..45 ms).",
    )
    parser.add_argument(
        "--disable_wind",
        action="store_true",
        default=False,
        help="Force-disable OU wind disturbance during evaluation.",
    )
    parser.add_argument(
        "--disable_noise",
        action="store_true",
        default=False,
        help="Force-disable actor sensor observation noise during evaluation.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run Isaac Sim headless without GUI.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        default=False,
        help="Pace simulation at 1x real-time (dt_policy) for GUI viewing.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Simulation device (default: cuda:0).",
    )
    return parser.parse_args(argv)


def validate_cli_args(args: argparse.Namespace) -> tuple[str, Path]:
    if args.checkpoint is None and args.onnx is None:
        raise ValueError("Must specify either --checkpoint <path.pt> or --onnx <path.onnx>.")
    if args.num_envs <= 0:
        raise ValueError(f"--num_envs must be >= 1, got {args.num_envs}")
    if args.steps <= 0:
        raise ValueError(f"--steps must be >= 1, got {args.steps}")
    if args.dr_ramp_steps < 0:
        raise ValueError(f"--dr_ramp_steps must be >= 0, got {args.dr_ramp_steps}")

    if args.checkpoint is not None:
        _validate_checkpoint_file(_resolve_repo_path(args.checkpoint))
    if args.onnx is not None:
        onnx_path = _resolve_repo_path(args.onnx)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {args.onnx}")

    if args.config is not None:
        cfg_path = _resolve_repo_path(args.config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config YAML not found: {args.config}")
        yaml_data = load_yaml_config(cfg_path)
        resolved_mode = args.mode or str(yaml_data.get("mode", "full"))
        if resolved_mode not in ("baseline", "dr", "full"):
            raise ValueError(f"Invalid mode '{resolved_mode}' in {cfg_path}")
        return resolved_mode, cfg_path

    resolved_mode = args.mode or "full"
    cfg_path = REPO_ROOT / "configs" / "env" / f"{resolved_mode}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Default config YAML not found: {cfg_path}")
    return resolved_mode, cfg_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        resolved_mode, cfg_path = validate_cli_args(args)
        yaml_data = load_yaml_config(cfg_path)
    except Exception as exc:
        print(f"[eval] Argument/checkpoint error: {exc}", file=sys.stderr)
        return 1

    # Load policy on CPU before launching Kit so any structural checkpoint error fails fast
    actor_pt = None
    onnx_session = None
    try:
        if args.onnx is not None:
            import onnxruntime as ort

            onnx_path = _resolve_repo_path(args.onnx)
            onnx_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        else:
            assert args.checkpoint is not None
            ckpt_path = _resolve_repo_path(args.checkpoint)
            actor_pt, _obs_dim, _act_dim = load_rsl_rl_actor_from_checkpoint(ckpt_path)
    except Exception as exc:
        print(f"[eval] Policy load error: {exc}", file=sys.stderr)
        return 1

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    from isaaclab.app import AppLauncher

    saved_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]
        launcher_kwargs: dict[str, Any] = {
            "headless": bool(args.headless),
            "device": str(args.device),
        }
        if not args.headless:
            launcher_kwargs["visualizer"] = "kit"
        app_launcher = AppLauncher(**launcher_kwargs)
    finally:
        sys.argv = saved_argv
    simulation_app = app_launcher.app

    env = None
    try:
        from quadrotor_rl.envs import QuadrotorEnv, QuadrotorEnvCfg

        if hasattr(QuadrotorEnvCfg, "from_mode"):
            env_cfg = QuadrotorEnvCfg.from_mode(resolved_mode)
        else:
            env_cfg = QuadrotorEnvCfg(mode=resolved_mode)

        apply_yaml_to_env_cfg(env_cfg, yaml_data)
        env_cfg.mode = resolved_mode
        env_cfg.scene.num_envs = int(args.num_envs)
        if hasattr(env_cfg, "num_envs"):
            env_cfg.num_envs = int(args.num_envs)
        if hasattr(env_cfg, "dr_ramp_steps"):
            env_cfg.dr_ramp_steps = int(args.dr_ramp_steps)
        if hasattr(env_cfg, "seed"):
            env_cfg.seed = int(args.seed)
        if args.disable_delay:
            env_cfg.enable_action_delay = False
            env_cfg.baseline_action_delay_steps = 0
        elif args.delay_steps is not None:
            d = int(args.delay_steps)
            env_cfg.enable_action_delay = d > 0
            env_cfg.action_delay_steps_range = (d, d)
            env_cfg.baseline_action_delay_steps = d
        elif args.enable_delay:
            env_cfg.enable_action_delay = True
            if env_cfg.action_delay_steps_range == (0, 0):
                env_cfg.action_delay_steps_range = (1, 5)
        if args.disable_wind:
            env_cfg.enable_wind = False
        if args.disable_noise:
            env_cfg.enable_obs_noise = False

        env = QuadrotorEnv(cfg=env_cfg)
        if actor_pt is not None:
            actor_pt = actor_pt.to(device=env.device).eval()

        scenarios = ["static", "moving"] if args.task_mode == "both" else [args.task_mode]
        steps_per_scenario = int(args.steps)
        if args.num_episodes is not None and args.num_episodes > 0:
            ep_steps = int(round(float(getattr(env_cfg, "episode_length_s", 12.0)) / float(getattr(env, "step_dt", 0.02))))
            steps_per_scenario = max(steps_per_scenario, ep_steps * max(1, math.ceil(args.num_episodes / args.num_envs)))

        scenario_metrics: dict[str, dict[str, Any]] = {}
        trajectories: dict[str, dict[str, np.ndarray]] = {}
        for idx, scen in enumerate(scenarios):
            m, tr = evaluate_scenario(
                env=env,
                scenario_name=scen,
                steps=steps_per_scenario,
                seed=int(args.seed) + idx * 1009,
                actor_pt=actor_pt,
                onnx_session=onnx_session,
                realtime=bool(args.realtime),
            )
            scenario_metrics[scen] = m
            trajectories[scen] = tr

        total_timeouts = sum(m["timeout_count"] for m in scenario_metrics.values())
        total_crashes = sum(m["crash_count"] for m in scenario_metrics.values())
        total_eps = max(1, total_timeouts + total_crashes)
        overall_timeout_rate = float(total_timeouts) / float(total_eps)
        overall_crash_rate = float(total_crashes) / float(total_eps)
        overall_pos_rmse = float(np.mean([m["pos_rmse_m"] for m in scenario_metrics.values()]))
        overall_yaw_deg = float(np.mean([m["mean_yaw_error_deg"] for m in scenario_metrics.values()]))
        overall_delta_rate = float(np.mean([m["mean_action_delta_rate_rad_s"] for m in scenario_metrics.values()]))
        overall_delta_thrust = float(np.mean([m["mean_action_delta_thrust"] for m in scenario_metrics.values()]))
        overall_rms_rate = float(np.mean([m["rms_rate_cmd_rad_s"] for m in scenario_metrics.values()]))
        overall_rail_sat = float(np.mean([m["rail_saturation_frac"] for m in scenario_metrics.values()]))
        overall_steady_tilt_std = float(np.mean([m["steady_tilt_std_deg"] for m in scenario_metrics.values()]))
        overall_steady_rp_omega = float(np.mean([m["steady_rp_omega_rms_rad_s"] for m in scenario_metrics.values()]))
        overall_steady_omega = float(np.mean([m["steady_omega_rms_rad_s"] for m in scenario_metrics.values()]))
        overall_steady_pos_err = float(np.mean([m["steady_pos_error_m"] for m in scenario_metrics.values()]))
        first_dr = next(iter(scenario_metrics.values())).get("active_dr", {})

        output_dir = (args.output_dir or (REPO_ROOT / "logs" / "eval")).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_png = save_eval_trajectory_plots(trajectories, output_dir)

        summary: dict[str, Any] = {
            "checkpoint_path": str(args.checkpoint) if args.checkpoint is not None else None,
            "onnx_path": str(args.onnx) if args.onnx is not None else None,
            "mode": resolved_mode,
            "seed": int(args.seed),
            "num_envs": int(args.num_envs),
            "steps_per_scenario": steps_per_scenario,
            "active_dr": first_dr,
            "timeout_rate": overall_timeout_rate,
            "survival_rate": overall_timeout_rate,
            "crash_rate": overall_crash_rate,
            "overall_pos_rmse_m": overall_pos_rmse,
            "overall_steady_pos_error_m": overall_steady_pos_err,
            "overall_steady_tilt_std_deg": overall_steady_tilt_std,
            "overall_steady_rp_omega_rms_rad_s": overall_steady_rp_omega,
            "overall_steady_omega_rms_rad_s": overall_steady_omega,
            "overall_mean_yaw_error_deg": overall_yaw_deg,
            "mean_action_delta_rate_rad_s": overall_delta_rate,
            "mean_action_delta_thrust": overall_delta_thrust,
            "rms_rate_cmd_rad_s": overall_rms_rate,
            "rail_saturation_frac": overall_rail_sat,
            "overall_mean_action_delta_rate_rad_s": overall_delta_rate,
            "overall_mean_action_delta_thrust": overall_delta_thrust,
            "overall_rms_rate_cmd_rad_s": overall_rms_rate,
            "overall_rail_saturation_frac": overall_rail_sat,
            "plot_path": str(plot_png),
        }
        for scen, m in scenario_metrics.items():
            summary[scen] = m

        summary_path = output_dir / "eval_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(
            f"[eval] Active DR | dr={first_dr.get('enable_domain_randomization')} "
            f"delay={first_dr.get('action_delay_ms_min', 0.0):.0f}-{first_dr.get('action_delay_ms_max', 0.0):.0f}ms "
            f"(mean={first_dr.get('action_delay_ms_mean', 0.0):.1f}ms) | "
            f"mass={first_dr.get('mass_kg_min', 0.0):.2f}-{first_dr.get('mass_kg_max', 0.0):.2f}kg | "
            f"tg={first_dr.get('thrust_gain_min', 1.0):.2f}-{first_dr.get('thrust_gain_max', 1.0):.2f} | "
            f"wind_max={first_dr.get('wind_sigma_max_n', 0.0):.2f}N | noise={first_dr.get('enable_obs_noise')}"
        )
        print(
            f"[eval] Done | mode={resolved_mode} | survival={overall_timeout_rate * 100:.1f}% | "
            f"pos_rmse={overall_pos_rmse:.3f} m (steady={overall_steady_pos_err:.3f} m) | "
            f"yaw_err={overall_yaw_deg:.2f} deg | "
            f"steady_tilt_std={overall_steady_tilt_std:.2f} deg | "
            f"steady_rp_w_rms={overall_steady_rp_omega:.3f} rad/s | "
            f"d_rate={overall_delta_rate:.3f} rad/s | d_thr={overall_delta_thrust:.4f} | "
            f"rms_rate={overall_rms_rate:.3f} rad/s | sat={overall_rail_sat * 100:.1f}% | "
            f"json={summary_path} | plot={plot_png}"
        )
        return 0
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            simulation_app.close()
        except SystemExit:
            pass
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
