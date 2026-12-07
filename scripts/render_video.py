#!/usr/bin/env python3
"""Render a 3D flight simulation MP4 video for a trained quadrotor RL policy.

Runs the environment headlessly (no RTX shader compilation hang), records the full
3D quadrotor pose, target pose, and CTBR commands at 50 Hz, and renders a
real-time 3D X-frame animation with trajectory trails and telemetry HUD.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as anim
import matplotlib.pyplot as plt
import numpy as np
import torch

from export_onnx import load_rsl_rl_actor_from_checkpoint
from quadrotor_rl.dynamics import action_to_ctbr, ctbr_to_raw_action
from quadrotor_rl.utils.math_utils import wrap_angle_pi, yaw_from_quat_xyzw
from train import _resolve_repo_path, apply_yaml_to_env_cfg, load_yaml_config


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 3D flight MP4 for quadrotor RL policy.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--onnx", type=Path, default=None, help="Path to exported .onnx policy.")
    parser.add_argument("--mode", type=str, choices=("baseline", "dr", "full"), default="full")
    parser.add_argument("--task_mode", type=str, choices=("static", "moving", "hybrid"), default="moving")
    parser.add_argument("--steps", type=int, default=600, help="Simulation steps at 50 Hz (default: 600 = 12s).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "logs" / "train_5060_full" / "sim_3d.mp4",
        help="Output MP4 path.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checkpoint is None and args.onnx is None:
        print("[render_video] Must specify --checkpoint or --onnx.", file=sys.stderr)
        return 1

    cfg_path = REPO_ROOT / "configs" / "env" / f"{args.mode}.yaml"
    yaml_data = load_yaml_config(cfg_path)

    actor_pt = None
    onnx_session = None
    if args.onnx is not None:
        import onnxruntime as ort

        onnx_session = ort.InferenceSession(str(_resolve_repo_path(args.onnx)), providers=["CPUExecutionProvider"])
    else:
        assert args.checkpoint is not None
        actor_pt, _obs_dim, _act_dim = load_rsl_rl_actor_from_checkpoint(_resolve_repo_path(args.checkpoint))

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    saved_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]
        app_launcher = AppLauncher(headless=True, device=str(args.device))
    finally:
        sys.argv = saved_argv
    simulation_app = app_launcher.app

    pos_hist: list[np.ndarray] = []
    quat_hist: list[np.ndarray] = []
    tgt_hist: list[np.ndarray] = []
    tgt_yaw_hist: list[float] = []
    pos_err_hist: list[float] = []
    yaw_err_hist: list[float] = []
    ctbr_hist: list[np.ndarray] = []
    dt_policy = 0.02

    env = None
    try:
        from quadrotor_rl.envs import QuadrotorEnv, QuadrotorEnvCfg

        env_cfg = QuadrotorEnvCfg.from_mode(args.mode) if hasattr(QuadrotorEnvCfg, "from_mode") else QuadrotorEnvCfg(mode=args.mode)
        apply_yaml_to_env_cfg(env_cfg, yaml_data)
        env_cfg.mode = args.mode
        env_cfg.task_mode = args.task_mode
        env_cfg.scene.num_envs = 1
        if hasattr(env_cfg, "num_envs"):
            env_cfg.num_envs = 1
        if hasattr(env_cfg, "dr_ramp_steps"):
            env_cfg.dr_ramp_steps = 0
        if hasattr(env_cfg, "seed"):
            env_cfg.seed = int(args.seed)

        env = QuadrotorEnv(cfg=env_cfg)
        if actor_pt is not None:
            actor_pt = actor_pt.to(device=env.device).eval()

        obs, _ = env.reset(seed=int(args.seed))
        drone = env.drone if hasattr(env, "drone") else env.scene["drone"]
        dt_policy = float(getattr(env, "step_dt", 0.02))
        max_rate = float(getattr(env.cfg, "max_rate", 3.0))
        thrust_mapping = str(getattr(env.cfg, "thrust_mapping", "cubic"))
        in_name = onnx_session.get_inputs()[0].name if onnx_session is not None else None

        for _ in range(int(args.steps)):
            obs_pol = obs["policy"]
            if onnx_session is not None:
                obs_np = obs_pol.detach().cpu().numpy().astype(np.float32)
                ctbr_np = np.asarray(onnx_session.run(None, {in_name: obs_np})[0], dtype=np.float32)
                ctbr_t = torch.from_numpy(ctbr_np).to(device=env.device, dtype=torch.float32)
                raw_act = ctbr_to_raw_action(ctbr_t, max_rate=max_rate, thrust_mapping=thrust_mapping)
            else:
                assert actor_pt is not None
                with torch.no_grad():
                    raw_act = actor_pt(obs_pol)
                ctbr_t = action_to_ctbr(raw_act, max_rate=max_rate, thrust_mapping=thrust_mapping)

            pos_l = (drone.data.root_link_pos_w.torch[0] - env.scene.env_origins[0]).detach().cpu().numpy().copy()
            quat_xyzw = drone.data.root_link_quat_w.torch[0].detach().cpu().numpy().copy()
            yaw_rad = float(yaw_from_quat_xyzw(drone.data.root_link_quat_w.torch)[0].item())

            tgt_l = (env.target_pos_w[0] - env.scene.env_origins[0]).detach().cpu().numpy().copy()
            tgt_yaw = float(env.target_yaw[0].item())
            p_err = float(np.linalg.norm(tgt_l - pos_l))
            y_err = float(abs(math.degrees(float(wrap_angle_pi(env.target_yaw - yaw_from_quat_xyzw(drone.data.root_link_quat_w.torch))[0].item()))))

            pos_hist.append(pos_l)
            quat_hist.append(quat_xyzw)
            tgt_hist.append(tgt_l)
            tgt_yaw_hist.append(tgt_yaw)
            pos_err_hist.append(p_err)
            yaw_err_hist.append(y_err)
            ctbr_hist.append(ctbr_t[0].detach().cpu().numpy().copy())

            obs, _rew, _term, _trunc, _extras = env.step(raw_act)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    pos_arr = np.asarray(pos_hist)
    tgt_arr = np.asarray(tgt_hist)
    all_pts = np.vstack([pos_arr, tgt_arr])
    pad = 0.8
    xlim = (float(all_pts[:, 0].min() - pad), float(all_pts[:, 0].max() + pad))
    ylim = (float(all_pts[:, 1].min() - pad), float(all_pts[:, 1].max() + pad))
    zlim = (0.0, float(max(2.5, all_pts[:, 2].max() + pad)))

    # Downsample 50 Hz -> 25 fps (stride=2) for 1x real-time playback
    stride = 2
    frame_indices = list(range(0, len(pos_hist), stride))

    fig = plt.figure(figsize=(10, 7.5), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"Quadrotor 3D Simulation ({args.task_mode} | mode={args.mode})")

    (trail_drone,) = ax.plot([], [], [], color="#1f77b4", lw=2.0, label="Drone Trajectory")
    (trail_tgt,) = ax.plot([], [], [], color="#d62728", lw=1.5, ls="--", alpha=0.8, label="Target Trajectory")
    (arm1_line,) = ax.plot([], [], [], color="#222222", lw=3.0)
    (arm2_line,) = ax.plot([], [], [], color="#222222", lw=3.0)
    (fwd_line,) = ax.plot([], [], [], color="#2ca02c", lw=2.5, label="Drone Heading (+X)")
    (tgt_pt,) = ax.plot([], [], [], "o", color="#d62728", ms=9, label="Target Position")
    (tgt_yaw_line,) = ax.plot([], [], [], color="#ff7f0e", lw=2.0, label="Target Heading")
    hud = ax.text2D(0.02, 0.96, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9.5,
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.82))
    ax.legend(loc="upper right", fontsize=8.5)

    arm_len = 0.28
    a_diag = arm_len / math.sqrt(2.0)
    b_fl = np.array([a_diag, a_diag, 0.0])
    b_fr = np.array([a_diag, -a_diag, 0.0])
    b_rl = np.array([-a_diag, a_diag, 0.0])
    b_rr = np.array([-a_diag, -a_diag, 0.0])
    b_fwd = np.array([0.42, 0.0, 0.0])

    def update(frame_i: int):
        k = frame_indices[frame_i]
        p = pos_arr[k]
        t_p = tgt_arr[k]
        R = _quat_xyzw_to_rotmat(quat_hist[k])

        trail_drone.set_data(pos_arr[: k + 1, 0], pos_arr[: k + 1, 1])
        trail_drone.set_3d_properties(pos_arr[: k + 1, 2])
        trail_tgt.set_data(tgt_arr[: k + 1, 0], tgt_arr[: k + 1, 1])
        trail_tgt.set_3d_properties(tgt_arr[: k + 1, 2])

        p_fl = p + R @ b_fl
        p_rr = p + R @ b_rr
        p_fr = p + R @ b_fr
        p_rl = p + R @ b_rl
        p_fwd = p + R @ b_fwd

        arm1_line.set_data([p_fl[0], p_rr[0]], [p_fl[1], p_rr[1]])
        arm1_line.set_3d_properties([p_fl[2], p_rr[2]])
        arm2_line.set_data([p_fr[0], p_rl[0]], [p_fr[1], p_rl[1]])
        arm2_line.set_3d_properties([p_fr[2], p_rl[2]])
        fwd_line.set_data([p[0], p_fwd[0]], [p[1], p_fwd[1]])
        fwd_line.set_3d_properties([p[2], p_fwd[2]])

        tgt_pt.set_data([t_p[0]], [t_p[1]])
        tgt_pt.set_3d_properties([t_p[2]])
        ty = tgt_yaw_hist[k]
        t_tip = t_p + np.array([0.38 * math.cos(ty), 0.38 * math.sin(ty), 0.0])
        tgt_yaw_line.set_data([t_p[0], t_tip[0]], [t_p[1], t_tip[1]])
        tgt_yaw_line.set_3d_properties([t_p[2], t_tip[2]])

        c = ctbr_hist[k]
        hud.set_text(
            f"t = {k * dt_policy:5.2f} s\n"
            f"pos_err = {pos_err_hist[k]:.3f} m\n"
            f"yaw_err = {yaw_err_hist[k]:.1f} deg\n"
            f"thrust  = {c[3]:.3f}\n"
            f"rates   = [{c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f}]"
        )
        return trail_drone, trail_tgt, arm1_line, arm2_line, fwd_line, tgt_pt, tgt_yaw_line, hud

    out_path = _resolve_repo_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani = anim.FuncAnimation(fig, update, frames=len(frame_indices), interval=40, blit=False)
    writer = anim.FFMpegWriter(fps=25, bitrate=2400)
    ani.save(str(out_path), writer=writer)
    plt.close(fig)
    print(f"[render_video] Saved 3D simulation video to: {out_path}", flush=True)
    simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
