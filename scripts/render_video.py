#!/usr/bin/env python3
"""Render a 3D flight simulation MP4 video for a trained Haique27 RL policy.

Supports two rendering backends:
  - ``rtx`` (default): Headless Isaac Sim 6.2 RTX 3D camera rendering with
    high-detail URDF proxy materials, spinning rotor blades, 1 m arena floor grid,
    glowing target sphere + altitude drop-pole + +X yaw heading cone, 3D trail
    beads, smooth cinematic follow camera, and live OpenCV telemetry HUD (including
    live wind/disturbance compass, force-push alert banner, 4D CTBR action bars,
    and rolling 3D position error plot).
  - ``mpl``: Lightweight Matplotlib Axes3D wireframe renderer fallback.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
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

from export_onnx import load_rsl_rl_actor_from_checkpoint
from haique27_rl.dynamics import action_to_ctbr, ctbr_to_raw_action
from haique27_rl.utils.math_utils import quat_apply_inverse_xyzw, quat_xyzw_to_wxyz, wrap_angle_pi, yaw_from_quat_xyzw
from train import _resolve_repo_path, apply_yaml_to_env_cfg, load_yaml_config


def _find_ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:
        raise FileNotFoundError("Could not locate 'ffmpeg' in PATH or via imageio_ffmpeg.") from exc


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


def _make_mat(
    stage: Any,
    path: str,
    rgb_c: tuple[float, float, float],
    rough: float = 0.35,
    metal: float = 0.2,
    emissive: tuple[float, float, float] | None = None,
    opacity: float = 1.0,
) -> Any:
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb_c))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    if opacity < 0.999:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _build_haique27_visual(stage: Any, root_path: str, mats: dict[str, Any]) -> tuple[Any, Any, list[Any]]:
    """Build detailed 1:1 Haique27 URDF USD proxy with spinning propeller blade bars."""
    from pxr import Gf, UsdGeom, UsdShade

    root = UsdGeom.Xform.Define(stage, root_path)
    t_op = root.AddTranslateOp()
    o_op = root.AddOrientOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, 1.5))
    o_op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    def add_box(name: str, pos: tuple[float, float, float], size: tuple[float, float, float], yaw_deg: float, mat_k: str) -> None:
        c = UsdGeom.Cube.Define(stage, f"{root_path}/{name}")
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if abs(yaw_deg) > 1e-6:
            xf.AddRotateZOp().Set(float(yaw_deg))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI(c).Bind(mats[mat_k])

    def add_cyl(name: str, pos: tuple[float, float, float], r: float, h: float, mat_k: str) -> None:
        c = UsdGeom.Cylinder.Define(stage, f"{root_path}/{name}")
        c.CreateRadiusAttr(float(r))
        c.CreateHeightAttr(float(h))
        c.CreateAxisAttr("Z")
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdShade.MaterialBindingAPI(c).Bind(mats[mat_k])

    add_box("plate", (0.0, 0.0, -0.004), (0.21, 0.08, 0.028), 0.0, "carbon")
    arms = [
        (0.052149, 0.052149, 45.0),
        (0.052149, -0.052149, -45.0),
        (-0.052149, 0.052149, -45.0),
        (-0.052149, -0.052149, 45.0),
    ]
    for idx, (ax, ay, yd) in enumerate(arms):
        add_box(f"arm_{idx}", (ax, ay, -0.004), (0.165, 0.022, 0.006), yd, "carbon")

    prop_rot_ops: list[Any] = []
    motors = [
        (0.104298, 0.104298, "prop_f"),
        (0.104298, -0.104298, "prop_f"),
        (-0.104298, 0.104298, "prop_r"),
        (-0.104298, -0.104298, "prop_r"),
    ]
    for idx, (mx, my, mk) in enumerate(motors):
        add_cyl(f"mot_{idx}", (mx, my, 0.015), 0.0175, 0.032, "titanium")
        add_cyl(f"prop_disc_{idx}", (mx, my, 0.030), 0.0889, 0.004, mk)
        b = UsdGeom.Cube.Define(stage, f"{root_path}/blade_{idx}")
        b.CreateSizeAttr(1.0)
        bxf = UsdGeom.Xformable(b)
        bxf.AddTranslateOp().Set(Gf.Vec3d(mx, my, 0.034))
        rop = bxf.AddRotateZOp()
        rop.Set(float(idx * 45.0))
        bxf.AddScaleOp().Set(Gf.Vec3f(0.175, 0.014, 0.003))
        UsdShade.MaterialBindingAPI(b).Bind(mats["carbon"])
        prop_rot_ops.append(rop)

    add_box("stack", (0.0, 0.0, 0.006), (0.048, 0.048, 0.022), 0.0, "gold")
    add_box("jetson", (0.016016, 0.0, 0.038), (0.105, 0.082, 0.034), 0.0, "jetson")
    add_cyl("gps_mast", (-0.055, 0.0, 0.055), 0.006, 0.045, "gps")
    add_cyl("gps_puck", (-0.055, 0.0, 0.082), 0.022, 0.014, "gps")
    add_box("battery", (-0.002264, 0.0, -0.026140), (0.138, 0.046, 0.044), 0.0, "battery")
    return t_op, o_op, prop_rot_ops


def _draw_hud(
    frame_rgb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    t_s: float,
    dur_s: float,
    pos_err: float,
    z_err: float,
    yaw_err_deg: float,
    spd: float,
    wp_label: str | None,
    ctbr: np.ndarray,
    max_rate: float,
    wind_w: np.ndarray,
    push_active: bool,
    push_mag: float,
    err_hist: list[float],
) -> np.ndarray:
    """Overlay crisp telemetry HUD, wind vector compass, 4D CTBR bars, and rolling error chart."""
    import cv2

    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    def blend_rect(x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], alpha: float = 0.68) -> None:
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)

    # 1. Top title banner
    blend_rect(0, 0, W, 64, (18, 22, 28), 0.78)
    cv2.putText(img, title, (18, 28), font, 0.70, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (18, 52), font, 0.46, (180, 200, 220), 1, cv2.LINE_AA)
    cv2.putText(img, f"t = {t_s:5.2f}s / {dur_s:4.1f}s", (W - 220, 36), font, 0.65, (110, 240, 180), 2, cv2.LINE_AA)

    # 2. Top-left telemetry card
    blend_rect(14, 76, 405, 198, (16, 20, 26), 0.74)
    cv2.rectangle(img, (14, 76), (405, 198), (70, 85, 105), 1)
    cv2.circle(img, (32, 100), 7, (35, 155, 255), -1)
    cv2.putText(img, "HaiQueV6 End-to-End 50Hz CTBR", (48, 105), font, 0.54, (80, 195, 255), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"3D Err: {pos_err:5.3f}m | Z: {z_err:5.3f}m | v: {spd:4.2f}m/s",
        (26, 132),
        font,
        0.45,
        (235, 242, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"Yaw Err: {yaw_err_deg:5.1f} deg | Thrust: {ctbr[3]:5.3f}",
        (26, 156),
        font,
        0.44,
        (205, 218, 232),
        1,
        cv2.LINE_AA,
    )
    info_line = wp_label if wp_label else "Green Sphere + Cone = Target Pose"
    cv2.circle(img, (32, 179), 5, (90, 245, 110), -1)
    cv2.putText(img, info_line, (46, 183), font, 0.41, (145, 245, 165), 1, cv2.LINE_AA)

    # 3. Top-right Live Wind & Disturbance Compass
    wx0, wy0, wx1, wy1 = W - 290, 76, W - 14, 182
    blend_rect(wx0, wy0, wx1, wy1, (16, 20, 26), 0.74)
    cv2.rectangle(img, (wx0, wy0), (wx1, wy1), (70, 85, 105), 1)
    cv2.putText(img, "LIVE WIND DISTURBANCE", (wx0 + 10, wy0 + 20), font, 0.43, (210, 225, 240), 1, cv2.LINE_AA)
    f_mag = float(np.linalg.norm(wind_w))
    cv2.putText(img, f"|F| = {f_mag:4.2f} N", (wx0 + 10, wy0 + 44), font, 0.54, (80, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"Fx={wind_w[0]:+.2f} N", (wx0 + 10, wy0 + 66), font, 0.39, (195, 210, 225), 1, cv2.LINE_AA)
    cv2.putText(img, f"Fy={wind_w[1]:+.2f} N", (wx0 + 10, wy0 + 83), font, 0.39, (195, 210, 225), 1, cv2.LINE_AA)
    cv2.putText(img, f"Fz={wind_w[2]:+.2f} N", (wx0 + 10, wy0 + 100), font, 0.39, (195, 210, 225), 1, cv2.LINE_AA)

    ccx, ccy, cr = wx1 - 48, wy0 + 60, 28
    cv2.circle(img, (ccx, ccy), cr, (55, 68, 84), 1, cv2.LINE_AA)
    cv2.putText(img, "+X", (ccx + cr - 8, ccy - cr + 4), font, 0.34, (150, 165, 180), 1, cv2.LINE_AA)
    if f_mag > 0.05:
        xy_len = max(1e-6, math.hypot(float(wind_w[0]), float(wind_w[1])))
        arrow_len = min(cr - 3, 6.0 + 4.5 * xy_len)
        ux = float(wind_w[0]) / xy_len
        uy = -float(wind_w[1]) / xy_len  # screen +Y is down
        ex, ey = int(ccx + arrow_len * ux), int(ccy + arrow_len * uy)
        cv2.arrowedLine(img, (ccx, ccy), (ex, ey), (60, 215, 255), 2, cv2.LINE_AA, tipLength=0.32)

    # 4. Force push / strong gust alert banner
    if push_active:
        msg = f" ! FORCE PUSH: {push_mag:.1f} N ! "
        tw = int(len(msg) * 11.5)
        cx = W // 2
        blend_rect(cx - tw // 2, 78, cx + tw // 2, 116, (25, 30, 210), 0.86)
        cv2.rectangle(img, (cx - tw // 2, 78), (cx + tw // 2, 116), (90, 120, 255), 2)
        cv2.putText(img, msg, (cx - tw // 2 + 12, 104), font, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

    # 5. Bottom-left 4D CTBR Command Bars
    bx0, by0, bx1, by1 = 14, H - 148, 304, H - 14
    blend_rect(bx0, by0, bx1, by1, (16, 20, 26), 0.72)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (70, 85, 105), 1)
    cv2.putText(img, "50Hz CTBR Command (Exec)", (bx0 + 10, by0 + 22), font, 0.45, (210, 225, 240), 1, cv2.LINE_AA)
    labels = ["wx (Roll)", "wy (Pitch)", "wz (Yaw)", "T (Thrust)"]
    norms = [
        float(np.clip(ctbr[0] / max(max_rate, 1e-6), -1.0, 1.0)),
        float(np.clip(ctbr[1] / max(max_rate, 1e-6), -1.0, 1.0)),
        float(np.clip(ctbr[2] / max(max_rate, 1e-6), -1.0, 1.0)),
        float(np.clip(ctbr[3], 0.0, 1.0)),
    ]
    bar_cx = bx0 + 195
    bar_half = 80
    for i, (lbl, val) in enumerate(zip(labels, norms)):
        yy = by0 + 46 + i * 23
        cv2.putText(img, lbl, (bx0 + 10, yy + 4), font, 0.39, (195, 210, 225), 1, cv2.LINE_AA)
        if i < 3:
            cv2.rectangle(img, (bar_cx - bar_half, yy - 7), (bar_cx + bar_half, yy + 7), (45, 55, 68), -1)
            cv2.line(img, (bar_cx, yy - 8), (bar_cx, yy + 8), (140, 155, 170), 1)
            px = int(bar_cx + val * bar_half)
            cv2.rectangle(img, (min(bar_cx, px), yy - 6), (max(bar_cx, px), yy + 6), (50, 165, 255), -1)
        else:
            x_left = bar_cx - bar_half
            cv2.rectangle(img, (x_left, yy - 7), (bar_cx + bar_half, yy + 7), (45, 55, 68), -1)
            px = int(x_left + val * (2 * bar_half))
            cv2.rectangle(img, (x_left, yy - 6), (px, yy + 6), (60, 215, 120), -1)

    # 6. Bottom-right Live Scrolling 3D Position Error Plot
    px0, py0, px1, py1 = W - 360, H - 165, W - 14, H - 14
    blend_rect(px0, py0, px1, py1, (16, 20, 26), 0.72)
    cv2.rectangle(img, (px0, py0), (px1, py1), (70, 85, 105), 1)
    cv2.putText(img, "Live 3D Position Error (m)", (px0 + 10, py0 + 20), font, 0.45, (210, 225, 240), 1, cv2.LINE_AA)
    gx0, gy0, gx1, gy1 = px0 + 38, py0 + 30, px1 - 12, py1 - 16
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (32, 38, 46), -1)
    ymax = max(0.8, max(err_hist[-200:] + [0.8]) * 1.1)
    y_band = int(gy1 - (0.15 / ymax) * (gy1 - gy0))
    if gy0 < y_band < gy1:
        for xx in range(gx0, gx1, 10):
            cv2.line(img, (xx, y_band), (min(xx + 5, gx1), y_band), (90, 210, 120), 1)
    cv2.putText(img, f"{ymax:.1f}", (px0 + 6, gy0 + 10), font, 0.35, (160, 175, 190), 1, cv2.LINE_AA)
    cv2.putText(img, "0.0", (px0 + 10, gy1), font, 0.35, (160, 175, 190), 1, cv2.LINE_AA)

    if len(err_hist) >= 2:
        denom = max(len(err_hist) - 1, 1)
        pts = [
            [int(gx0 + (k / denom) * (gx1 - gx0)), int(gy1 - np.clip(v / ymax, 0.0, 1.0) * (gy1 - gy0))]
            for k, v in enumerate(err_hist)
        ]
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (45, 165, 255), 2, cv2.LINE_AA)

    return img


def _heavy_wind_4wp_schedule(dt_policy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[bool], list[str]]:
    """Build deterministic 14s 4-waypoint heavy wind + compound push schedule."""
    dur = 14.0
    T = int(round(dur / dt_policy))
    t = np.arange(T) * dt_policy
    wps = [(-1.0, 3.1, 3.4), (-2.0, -0.2, 1.4), (1.2, 1.6, 3.8), (-0.5, -0.2, 1.7)]
    yaws = [0.4, -0.6, 0.9, 0.0]
    p_ref = np.zeros((T, 3), dtype=np.float32)
    y_ref = np.zeros(T, dtype=np.float32)
    wp_labels: list[str] = []
    for i in range(T):
        idx = min(3, int(t[i] // 3.5))
        p_ref[i] = wps[idx]
        y_ref[i] = yaws[idx]
        wp = wps[idx]
        wp_labels.append(f"WP {idx + 1}/4: ({wp[0]:+.1f}, {wp[1]:+.1f}, {wp[2]:.1f})")

    rng = np.random.default_rng(777)
    ef = np.zeros((T, 3), dtype=np.float32)
    push_flags: list[bool] = []
    ou = np.zeros(3, dtype=np.float64)
    phi = math.exp(-1.5 * dt_policy)
    sig = 1.2 * math.sqrt(1.0 - phi * phi)
    for i in range(T):
        ou = phi * ou + sig * rng.standard_normal(3)
        ou[2] *= 0.35
        f = np.array([2.12, -2.12, 0.0]) + ou
        is_push = (2.0 <= t[i] < 2.45) or (6.5 <= t[i] < 6.95)
        if is_push:
            f += np.array([4.5, 0.0, 0.0])
        ef[i] = f.astype(np.float32)
        push_flags.append(bool(is_push))
    return p_ref, y_ref, ef, push_flags, wp_labels


def _hover_wp_12s_schedule(dt_policy: float, seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build deterministic 12.0s schedule: 3.5s hover hold + 3 seeded random 3D waypoints."""
    dur = 12.0
    T = int(round(dur / dt_policy))
    rng = np.random.default_rng(int(seed) + 17)
    hover_pt = np.array([0.0, 0.0, 1.8], dtype=np.float32)

    # Sample 3 well-separated random 3D waypoints inside [-3.4, 3.4] x [1.2, 3.1]
    wps: list[np.ndarray] = [hover_pt]
    yaws: list[float] = [0.0]
    while len(wps) < 4:
        cand = np.array(
            [rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(1.2, 3.1)],
            dtype=np.float32,
        )
        if float(np.linalg.norm(cand[:2] - wps[-1][:2])) >= 2.2:
            wps.append(cand)
            yaws.append(float(rng.uniform(-math.pi * 0.6, math.pi * 0.6)))

    bounds_s = (0.0, 3.5, 6.3, 9.1, 12.1)
    p_ref = np.zeros((T, 3), dtype=np.float32)
    y_ref = np.zeros(T, dtype=np.float32)
    labels: list[str] = []
    for i in range(T):
        t_s = i * dt_policy
        seg = 0
        for s_idx in range(4):
            if bounds_s[s_idx] <= t_s < bounds_s[s_idx + 1]:
                seg = s_idx
                break
        wp = wps[seg]
        p_ref[i] = wp
        y_ref[i] = yaws[seg]
        prefix = "Hover Hold" if seg == 0 else f"Random WP {seg}/3"
        labels.append(f"{prefix}: ({wp[0]:+.1f}, {wp[1]:+.1f}, {wp[2]:.1f})")
    return p_ref, y_ref, labels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 3D flight MP4 for quadrotor RL policy.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--onnx", type=Path, default=None, help="Path to exported .onnx policy.")
    parser.add_argument("--mode", type=str, choices=("baseline", "dr", "full"), default="full")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument(
        "--task_mode",
        type=str,
        choices=("static", "moving", "hybrid", "heavy_wind_4wp", "hover_wp_12s"),
        default="moving",
    )
    parser.add_argument(
        "--renderer",
        type=str,
        choices=("rtx", "mpl"),
        default="rtx",
        help="Rendering backend: 'rtx' (Isaac Sim 3D + OpenCV HUD) or 'mpl' (Matplotlib wireframe).",
    )
    parser.add_argument("--steps", type=int, default=600, help="Simulation steps at 50 Hz (default: 600 = 12s).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=25, help="Output video FPS (25 = 1x real-time with 50 Hz stride 2).")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "logs" / "v6_6_deploy" / "sim_3d_rtx.mp4",
        help="Output MP4 path.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args(argv)


def _render_matplotlib(
    pos_arr: np.ndarray,
    quat_arr: np.ndarray,
    tgt_arr: np.ndarray,
    tgt_yaw_arr: np.ndarray,
    pos_err_arr: list[float],
    yaw_err_arr: list[float],
    ctbr_arr: list[np.ndarray],
    dt_policy: float,
    task_mode: str,
    mode: str,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as anim
    import matplotlib.pyplot as plt

    all_pts = np.vstack([pos_arr, tgt_arr])
    pad = 0.8
    xlim = (float(all_pts[:, 0].min() - pad), float(all_pts[:, 0].max() + pad))
    ylim = (float(all_pts[:, 1].min() - pad), float(all_pts[:, 1].max() + pad))
    zlim = (0.0, float(max(2.5, all_pts[:, 2].max() + pad)))

    stride = 2
    frame_indices = list(range(0, len(pos_arr), stride))

    fig = plt.figure(figsize=(10, 7.5), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"Quadrotor 3D Simulation ({task_mode} | mode={mode})")

    (trail_drone,) = ax.plot([], [], [], color="#1f77b4", lw=2.0, label="Drone Trajectory")
    (trail_tgt,) = ax.plot([], [], [], color="#d62728", lw=1.5, ls="--", alpha=0.8, label="Target Trajectory")
    (arm1_line,) = ax.plot([], [], [], color="#222222", lw=3.0)
    (arm2_line,) = ax.plot([], [], [], color="#222222", lw=3.0)
    (fwd_line,) = ax.plot([], [], [], color="#2ca02c", lw=2.5, label="Drone Heading (+X)")
    (tgt_pt,) = ax.plot([], [], [], "o", color="#d62728", ms=9, label="Target Position")
    (tgt_yaw_line,) = ax.plot([], [], [], color="#ff7f0e", lw=2.0, label="Target Heading")
    hud = ax.text2D(
        0.02,
        0.96,
        "",
        transform=ax.transAxes,
        va="top",
        family="monospace",
        fontsize=9.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.82),
    )
    ax.legend(loc="upper right", fontsize=8.5)

    arm_len = 0.28
    a_diag = arm_len / math.sqrt(2.0)
    b_fl = np.array([a_diag, a_diag, 0.0])
    b_fr = np.array([a_diag, -a_diag, 0.0])
    b_rl = np.array([-a_diag, a_diag, 0.0])
    b_rr = np.array([-a_diag, -a_diag, 0.0])
    b_fwd = np.array([0.42, 0.0, 0.0])

    def update(frame_i: int) -> tuple[Any, ...]:
        k = frame_indices[frame_i]
        p = pos_arr[k]
        t_p = tgt_arr[k]
        R = _quat_xyzw_to_rotmat(quat_arr[k])

        trail_drone.set_data(pos_arr[: k + 1, 0], pos_arr[: k + 1, 1])
        trail_drone.set_3d_properties(pos_arr[: k + 1, 2])
        trail_tgt.set_data(tgt_arr[: k + 1, 0], tgt_arr[: k + 1, 1])
        trail_tgt.set_3d_properties(tgt_arr[: k + 1, 2])

        p_fl, p_rr = p + R @ b_fl, p + R @ b_rr
        p_fr, p_rl = p + R @ b_fr, p + R @ b_rl
        p_fwd = p + R @ b_fwd

        arm1_line.set_data([p_fl[0], p_rr[0]], [p_fl[1], p_rr[1]])
        arm1_line.set_3d_properties([p_fl[2], p_rr[2]])
        arm2_line.set_data([p_fr[0], p_rl[0]], [p_fr[1], p_rl[1]])
        arm2_line.set_3d_properties([p_fr[2], p_rl[2]])
        fwd_line.set_data([p[0], p_fwd[0]], [p[1], p_fwd[1]])
        fwd_line.set_3d_properties([p[2], p_fwd[2]])

        tgt_pt.set_data([t_p[0]], [t_p[1]])
        tgt_pt.set_3d_properties([t_p[2]])
        ty = tgt_yaw_arr[k]
        t_tip = t_p + np.array([0.38 * math.cos(ty), 0.38 * math.sin(ty), 0.0])
        tgt_yaw_line.set_data([t_p[0], t_tip[0]], [t_p[1], t_tip[1]])
        tgt_yaw_line.set_3d_properties([t_p[2], t_tip[2]])

        c = ctbr_arr[k]
        hud.set_text(
            f"t = {k * dt_policy:5.2f} s\n"
            f"pos_err = {pos_err_arr[k]:.3f} m\n"
            f"yaw_err = {yaw_err_arr[k]:.1f} deg\n"
            f"thrust  = {c[3]:.3f}\n"
            f"rates   = [{c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f}]"
        )
        return trail_drone, trail_tgt, arm1_line, arm2_line, fwd_line, tgt_pt, tgt_yaw_line, hud

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani = anim.FuncAnimation(fig, update, frames=len(frame_indices), interval=40, blit=False)
    writer = anim.FFMpegWriter(fps=25, bitrate=2400)
    ani.save(str(out_path), writer=writer)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checkpoint is None and args.onnx is None:
        print("[render_video] Must specify --checkpoint or --onnx.", file=sys.stderr)
        return 1

    cfg_path = (
        _resolve_repo_path(args.config)
        if args.config is not None
        else REPO_ROOT / "configs" / "env" / f"{args.mode}.yaml"
    )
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
        app_launcher = AppLauncher(headless=True, enable_cameras=(args.renderer == "rtx"), device=str(args.device))
    finally:
        sys.argv = saved_argv
    simulation_app = app_launcher.app

    out_path = _resolve_repo_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = None
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.sensors import CameraCfg

        from haique27_rl.envs import Haique27Env, Haique27EnvCfg

        class _VideoEnv(Haique27Env):
            """Optional deterministic external wrench hook for heavy_wind_4wp showcase."""

            def __init__(self, cfg: Haique27EnvCfg) -> None:
                super().__init__(cfg=cfg)
                self.video_ext_force_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
                self.latest_wind_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

            def _apply_action(self) -> None:
                self._action_delay_buffer[:, 1:, :] = self._action_delay_buffer[:, :-1, :].clone()
                self._action_delay_buffer[:, 0, :] = self._cmd_ctbr
                delayed_ctbr = self._action_delay_buffer[self._env_arange, self.action_delay_steps]

                omega_cmd_flu = delayed_ctbr[:, :3]
                thrust_cmd = delayed_ctbr[:, 3]

                pos_w = self.drone.data.root_link_pos_w.torch
                quat_xyzw = self.drone.data.root_link_quat_w.torch
                lin_vel_b = self.drone.data.root_link_lin_vel_b.torch
                ang_vel_b = self.drone.data.root_link_ang_vel_b.torch

                f_collective_n = self.propulsion.collective_thrust_to_newtons(thrust_cmd)
                tau_req = self.rate_controller.step(omega_cmd_flu, ang_vel_b, dt=self.physics_dt)

                f_motors_raw = self.mixer.allocate(f_collective_n, tau_req)
                f_motors_clamped = self.propulsion.clamp_motor_thrusts(f_motors_raw)
                _, tau_achieved_clamped = self.mixer.forces_to_wrench(f_motors_clamped)
                self.rate_controller.apply_anti_windup(tau_achieved_clamped)

                f_motors_actual = self.propulsion.compute_motor_dynamics(f_motors_raw, dt=self.physics_dt)
                f_thrust_actual, tau_actual = self.mixer.forces_to_wrench(f_motors_actual)

                local_z = pos_w[:, 2] - self.scene.env_origins[:, 2]
                ge_factor = self.aero.compute_ground_effect_factor(local_z)
                f_thrust_ge = f_thrust_actual * ge_factor
                drag_b = self.aero.compute_body_drag(lin_vel_b)
                wind_w = self.aero.step_wind(dt=self.physics_dt) + self.video_ext_force_w
                self.latest_wind_w.copy_(wind_w)
                wind_b = quat_apply_inverse_xyzw(quat_xyzw, wind_w)

                forces_b = torch.stack(
                    [
                        drag_b[:, 0] + wind_b[:, 0],
                        drag_b[:, 1] + wind_b[:, 1],
                        f_thrust_ge + drag_b[:, 2] + wind_b[:, 2],
                    ],
                    dim=-1,
                )
                torques_b = tau_actual - torch.cross(-self.com_offset, wind_b, dim=-1)

                self.drone.permanent_wrench_composer.set_forces_and_torques_index(
                    forces=forces_b.unsqueeze(1),
                    torques=torques_b.unsqueeze(1),
                    positions=-self.com_offset.unsqueeze(1),
                    body_ids=self._body_ids,
                    is_global=False,
                )

        env_cfg = Haique27EnvCfg.from_mode(args.mode) if hasattr(Haique27EnvCfg, "from_mode") else Haique27EnvCfg(mode=args.mode)
        apply_yaml_to_env_cfg(env_cfg, yaml_data)
        env_cfg.mode = args.mode
        is_heavy_4wp = (args.task_mode == "heavy_wind_4wp")
        is_hover_wp_12s = (args.task_mode == "hover_wp_12s")
        env_cfg.task_mode = "static" if (is_heavy_4wp or is_hover_wp_12s) else args.task_mode
        env_cfg.scene.num_envs = 1
        env_cfg.num_envs = 1
        env_cfg.dr_ramp_steps = 0
        env_cfg.seed = int(args.seed)
        if is_heavy_4wp:
            env_cfg.enable_wind = False  # driven by deterministic heavy_wind_4wp schedule
            env_cfg.episode_length_s = 100.0
        elif is_hover_wp_12s:
            env_cfg.episode_length_s = 100.0

        stride = max(1, int(round(50.0 / max(args.fps, 1))))
        if args.renderer == "rtx":
            env_cfg.sim.render_interval = int(env_cfg.decimation) * stride
            env_cfg.scene.ground.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.14, 0.17, 0.21), roughness=0.85
            )
            env_cfg.scene.light.spawn = sim_utils.DomeLightCfg(intensity=920.0, color=(0.82, 0.88, 0.96))
            env_cfg.scene.sun = AssetBaseCfg(
                prim_path="/World/sun",
                spawn=sim_utils.DistantLightCfg(intensity=3100.0, color=(1.0, 0.98, 0.92)),
                init_state=AssetBaseCfg.InitialStateCfg(rot=(0.82, 0.42, 0.38, 0.0)),
            )
            env_cfg.scene.cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/rec_cam",
                update_period=0.0,
                height=int(args.height),
                width=int(args.width),
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955),
                offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
            )

        env = _VideoEnv(cfg=env_cfg)
        if actor_pt is not None:
            actor_pt = actor_pt.to(device=env.device).eval()

        obs, _ = env.reset(seed=int(args.seed))
        drone = env.drone if hasattr(env, "drone") else env.scene["drone"]
        dt_policy = float(getattr(env, "step_dt", 0.02))
        max_rate = float(getattr(env.cfg, "max_rate", 3.0))
        thrust_mapping = str(getattr(env.cfg, "thrust_mapping", "cubic"))
        in_name = onnx_session.get_inputs()[0].name if onnx_session is not None else None

        if is_heavy_4wp:
            total_steps = int(round(14.0 / dt_policy))
            sched_p, sched_yaw, sched_wind, sched_push, wp_labels = _heavy_wind_4wp_schedule(dt_policy)
        elif is_hover_wp_12s:
            total_steps = int(round(12.0 / dt_policy))
            sched_p, sched_yaw, wp_labels = _hover_wp_12s_schedule(dt_policy, int(args.seed))
            sched_wind = sched_push = None
        else:
            total_steps = int(args.steps)
            sched_p = sched_yaw = sched_wind = sched_push = wp_labels = None

        if args.renderer == "mpl":
            pos_hist, quat_hist, tgt_hist, tgt_yaw_hist = [], [], [], []
            pos_err_hist, yaw_err_hist, ctbr_hist = [], [], []
            for st in range(total_steps):
                if is_heavy_4wp or is_hover_wp_12s:
                    assert sched_p is not None and sched_yaw is not None
                    p_w = torch.tensor(sched_p[st : st + 1], device=env.device) + env.scene.env_origins
                    y_t = torch.tensor(sched_yaw[st : st + 1], device=env.device)
                    env.set_target_poses(pos_w=p_w, yaw=y_t)
                    if is_heavy_4wp and sched_wind is not None:
                        env.video_ext_force_w.copy_(torch.tensor(sched_wind[st : st + 1], device=env.device))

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
                tgt_l = (env.target_pos_w[0] - env.scene.env_origins[0]).detach().cpu().numpy().copy()
                tgt_yaw = float(env.target_yaw[0].item())
                p_err = float(np.linalg.norm(tgt_l - pos_l))
                y_err = float(
                    abs(math.degrees(float(wrap_angle_pi(env.target_yaw - yaw_from_quat_xyzw(drone.data.root_link_quat_w.torch))[0].item())))
                )
                pos_hist.append(pos_l)
                quat_hist.append(quat_xyzw)
                tgt_hist.append(tgt_l)
                tgt_yaw_hist.append(tgt_yaw)
                pos_err_hist.append(p_err)
                yaw_err_hist.append(y_err)
                ctbr_hist.append(ctbr_t[0].detach().cpu().numpy().copy())
                obs, _, _, _, _ = env.step(raw_act)

            _render_matplotlib(
                np.asarray(pos_hist),
                np.asarray(quat_hist),
                np.asarray(tgt_hist),
                np.asarray(tgt_yaw_hist),
                pos_err_hist,
                yaw_err_hist,
                ctbr_hist,
                dt_policy,
                args.task_mode,
                args.mode,
                out_path,
            )
            print(f"[render_video] Saved Matplotlib 3D video to: {out_path}", flush=True)
            return 0

        # ---- RTX Isaac Sim 6.2 Headless 3D Camera + OpenCV HUD Renderer ----
        import cv2
        import omni.usd
        from pxr import Gf, UsdGeom, UsdShade

        stage = omni.usd.get_context().get_stage()
        drone_prim = stage.GetPrimAtPath("/World/envs/env_0/Drone")
        if drone_prim.IsValid():
            UsdGeom.Imageable(drone_prim).MakeInvisible()

        mats = {
            "carbon": _make_mat(stage, "/World/VidMats/carbon", (0.08, 0.08, 0.10), 0.35, 0.30),
            "titanium": _make_mat(stage, "/World/VidMats/titanium", (0.62, 0.65, 0.70), 0.25, 0.85),
            "prop_f": _make_mat(stage, "/World/VidMats/prop_f", (0.98, 0.36, 0.05), 0.25, 0.10, (0.22, 0.05, 0.0)),
            "prop_r": _make_mat(stage, "/World/VidMats/prop_r", (0.22, 0.26, 0.35), 0.30, 0.15),
            "gold": _make_mat(stage, "/World/VidMats/gold", (0.90, 0.70, 0.15), 0.25, 0.75),
            "jetson": _make_mat(stage, "/World/VidMats/jetson", (0.12, 0.65, 0.30), 0.35, 0.20),
            "gps": _make_mat(stage, "/World/VidMats/gps", (0.38, 0.42, 0.48), 0.40, 0.15),
            "battery": _make_mat(stage, "/World/VidMats/battery", (0.10, 0.36, 0.84), 0.30, 0.10),
            "target": _make_mat(stage, "/World/VidMats/target", (0.10, 0.95, 0.40), 0.20, 0.0, (0.12, 0.65, 0.22)),
            "arrow": _make_mat(stage, "/World/VidMats/arrow", (1.0, 0.78, 0.05), 0.25, 0.1, (0.35, 0.25, 0.0)),
            "pole": _make_mat(stage, "/World/VidMats/pole", (0.18, 0.85, 0.42), 0.40, 0.0, (0.06, 0.30, 0.12)),
            "grid": _make_mat(stage, "/World/VidMats/grid", (0.34, 0.41, 0.50), 0.80, 0.0),
            "grid_ax": _make_mat(stage, "/World/VidMats/grid_ax", (0.55, 0.64, 0.74), 0.60, 0.0),
            "trail": _make_mat(stage, "/World/VidMats/trail", (1.0, 0.55, 0.08), 0.25, 0.0, (0.45, 0.22, 0.02)),
        }

        for i in range(-8, 9):
            mk = "grid_ax" if i == 0 else "grid"
            w_line = 0.035 if i == 0 else 0.020
            for ax_n, sx, sy, px, py in [("x", 16.0, w_line, 0.0, float(i)), ("y", w_line, 16.0, float(i), 0.0)]:
                c = UsdGeom.Cube.Define(stage, f"/World/VidGrid/l_{ax_n}_{i + 8}")
                c.CreateSizeAttr(1.0)
                xf = UsdGeom.Xformable(c)
                xf.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.004))
                xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, 0.004))
                UsdShade.MaterialBindingAPI(c).Bind(mats[mk])

        drone_t, drone_o, prop_ops = _build_haique27_visual(stage, "/World/VisDroneV6", mats)

        tgt_xf = UsdGeom.Xform.Define(stage, "/World/VisTarget")
        tgt_t = tgt_xf.AddTranslateOp()
        tgt_rz = tgt_xf.AddRotateZOp()
        tgt_sp = UsdGeom.Sphere.Define(stage, "/World/VisTarget/Sphere")
        tgt_sp.CreateRadiusAttr(0.085)
        UsdShade.MaterialBindingAPI(tgt_sp).Bind(mats["target"])
        tgt_cone = UsdGeom.Cone.Define(stage, "/World/VisTarget/YawCone")
        tgt_cone.CreateAxisAttr("X")
        tgt_cone.CreateRadiusAttr(0.036)
        tgt_cone.CreateHeightAttr(0.16)
        UsdGeom.Xformable(tgt_cone).AddTranslateOp().Set(Gf.Vec3d(0.16, 0.0, 0.0))
        UsdShade.MaterialBindingAPI(tgt_cone).Bind(mats["arrow"])

        pole = UsdGeom.Cylinder.Define(stage, "/World/VisTargetPole")
        pole.CreateRadiusAttr(0.012)
        pole.CreateHeightAttr(1.0)
        pole.CreateAxisAttr("Z")
        pole_xf = UsdGeom.Xformable(pole)
        pole_t = pole_xf.AddTranslateOp()
        pole_s = pole_xf.AddScaleOp()
        UsdShade.MaterialBindingAPI(pole).Bind(mats["pole"])

        n_trail = 90
        trail_ops = []
        for idx in range(n_trail):
            sp = UsdGeom.Sphere.Define(stage, f"/World/VidTrail/p_{idx}")
            sp.CreateRadiusAttr(0.024)
            op = UsdGeom.Xformable(sp).AddTranslateOp()
            op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(sp).Bind(mats["trail"])
            trail_ops.append(op)

        ffmpeg_exe = _find_ffmpeg_exe()
        ff_cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{int(args.width)}x{int(args.height)}",
            "-r",
            str(int(args.fps)),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        cam = env.scene["cam"]
        cam_off = np.array([2.6, -3.6, 1.8], dtype=np.float64)
        cam_look = np.array([0.0, 0.0, 1.6], dtype=np.float64)
        cam_eye = cam_look + cam_off
        err_hist_rtx: list[float] = []
        n_frames = 0
        trail_idx = 0
        t0 = time.perf_counter()

        if is_heavy_4wp:
            title_str = "HaiQueV6 Agile 4x3.5s Waypoints under Heavy Compound Wind"
            subtitle_str = "ABL/3.0N Steady + +/-1.2N OU Gust + 2x 4.5N Push | TWR=7.87 | Delay 0-45ms | EKF2"
        elif is_hover_wp_12s:
            title_str = "HaiQueV6 12s RTX Showcase: Stable Hover + Random 3D Waypoints"
            subtitle_str = (
                f"mode={args.mode} (ABL Wind + EKF2) | TWR=7.87 Cubic | Action&Obs EMA=0.65 | "
                f"Mass {float(env.mass_scale[0]*env._nominal_total_mass_kg):.2f}kg | Delay {env.action_delay_steps[0].item()*5:.0f}ms"
            )
        else:
            title_str = f"HaiQueV6 50Hz End-to-End CTBR ({args.task_mode} | mode={args.mode})"
            subtitle_str = f"TWR=7.87 Cubic | Action&Obs EMA=0.65 | Momentum DOB=1.8 | Delay {env.action_delay_steps[0].item()*5:.0f}ms"

        preview_png = out_path.with_suffix(".png")
        mid_frame = max(1, (total_steps // stride) * 60 // 100)

        with torch.inference_mode():
            for st in range(total_steps):
                if is_heavy_4wp or is_hover_wp_12s:
                    assert sched_p is not None and sched_yaw is not None
                    p_w = torch.tensor(sched_p[st : st + 1], device=env.device) + env.scene.env_origins
                    y_t = torch.tensor(sched_yaw[st : st + 1], device=env.device)
                    env.set_target_poses(pos_w=p_w, yaw=y_t)
                    if is_heavy_4wp and sched_wind is not None:
                        env.video_ext_force_w.copy_(torch.tensor(sched_wind[st : st + 1], device=env.device))

                obs_pol = obs["policy"]
                if onnx_session is not None:
                    obs_np = obs_pol.detach().cpu().numpy().astype(np.float32)
                    ctbr_np = np.asarray(onnx_session.run(None, {in_name: obs_np})[0], dtype=np.float32)
                    ctbr_t = torch.from_numpy(ctbr_np).to(device=env.device, dtype=torch.float32)
                    raw_act = ctbr_to_raw_action(ctbr_t, max_rate=max_rate, thrust_mapping=thrust_mapping)
                else:
                    assert actor_pt is not None
                    raw_act = actor_pt(obs_pol)

                obs, _, _, _, _ = env.step(raw_act)
                p_cur = (drone.data.root_link_pos_w.torch[0] - env.scene.env_origins[0]).detach().cpu().numpy()
                p_ref = (env.target_pos_w[0] - env.scene.env_origins[0]).detach().cpu().numpy()
                v_cur = float(torch.linalg.norm(drone.data.root_link_lin_vel_w.torch[0]).item())
                e_cur = float(np.linalg.norm(p_ref - p_cur))
                ez_cur = float(abs(p_ref[2] - p_cur[2]))
                yaw_err = float(
                    abs(math.degrees(float(wrap_angle_pi(env.target_yaw - yaw_from_quat_xyzw(drone.data.root_link_quat_w.torch))[0].item())))
                )
                c_exec = env._last_ctbr[0].detach().cpu().numpy().copy()
                w_vec = env.latest_wind_w[0].detach().cpu().numpy().copy()

                if st % stride != 0:
                    continue

                err_hist_rtx.append(e_cur)
                q_wxyz = quat_xyzw_to_wxyz(drone.data.root_link_quat_w.torch[0]).detach().cpu().numpy()
                drone_t.Set(Gf.Vec3d(float(p_cur[0]), float(p_cur[1]), float(p_cur[2])))
                drone_o.Set(Gf.Quatf(float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])))

                spin_ang = (st * 67.0) % 360.0
                for idx_p, rop in enumerate(prop_ops):
                    sgn = 1.0 if idx_p in (0, 3) else -1.0
                    rop.Set(float(sgn * spin_ang + idx_p * 45.0))

                tz = max(0.05, float(p_ref[2]))
                tgt_t.Set(Gf.Vec3d(float(p_ref[0]), float(p_ref[1]), tz))
                tgt_rz.Set(math.degrees(float(env.target_yaw[0].item())))
                pole_t.Set(Gf.Vec3d(float(p_ref[0]), float(p_ref[1]), 0.5 * tz))
                pole_s.Set(Gf.Vec3f(1.0, 1.0, tz))

                if n_frames % 3 == 0:
                    trail_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_cur[0]), float(p_cur[1]), float(p_cur[2])))
                    trail_idx += 1

                des_look = 0.58 * p_cur + 0.42 * p_ref
                des_look[2] = max(1.0, des_look[2] - 0.15)
                cam_look = 0.86 * cam_look + 0.14 * des_look
                des_eye = cam_look + cam_off
                des_eye[2] = max(1.4, des_eye[2])
                cam_eye = 0.86 * cam_eye + 0.14 * des_eye
                cam.set_world_poses_from_view(
                    eyes=torch.tensor([cam_eye.tolist()], dtype=torch.float32, device=env.device),
                    targets=torch.tensor([cam_look.tolist()], dtype=torch.float32, device=env.device),
                )
                env.sim.render()
                cam.update(dt=dt_policy * stride)
                rgb = cam.data.output["rgb"]
                rgb_t = rgb.torch if hasattr(rgb, "torch") else rgb
                frame_rgb = rgb_t[0, ..., :3].detach().cpu().numpy()

                push_on = bool(sched_push[st]) if (is_heavy_4wp and sched_push is not None) else False
                f_mag = float(np.linalg.norm(w_vec))
                wp_lbl = wp_labels[st] if ((is_heavy_4wp or is_hover_wp_12s) and wp_labels is not None) else None
                frame_bgr = _draw_hud(
                    frame_rgb,
                    title=title_str,
                    subtitle=subtitle_str,
                    t_s=(st + 1) * dt_policy,
                    dur_s=total_steps * dt_policy,
                    pos_err=e_cur,
                    z_err=ez_cur,
                    yaw_err_deg=yaw_err,
                    spd=v_cur,
                    wp_label=wp_lbl,
                    ctbr=c_exec,
                    max_rate=max_rate,
                    wind_w=w_vec,
                    push_active=push_on,
                    push_mag=f_mag,
                    err_hist=err_hist_rtx,
                )
                proc.stdin.write(frame_bgr.tobytes())
                if n_frames == mid_frame:
                    cv2.imwrite(str(preview_png), frame_bgr)
                n_frames += 1

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with {ret} writing {out_path}")
        elapsed = time.perf_counter() - t0
        size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[render_video] Saved Isaac Sim RTX 3D video to: {out_path} "
            f"({n_frames} frames, {size_mb:.2f} MB, {elapsed:.1f}s)",
            flush=True,
        )
        return 0
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
