"""Real Isaac Sim 3D RTX evaluation replay video recorder (dual-drone RL vs Baseline + live HUD)."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from haique27_rl.utils.math_utils import xyzw_to_wxyz

from haique27_rl.envs.config import ACTION_DIM, HierarchicalConfig
from haique27_rl.utils.evaluator import build_evaluation_suite


VIDEO_SCENARIOS: list[dict[str, Any]] = [
    {
        "scenario_id": "F1_06",
        "filename": "01_hover_disturbance_rejection.mp4",
        "title": "F1 Heavy Compound Disturbance Hover (RL vs Baseline)",
        "subtitle": "Mass +15% | Wind 2.4N | 4.5N Push @4.0s | 700 deg/s^2 Torque @7.0s | Delay 20ms",
        "cam_offset": (1.85, -2.25, 1.15),
    },
    {
        "scenario_id": "F2_04",
        "filename": "02_p2p_move_stable_hover.mp4",
        "title": "F2 Point-to-Point Move + Stable Hover under Mass +15% & Wind",
        "subtitle": "Target (0,0,2.5)->(3,0,3.0) + Yaw 45 deg | Mass +15% | Wind 2.2N | Delay 10ms",
        "cam_offset": (2.20, -3.10, 1.40),
    },
    {
        "scenario_id": "F3_00",
        "filename": "03_random_waypoints_3d.mp4",
        "title": "F3 Multi-Random 3D Waypoints + Dwell under DR & Wind",
        "subtitle": "3 Consecutive Random 3D Waypoints (4s/leg) | Mass/Inertia DR | Crosswind",
        "cam_offset": (3.10, -4.40, 2.35),
    },
    {
        "scenario_id": "F4_02",
        "filename": "04_smooth_trajectory_figure8.mp4",
        "title": "F4 Smooth 3D Figure-8 Trajectory + Stop-and-Hover Dwell",
        "subtitle": "2.0 m/s 3D Figure-8 + 3s Mid-Flight Dwell | Mass -10% | Inertia +12% | Wind",
        "cam_offset": (2.80, -4.10, 2.15),
    },
    {
        "scenario_id": "F5_00",
        "filename": "05_ood_stress_test.mp4",
        "title": "F5 Out-Of-Distribution Stress Test (Beyond Training DR)",
        "subtitle": "OOD Mass +20% | Inertia -25% | Delay 30ms | Wind 2.5N | 5N Push + 900 deg/s^2 Torque",
        "cam_offset": (2.30, -3.10, 1.45),
    },
]


def _make_mat(stage, path: str, rgb_c: tuple[float, float, float], rough: float = 0.35, metal: float = 0.2, emissive=None, opacity: float = 1.0):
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


def _build_haique27_visual(stage, root_path: str, mats: dict[str, Any], ghost: bool = False):
    """Build exact 1:1 Haique27 URDF visual proxy under root_path; returns (translate_op, orient_op, prop_rot_ops)."""
    from pxr import Gf, UsdGeom, UsdShade

    root = UsdGeom.Xform.Define(stage, root_path)
    t_op = root.AddTranslateOp()
    o_op = root.AddOrientOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, 2.5))
    o_op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    def _m(k: str):
        return mats["ghost_prop"] if (ghost and "prop" in k) else (mats["ghost_body"] if ghost else mats[k])

    def add_box(name, pos, size, yaw_deg, mat_k):
        c = UsdGeom.Cube.Define(stage, f"{root_path}/{name}")
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if abs(yaw_deg) > 1e-6:
            xf.AddRotateZOp().Set(float(yaw_deg))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI(c).Bind(_m(mat_k))

    def add_cyl(name, pos, r, h, mat_k):
        c = UsdGeom.Cylinder.Define(stage, f"{root_path}/{name}")
        c.CreateRadiusAttr(float(r))
        c.CreateHeightAttr(float(h))
        c.CreateAxisAttr("Z")
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdShade.MaterialBindingAPI(c).Bind(_m(mat_k))

    add_box("plate", (0.0, 0.0, -0.004), (0.21, 0.08, 0.028), 0.0, "carbon")
    arms = [
        (0.052149, 0.052149, 45.0),
        (0.052149, -0.052149, -45.0),
        (-0.052149, 0.052149, -45.0),
        (-0.052149, -0.052149, 45.0),
    ]
    for idx, (ax, ay, yd) in enumerate(arms):
        add_box(f"arm_{idx}", (ax, ay, -0.004), (0.165, 0.022, 0.006), yd, "carbon")

    prop_rot_ops = []
    motors = [
        (0.104298, 0.104298, "prop_f"),
        (0.104298, -0.104298, "prop_f"),
        (-0.104298, 0.104298, "prop_r"),
        (-0.104298, -0.104298, "prop_r"),
    ]
    for idx, (mx, my, mk) in enumerate(motors):
        add_cyl(f"mot_{idx}", (mx, my, 0.015), 0.0175, 0.032, "titanium")
        # Rotor disc + spinning blade bar so rotation is visibly alive
        add_cyl(f"prop_disc_{idx}", (mx, my, 0.030), 0.0889, 0.004, mk)
        b = UsdGeom.Cube.Define(stage, f"{root_path}/blade_{idx}")
        b.CreateSizeAttr(1.0)
        bxf = UsdGeom.Xformable(b)
        bxf.AddTranslateOp().Set(Gf.Vec3d(mx, my, 0.034))
        rop = bxf.AddRotateZOp()
        rop.Set(float(idx * 45.0))
        bxf.AddScaleOp().Set(Gf.Vec3f(0.175, 0.014, 0.003))
        UsdShade.MaterialBindingAPI(b).Bind(_m("carbon" if not ghost else "ghost_body"))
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
    rl_pos_err: float,
    rl_z_err: float,
    rl_spd: float,
    bs_pos_err: float,
    bs_z_err: float,
    bs_spd: float,
    rl_action: np.ndarray,
    ext_force_n: float,
    ext_torque_nm: float,
    err_hist_rl: list[float],
    err_hist_bs: list[float],
) -> np.ndarray:
    """Overlay crisp telemetry HUD, disturbance banner, action bars, and live error trace onto RGB frame."""
    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    def blend_rect(x0, y0, x1, y1, color, alpha=0.68):
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)

    # 1. Top title banner
    blend_rect(0, 0, W, 64, (18, 22, 28), 0.76)
    cv2.putText(img, title, (18, 28), font, 0.72, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (18, 52), font, 0.48, (180, 200, 220), 1, cv2.LINE_AA)
    cv2.putText(img, f"t = {t_s:5.2f}s / {dur_s:4.1f}s", (W - 215, 34), font, 0.65, (110, 240, 180), 2, cv2.LINE_AA)

    # 2. Top-left live RL vs Baseline comparison box
    blend_rect(14, 76, 372, 216, (16, 20, 26), 0.74)
    cv2.rectangle(img, (14, 76), (372, 216), (70, 85, 105), 1)
    # RL row (orange-gold badge)
    cv2.circle(img, (32, 100), 7, (35, 150, 255), -1)
    cv2.putText(img, "Hierarchical RL (Stage 3)", (48, 105), font, 0.54, (80, 195, 255), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"3D Err: {rl_pos_err:5.3f}m | Z: {rl_z_err:5.3f}m | v: {rl_spd:4.2f}m/s",
        (26, 128),
        font,
        0.44,
        (235, 242, 250),
        1,
        cv2.LINE_AA,
    )
    # Baseline row (cyan-blue badge)
    cv2.circle(img, (32, 156), 7, (235, 195, 70), -1)
    cv2.putText(img, "Zero-Res Baseline (Outer+PID)", (48, 161), font, 0.52, (235, 205, 110), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"3D Err: {bs_pos_err:5.3f}m | Z: {bs_z_err:5.3f}m | v: {bs_spd:4.2f}m/s",
        (26, 184),
        font,
        0.44,
        (205, 218, 232),
        1,
        cv2.LINE_AA,
    )
    cv2.circle(img, (32, 203), 5, (90, 245, 110), -1)
    cv2.putText(img, "Green Sphere = Target Reference", (46, 207), font, 0.40, (140, 245, 165), 1, cv2.LINE_AA)

    # 3. Disturbance alert banner when push or torque impulse is active
    alerts = []
    if ext_force_n > 3.6:
        alerts.append(f"FORCE PUSH: {ext_force_n:.1f} N")
    if ext_torque_nm > 0.02:
        alerts.append(f"TORQUE IMPULSE: {ext_torque_nm:.3f} N*m")
    if alerts:
        msg = " ! " + "  |  ".join(alerts) + " ! "
        tw = int(len(msg) * 11.5)
        cx = W // 2
        blend_rect(cx - tw // 2, 78, cx + tw // 2, 118, (25, 30, 210), 0.85)
        cv2.rectangle(img, (cx - tw // 2, 78), (cx + tw // 2, 118), (90, 120, 255), 2)
        cv2.putText(img, msg, (cx - tw // 2 + 12, 105), font, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    # 4. Bottom-left 4D RL CTBR Residual Action Bars
    bx0, by0, bx1, by1 = 14, H - 148, 290, H - 14
    blend_rect(bx0, by0, bx1, by1, (16, 20, 26), 0.72)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (70, 85, 105), 1)
    cv2.putText(img, "RL 4D CTBR Residual Action a_t", (bx0 + 10, by0 + 22), font, 0.46, (210, 225, 240), 1, cv2.LINE_AA)
    labels = ["dp (Roll)", "dq (Pitch)", "dr (Yaw)", "dT (Thrust)"]
    bar_cx = bx0 + 185
    bar_half = 78
    for i, lbl in enumerate(labels):
        yy = by0 + 46 + i * 23
        val = float(np.clip(rl_action[i], -1.0, 1.0))
        cv2.putText(img, lbl, (bx0 + 10, yy + 4), font, 0.40, (195, 210, 225), 1, cv2.LINE_AA)
        cv2.rectangle(img, (bar_cx - bar_half, yy - 7), (bar_cx + bar_half, yy + 7), (45, 55, 68), -1)
        cv2.line(img, (bar_cx, yy - 8), (bar_cx, yy + 8), (140, 155, 170), 1)
        px = int(bar_cx + val * bar_half)
        col = (60, 215, 120) if i == 3 else (50, 165, 255)
        cv2.rectangle(img, (min(bar_cx, px), yy - 6), (max(bar_cx, px), yy + 6), col, -1)

    # 5. Bottom-right live scrolling 3D position error mini-plot
    px0, py0, px1, py1 = W - 360, H - 165, W - 14, H - 14
    blend_rect(px0, py0, px1, py1, (16, 20, 26), 0.72)
    cv2.rectangle(img, (px0, py0), (px1, py1), (70, 85, 105), 1)
    cv2.putText(img, "Live 3D Position Error (m)", (px0 + 10, py0 + 20), font, 0.46, (210, 225, 240), 1, cv2.LINE_AA)
    gx0, gy0, gx1, gy1 = px0 + 38, py0 + 30, px1 - 12, py1 - 16
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (32, 38, 46), -1)
    ymax = max(0.8, max(err_hist_bs[-180:] + err_hist_rl[-180:] + [0.8]) * 1.1)
    # 0.15 m target band dashed line
    y_band = int(gy1 - (0.15 / ymax) * (gy1 - gy0))
    if gy0 < y_band < gy1:
        for xx in range(gx0, gx1, 10):
            cv2.line(img, (xx, y_band), (min(xx + 5, gx1), y_band), (90, 210, 120), 1)
    cv2.putText(img, f"{ymax:.1f}", (px0 + 6, gy0 + 10), font, 0.36, (160, 175, 190), 1, cv2.LINE_AA)
    cv2.putText(img, "0.0", (px0 + 10, gy1), font, 0.36, (160, 175, 190), 1, cv2.LINE_AA)

    def _plot_series(hist: list[float], color, thick: int):
        n = len(hist)
        if n < 2:
            return
        pts = []
        denom = max(n - 1, 1)
        for k, v in enumerate(hist):
            xk = int(gx0 + (k / denom) * (gx1 - gx0))
            yk = int(gy1 - np.clip(v / ymax, 0.0, 1.0) * (gy1 - gy0))
            pts.append([xk, yk])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color, thick, cv2.LINE_AA)

    _plot_series(err_hist_bs, (235, 195, 70), 2)
    _plot_series(err_hist_rl, (45, 160, 255), 2)

    return img


def record_evaluation_videos(
    h_cfg: HierarchicalConfig,
    *,
    checkpoint_path: Path,
    run_root: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    stride_steps: int = 3,
    scenario_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Record dual-drone (RL vs Baseline) Isaac Sim RTX 3D MP4 evaluation replay videos."""
    import os
    import warp as wp

    wp.config.enable_backward = False
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")

    from isaaclab.app import launch_simulation
    from tensordict import TensorDict

    from haique27_rl.envs.haique27_env_cfg import build_env_cfg, build_ppo_runner_cfg

    specs_map = {sp.scenario_id: sp for sp in build_evaluation_suite(h_cfg)}
    chosen = [cfg for cfg in VIDEO_SCENARIOS if scenario_ids is None or cfg["scenario_id"] in scenario_ids]

    vid_dir = run_root / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    # num_envs=2: env 0 = Hierarchical RL (Stage 3), env 1 = Zero-Res Baseline
    env_cfg = build_env_cfg(h_cfg, num_envs=2, eval_mode=True, enable_sensor_noise=True, seed=101)
    env_cfg.sim.render_interval = h_cfg.timing.decimation * stride_steps

    manifest: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    with launch_simulation(env_cfg, {"headless": True, "enable_cameras": True}) as physics_cfg:
        if physics_cfg is not None:
            env_cfg.sim.physics = physics_cfg

        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

        from haique27_rl.envs.haique27_env import HierarchicalFlightEnv

        # Clean studio arena lighting & floor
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
            height=height,
            width=width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955
            ),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        )

        env = HierarchicalFlightEnv(env_cfg)
        vec_env = RslRlVecEnvWrapper(env, clip_actions=h_cfg.ppo.clip_actions)
        ppo_cfg = build_ppo_runner_cfg(h_cfg, max_iterations=1, device=str(env.device))
        runner = create_rsl_rl_runner(vec_env, ppo_cfg, log_dir=None)
        runner.load(str(checkpoint_path), map_location=str(env.device))
        policy_fn = runner.get_inference_policy(device=str(env.device))

        import omni.usd
        from pxr import Gf, UsdGeom, UsdShade

        stage = omni.usd.get_context().get_stage()
        # Hide background physics-only env_0/env_1 URDF geometry so only our dual-drone shared-arena proxies appear
        for env_i in range(2):
            gp = stage.GetPrimAtPath(f"/World/envs/env_{env_i}/Drone/Geometry")
            if gp.IsValid():
                UsdGeom.Imageable(gp).MakeInvisible()
        mats = {
            "carbon": _make_mat(stage, "/World/VidMats/carbon", (0.08, 0.08, 0.10), 0.35, 0.30),
            "titanium": _make_mat(stage, "/World/VidMats/titanium", (0.62, 0.65, 0.70), 0.25, 0.85),
            "prop_f": _make_mat(stage, "/World/VidMats/prop_f", (0.98, 0.36, 0.05), 0.25, 0.10, (0.22, 0.05, 0.0)),
            "prop_r": _make_mat(stage, "/World/VidMats/prop_r", (0.22, 0.26, 0.35), 0.30, 0.15),
            "gold": _make_mat(stage, "/World/VidMats/gold", (0.90, 0.70, 0.15), 0.25, 0.75),
            "jetson": _make_mat(stage, "/World/VidMats/jetson", (0.12, 0.65, 0.30), 0.35, 0.20),
            "gps": _make_mat(stage, "/World/VidMats/gps", (0.38, 0.42, 0.48), 0.40, 0.15),
            "battery": _make_mat(stage, "/World/VidMats/battery", (0.10, 0.36, 0.84), 0.30, 0.10),
            "ghost_body": _make_mat(stage, "/World/VidMats/ghost_body", (0.25, 0.72, 0.92), 0.30, 0.20, (0.05, 0.22, 0.32), opacity=0.48),
            "ghost_prop": _make_mat(stage, "/World/VidMats/ghost_prop", (0.45, 0.85, 0.98), 0.25, 0.10, (0.08, 0.25, 0.35), opacity=0.45),
            "target": _make_mat(stage, "/World/VidMats/target", (0.10, 0.95, 0.40), 0.20, 0.0, (0.12, 0.65, 0.22)),
            "pole": _make_mat(stage, "/World/VidMats/pole", (0.18, 0.85, 0.42), 0.40, 0.0, (0.06, 0.30, 0.12)),
            "grid": _make_mat(stage, "/World/VidMats/grid", (0.34, 0.41, 0.50), 0.80, 0.0),
            "grid_ax": _make_mat(stage, "/World/VidMats/grid_ax", (0.55, 0.64, 0.74), 0.60, 0.0),
            "trail_rl": _make_mat(stage, "/World/VidMats/trail_rl", (1.0, 0.55, 0.08), 0.25, 0.0, (0.45, 0.22, 0.02)),
            "trail_bs": _make_mat(stage, "/World/VidMats/trail_bs", (0.25, 0.78, 0.98), 0.30, 0.0, (0.06, 0.26, 0.38)),
        }

        # 1 m arena floor grid (-8..+8 m)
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

        # Build RL drone (full color) & Baseline ghost drone (translucent cyan)
        rl_t, rl_o, rl_props = _build_haique27_visual(stage, "/World/VisDroneRL", mats, ghost=False)
        bs_t, bs_o, bs_props = _build_haique27_visual(stage, "/World/VisDroneBase", mats, ghost=True)

        # Target sphere + vertical drop-pole to ground
        tgt_sp = UsdGeom.Sphere.Define(stage, "/World/VisTarget")
        tgt_sp.CreateRadiusAttr(0.085)
        tgt_t = UsdGeom.Xformable(tgt_sp).AddTranslateOp()
        UsdShade.MaterialBindingAPI(tgt_sp).Bind(mats["target"])

        pole = UsdGeom.Cylinder.Define(stage, "/World/VisTargetPole")
        pole.CreateRadiusAttr(0.012)
        pole.CreateHeightAttr(1.0)
        pole.CreateAxisAttr("Z")
        pole_xf = UsdGeom.Xformable(pole)
        pole_t = pole_xf.AddTranslateOp()
        pole_s = pole_xf.AddScaleOp()
        UsdShade.MaterialBindingAPI(pole).Bind(mats["pole"])

        # Pre-allocate circular pool of 3D trail beads for RL (80) & Baseline (80)
        n_trail = 80
        trail_rl_ops, trail_bs_ops = [], []
        for idx in range(n_trail):
            s1 = UsdGeom.Sphere.Define(stage, f"/World/VidTrail/rl_{idx}")
            s1.CreateRadiusAttr(0.024)
            op1 = UsdGeom.Xformable(s1).AddTranslateOp()
            op1.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(s1).Bind(mats["trail_rl"])
            trail_rl_ops.append(op1)

            s2 = UsdGeom.Sphere.Define(stage, f"/World/VidTrail/bs_{idx}")
            s2.CreateRadiusAttr(0.020)
            op2 = UsdGeom.Xformable(s2).AddTranslateOp()
            op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(s2).Bind(mats["trail_bs"])
            trail_bs_ops.append(op2)

        cam = env.scene["cam"]
        dt = h_cfg.policy_dt

        for sc_cfg in chosen:
            sp = specs_map[sc_cfg["scenario_id"]]
            total_steps = int(round(sp.duration_s / dt))
            out_mp4 = vid_dir / sc_cfg["filename"]
            preview_png = vid_dir / f"preview_{sc_cfg['scenario_id']}.png"

            # Hide old trail beads before starting new scenario
            for op1, op2 in zip(trail_rl_ops, trail_bs_ops):
                op1.Set(Gf.Vec3d(0.0, 0.0, -10.0))
                op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))

            # Env 0 = RL, Env 1 = Baseline (identical scenario spec!)
            env.set_eval_specs([sp, sp])
            obs, _ = env.reset()

            # Launch ffmpeg pipe to encode crisp H.264 yuv420p MP4 directly
            ff_cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_mp4),
            ]
            proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None

            cam_off = np.array(sc_cfg["cam_offset"], dtype=np.float64)
            cam_look = np.array(sp.init_pos, dtype=np.float64)
            cam_eye = cam_look + cam_off
            err_hist_rl: list[float] = []
            err_hist_bs: list[float] = []
            n_frames = 0
            trail_idx = 0
            t_sc = time.perf_counter()
            mid_frame = max(1, (total_steps // stride_steps) * 65 // 100)

            with torch.inference_mode():
                for st in range(total_steps):
                    a_rl = torch.clamp(policy_fn(TensorDict(obs, batch_size=[2])), -1.0, 1.0)
                    actions = torch.zeros(2, ACTION_DIM, device=env.device)
                    actions[0] = a_rl[0]
                    actions[1] = 0.0  # Zero-residual baseline!
                    obs, _, _, _, _ = env.step(actions)
                    tel = env.last_telemetry

                    p_rl = tel["pos_local"][0].detach().cpu().numpy()
                    p_bs = tel["pos_local"][1].detach().cpu().numpy()
                    p_ref = tel["pos_ref"][0].detach().cpu().numpy()
                    v_rl = float(torch.linalg.norm(tel["vel_w"][0]).item())
                    v_bs = float(torch.linalg.norm(tel["vel_w"][1]).item())
                    e_rl = float(np.linalg.norm(p_ref - p_rl))
                    e_bs = float(np.linalg.norm(p_ref - p_bs))
                    ez_rl = float(abs(p_ref[2] - p_rl[2]))
                    ez_bs = float(abs(p_ref[2] - p_bs[2]))

                    if st % stride_steps != 0:
                        continue

                    err_hist_rl.append(e_rl)
                    err_hist_bs.append(e_bs)

                    q_all = xyzw_to_wxyz(env._t(env.drone.data.root_quat_w)).detach().cpu().numpy()
                    q_rl, q_bs = q_all[0], q_all[1]

                    # Update USD visual proxies in shared world arena
                    rl_t.Set(Gf.Vec3d(float(p_rl[0]), float(p_rl[1]), float(p_rl[2])))
                    rl_o.Set(Gf.Quatf(float(q_rl[0]), float(q_rl[1]), float(q_rl[2]), float(q_rl[3])))
                    bs_t.Set(Gf.Vec3d(float(p_bs[0]), float(p_bs[1]), float(p_bs[2])))
                    bs_o.Set(Gf.Quatf(float(q_bs[0]), float(q_bs[1]), float(q_bs[2]), float(q_bs[3])))

                    # Spin propeller blade bars
                    spin_ang = (st * 47.0) % 360.0
                    for idx_p, (r1, r2) in enumerate(zip(rl_props, bs_props)):
                        sgn = 1.0 if idx_p in (0, 3) else -1.0
                        r1.Set(float(sgn * spin_ang + idx_p * 45.0))
                        r2.Set(float(sgn * spin_ang + idx_p * 45.0))

                    # Update glowing target sphere & vertical altitude drop-pole
                    tz = max(0.05, float(p_ref[2]))
                    tgt_t.Set(Gf.Vec3d(float(p_ref[0]), float(p_ref[1]), tz))
                    pole_t.Set(Gf.Vec3d(float(p_ref[0]), float(p_ref[1]), 0.5 * tz))
                    pole_s.Set(Gf.Vec3f(1.0, 1.0, tz))

                    # Drop breadcrumb trail bead every 4 rendered frames
                    if n_frames % 4 == 0:
                        trail_rl_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_rl[0]), float(p_rl[1]), float(p_rl[2])))
                        trail_bs_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_bs[0]), float(p_bs[1]), float(p_bs[2])))
                        trail_idx += 1

                    # Smooth cinematic follow camera keeping RL drone, Baseline drone & Target framed
                    des_look = 0.55 * p_rl + 0.30 * p_ref + 0.15 * p_bs
                    des_look[2] = max(1.1, des_look[2] - 0.15)
                    cam_look = 0.88 * cam_look + 0.12 * des_look
                    des_eye = cam_look + cam_off
                    des_eye[2] = max(1.5, des_eye[2])
                    cam_eye = 0.88 * cam_eye + 0.12 * des_eye
                    cam.set_world_poses_from_view(
                        eyes=torch.tensor([cam_eye.tolist(), cam_eye.tolist()], dtype=torch.float32, device=env.device),
                        targets=torch.tensor([cam_look.tolist(), cam_look.tolist()], dtype=torch.float32, device=env.device),
                    )
                    env.sim.render()
                    cam.update(dt=dt * stride_steps)
                    rgb = cam.data.output["rgb"]
                    rgb_t = rgb.torch if hasattr(rgb, "torch") else rgb
                    frame_rgb = rgb_t[0, ..., :3].detach().cpu().numpy()

                    ef_n = float(torch.linalg.norm(tel["ext_force_w"][0]).item())
                    et_nm = float(torch.linalg.norm(tel["ext_torque_b"][0]).item())
                    a_np = tel["action_issued"][0].detach().cpu().numpy()
                    frame_bgr = _draw_hud(
                        frame_rgb,
                        title=sc_cfg["title"],
                        subtitle=sc_cfg["subtitle"],
                        t_s=(st + 1) * dt,
                        dur_s=sp.duration_s,
                        rl_pos_err=e_rl,
                        rl_z_err=ez_rl,
                        rl_spd=v_rl,
                        bs_pos_err=e_bs,
                        bs_z_err=ez_bs,
                        bs_spd=v_bs,
                        rl_action=a_np,
                        ext_force_n=ef_n,
                        ext_torque_nm=et_nm,
                        err_hist_rl=err_hist_rl,
                        err_hist_bs=err_hist_bs,
                    )
                    proc.stdin.write(frame_bgr.tobytes())
                    if n_frames == mid_frame:
                        cv2.imwrite(str(preview_png), frame_bgr)
                    n_frames += 1

            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit {ret} on {out_mp4}")
            size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
            elapsed_sc = time.perf_counter() - t_sc
            rec = {
                "scenario_id": sp.scenario_id,
                "video_path": str(out_mp4),
                "preview_png": str(preview_png),
                "frames": n_frames,
                "fps": fps,
                "resolution": f"{width}x{height}",
                "size_mb": round(size_mb, 2),
                "render_time_s": round(elapsed_sc, 1),
                "final_rl_pos_err_m": round(err_hist_rl[-1], 4) if err_hist_rl else None,
                "final_bs_pos_err_m": round(err_hist_bs[-1], 4) if err_hist_bs else None,
            }
            manifest.append(rec)
            print(
                f"[VIDEO DONE] {out_mp4.name}: {n_frames} frames ({size_mb:.2f} MB) in {elapsed_sc:.1f}s "
                f"| final err RL={rec['final_rl_pos_err_m']}m vs Base={rec['final_bs_pos_err_m']}m",
                flush=True,
            )

        summary = {
            "checkpoint": str(checkpoint_path),
            "total_time_s": round(time.perf_counter() - t_all, 1),
            "videos": manifest,
        }
        (vid_dir / "videos_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        env.close()

    return summary


def play_in_isaac_gui(
    h_cfg: HierarchicalConfig,
    *,
    checkpoint_path: Path,
    scenario_ids: list[str] | None = None,
    show_baseline: bool = True,
    follow_cam: bool = False,
    speed: float = 1.0,
    loop: bool = True,
) -> None:
    """Launch interactive Isaac Sim GUI viewport playing live dual-drone (RL vs Baseline) scenarios."""
    import os
    import warp as wp

    wp.config.enable_backward = False
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")

    from isaaclab.app import launch_simulation
    from tensordict import TensorDict

    from haique27_rl.envs.haique27_env_cfg import build_env_cfg, build_ppo_runner_cfg

    specs_map = {sp.scenario_id: sp for sp in build_evaluation_suite(h_cfg)}
    if scenario_ids:
        chosen = []
        for sid in scenario_ids:
            match = next((c for c in VIDEO_SCENARIOS if c["scenario_id"] == sid), None)
            if match is not None:
                chosen.append(match)
            elif sid in specs_map:
                sp = specs_map[sid]
                chosen.append(
                    {
                        "scenario_id": sid,
                        "title": f"{sid} ({sp.label})",
                        "subtitle": "",
                        "cam_offset": (2.3, -3.2, 1.5),
                    }
                )
            else:
                raise ValueError(f"Unknown scenario_id={sid!r}. Valid examples: {[c['scenario_id'] for c in VIDEO_SCENARIOS]}")
    else:
        # Start with P2P stable hover (most visually dramatic), then cycle through all 5 showcases
        order = ["F2_04", "F1_06", "F3_00", "F4_02", "F5_00"]
        chosen = [next(c for c in VIDEO_SCENARIOS if c["scenario_id"] == sid) for sid in order]

    env_cfg = build_env_cfg(h_cfg, num_envs=2, eval_mode=True, enable_sensor_noise=True, seed=101)
    # Render at 50 Hz (every 2 policy steps = 10 physics substeps) for smooth interactive GUI
    env_cfg.sim.render_interval = h_cfg.timing.decimation * 2

    def _shrink_physx(pcfg):
        for attr, val in (
            ("gpu_max_rigid_contact_count", 2**14),
            ("gpu_max_rigid_patch_count", 2**12),
            ("gpu_found_lost_pairs_capacity", 2**13),
            ("gpu_found_lost_aggregate_pairs_capacity", 2**13),
            ("gpu_total_aggregate_pairs_capacity", 2**13),
            ("gpu_collision_stack_size", 2**20),
            ("gpu_heap_capacity", 2**21),
            ("gpu_temp_buffer_capacity", 2**20),
            ("gpu_max_soft_body_contacts", 2**10),
            ("gpu_max_particle_contacts", 2**10),
        ):
            if hasattr(pcfg, attr):
                setattr(pcfg, attr, val)

    _shrink_physx(env_cfg.sim.physics)

    with launch_simulation(env_cfg, {"headless": False, "visualizer": ["kit"]}) as physics_cfg:
        if physics_cfg is not None:
            _shrink_physx(physics_cfg)
            env_cfg.sim.physics = physics_cfg

        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

        from haique27_rl.envs.haique27_env import HierarchicalFlightEnv

        env_cfg.scene.ground.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.14, 0.17, 0.21), roughness=0.85
        )
        env_cfg.scene.light.spawn = sim_utils.DomeLightCfg(intensity=920.0, color=(0.82, 0.88, 0.96))
        env_cfg.scene.sun = AssetBaseCfg(
            prim_path="/World/sun",
            spawn=sim_utils.DistantLightCfg(intensity=3100.0, color=(1.0, 0.98, 0.92)),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.82, 0.42, 0.38, 0.0)),
        )

        env = HierarchicalFlightEnv(env_cfg)
        vec_env = RslRlVecEnvWrapper(env, clip_actions=h_cfg.ppo.clip_actions)
        ppo_cfg = build_ppo_runner_cfg(h_cfg, max_iterations=1, device=str(env.device))
        runner = create_rsl_rl_runner(vec_env, ppo_cfg, log_dir=None)
        runner.load(str(checkpoint_path), map_location=str(env.device))
        policy_fn = runner.get_inference_policy(device=str(env.device))

        import omni.kit.app
        import omni.usd
        from pxr import Gf, UsdGeom, UsdShade

        kit_app = omni.kit.app.get_app()
        stage = omni.usd.get_context().get_stage()
        for env_i in range(2):
            gp = stage.GetPrimAtPath(f"/World/envs/env_{env_i}/Drone/Geometry")
            if gp.IsValid():
                UsdGeom.Imageable(gp).MakeInvisible()

        mats = {
            "carbon": _make_mat(stage, "/World/GuiMats/carbon", (0.08, 0.08, 0.10), 0.35, 0.30),
            "titanium": _make_mat(stage, "/World/GuiMats/titanium", (0.62, 0.65, 0.70), 0.25, 0.85),
            "prop_f": _make_mat(stage, "/World/GuiMats/prop_f", (0.98, 0.36, 0.05), 0.25, 0.10, (0.22, 0.05, 0.0)),
            "prop_r": _make_mat(stage, "/World/GuiMats/prop_r", (0.22, 0.26, 0.35), 0.30, 0.15),
            "gold": _make_mat(stage, "/World/GuiMats/gold", (0.90, 0.70, 0.15), 0.25, 0.75),
            "jetson": _make_mat(stage, "/World/GuiMats/jetson", (0.12, 0.65, 0.30), 0.35, 0.20),
            "gps": _make_mat(stage, "/World/GuiMats/gps", (0.38, 0.42, 0.48), 0.40, 0.15),
            "battery": _make_mat(stage, "/World/GuiMats/battery", (0.10, 0.36, 0.84), 0.30, 0.10),
            "ghost_body": _make_mat(stage, "/World/GuiMats/ghost_body", (0.25, 0.72, 0.92), 0.30, 0.20, (0.05, 0.22, 0.32), opacity=0.48),
            "ghost_prop": _make_mat(stage, "/World/GuiMats/ghost_prop", (0.45, 0.85, 0.98), 0.25, 0.10, (0.08, 0.25, 0.35), opacity=0.45),
            "target": _make_mat(stage, "/World/GuiMats/target", (0.10, 0.95, 0.40), 0.20, 0.0, (0.12, 0.65, 0.22)),
            "pole": _make_mat(stage, "/World/GuiMats/pole", (0.18, 0.85, 0.42), 0.40, 0.0, (0.06, 0.30, 0.12)),
            "grid": _make_mat(stage, "/World/GuiMats/grid", (0.34, 0.41, 0.50), 0.80, 0.0),
            "grid_ax": _make_mat(stage, "/World/GuiMats/grid_ax", (0.55, 0.64, 0.74), 0.60, 0.0),
            "trail_rl": _make_mat(stage, "/World/GuiMats/trail_rl", (1.0, 0.55, 0.08), 0.25, 0.0, (0.45, 0.22, 0.02)),
            "trail_bs": _make_mat(stage, "/World/GuiMats/trail_bs", (0.25, 0.78, 0.98), 0.30, 0.0, (0.06, 0.26, 0.38)),
        }

        for i in range(-8, 9):
            mk = "grid_ax" if i == 0 else "grid"
            w_line = 0.035 if i == 0 else 0.020
            for ax_n, sx, sy, px, py in [("x", 16.0, w_line, 0.0, float(i)), ("y", w_line, 16.0, float(i), 0.0)]:
                c = UsdGeom.Cube.Define(stage, f"/World/GuiGrid/l_{ax_n}_{i + 8}")
                c.CreateSizeAttr(1.0)
                xf = UsdGeom.Xformable(c)
                xf.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.004))
                xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, 0.004))
                UsdShade.MaterialBindingAPI(c).Bind(mats[mk])

        rl_t, rl_o, rl_props = _build_haique27_visual(stage, "/World/VisDroneRL", mats, ghost=False)
        bs_t, bs_o, bs_props = _build_haique27_visual(stage, "/World/VisDroneBase", mats, ghost=True)
        if not show_baseline:
            bs_t.Set(Gf.Vec3d(0.0, 0.0, -20.0))

        tgt_sp = UsdGeom.Sphere.Define(stage, "/World/VisTarget")
        tgt_sp.CreateRadiusAttr(0.085)
        tgt_t = UsdGeom.Xformable(tgt_sp).AddTranslateOp()
        UsdShade.MaterialBindingAPI(tgt_sp).Bind(mats["target"])

        pole = UsdGeom.Cylinder.Define(stage, "/World/VisTargetPole")
        pole.CreateRadiusAttr(0.012)
        pole.CreateHeightAttr(1.0)
        pole.CreateAxisAttr("Z")
        pole_xf = UsdGeom.Xformable(pole)
        pole_t = pole_xf.AddTranslateOp()
        pole_s = pole_xf.AddScaleOp()
        UsdShade.MaterialBindingAPI(pole).Bind(mats["pole"])

        n_trail = 80
        trail_rl_ops, trail_bs_ops = [], []
        for idx in range(n_trail):
            s1 = UsdGeom.Sphere.Define(stage, f"/World/GuiTrail/rl_{idx}")
            s1.CreateRadiusAttr(0.024)
            op1 = UsdGeom.Xformable(s1).AddTranslateOp()
            op1.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(s1).Bind(mats["trail_rl"])
            trail_rl_ops.append(op1)

            s2 = UsdGeom.Sphere.Define(stage, f"/World/GuiTrail/bs_{idx}")
            s2.CreateRadiusAttr(0.020)
            op2 = UsdGeom.Xformable(s2).AddTranslateOp()
            op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(s2).Bind(mats["trail_bs"])
            trail_bs_ops.append(op2)

        dt = h_cfg.policy_dt
        step_wall_dt = dt / max(float(speed), 0.1)
        print(
            "\n=== ISAAC SIM GUI LIVE PLAYBACK STARTED ===\n"
            "  Full-color Orange/Green drone = Hierarchical RL (Stage 3)\n"
            "  Translucent Cyan ghost drone  = Zero-Res Baseline (Outer+PID)\n"
            "  Glowing Green sphere          = Target Reference\n"
            "  Mouse: Alt+Left orbit | Middle pan | Scroll zoom | Close window or Ctrl+C to exit.\n",
            flush=True,
        )

        first_camera_set = False
        while kit_app.is_running():
            for sc_cfg in chosen:
                if not kit_app.is_running():
                    break
                sp = specs_map[sc_cfg["scenario_id"]]
                total_steps = int(round(sp.duration_s / dt))
                for op1, op2 in zip(trail_rl_ops, trail_bs_ops):
                    op1.Set(Gf.Vec3d(0.0, 0.0, -10.0))
                    op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))

                env.set_eval_specs([sp, sp])
                obs, _ = env.reset()
                cam_off = np.array(sc_cfg["cam_offset"], dtype=np.float64)
                cam_look = np.array(sp.init_pos, dtype=np.float64)
                cam_eye = cam_look + cam_off
                if not first_camera_set or follow_cam:
                    try:
                        env.sim.set_camera_view(eye=cam_eye.tolist(), target=cam_look.tolist())
                        first_camera_set = True
                    except Exception:
                        pass

                print(f"\n[PLAY] {sc_cfg['scenario_id']}: {sc_cfg['title']}", flush=True)
                if sc_cfg.get("subtitle"):
                    print(f"       {sc_cfg['subtitle']}", flush=True)

                trail_idx = 0
                with torch.inference_mode():
                    for st in range(total_steps):
                        if not kit_app.is_running():
                            break
                        t_step_start = time.perf_counter()

                        a_rl = torch.clamp(policy_fn(TensorDict(obs, batch_size=[2])), -1.0, 1.0)
                        actions = torch.zeros(2, ACTION_DIM, device=env.device)
                        actions[0] = a_rl[0]
                        actions[1] = 0.0
                        obs, _, _, _, _ = env.step(actions)
                        tel = env.last_telemetry

                        if st % 2 == 0:
                            p_rl = tel["pos_local"][0].detach().cpu().numpy()
                            p_bs = tel["pos_local"][1].detach().cpu().numpy()
                            p_ref = tel["pos_ref"][0].detach().cpu().numpy()
                            q_all = xyzw_to_wxyz(env._t(env.drone.data.root_quat_w)).detach().cpu().numpy()
                            q_rl, q_bs = q_all[0], q_all[1]

                            rl_t.Set(Gf.Vec3d(float(p_rl[0]), float(p_rl[1]), float(p_rl[2])))
                            rl_o.Set(Gf.Quatf(float(q_rl[0]), float(q_rl[1]), float(q_rl[2]), float(q_rl[3])))
                            if show_baseline:
                                bs_t.Set(Gf.Vec3d(float(p_bs[0]), float(p_bs[1]), float(p_bs[2])))
                                bs_o.Set(Gf.Quatf(float(q_bs[0]), float(q_bs[1]), float(q_bs[2]), float(q_bs[3])))

                            spin_ang = (st * 47.0) % 360.0
                            for idx_p, (r1, r2) in enumerate(zip(rl_props, bs_props)):
                                sgn = 1.0 if idx_p in (0, 3) else -1.0
                                r1.Set(float(sgn * spin_ang + idx_p * 45.0))
                                r2.Set(float(sgn * spin_ang + idx_p * 45.0))

                            tz = max(0.05, float(p_ref[2]))
                            tgt_t.Set(Gf.Vec3d(float(p_ref[0]), float(p_ref[1]), tz))
                            pole_t.Set(Gf.Vec3d(float(p_ref[0]), float(p_ref[1]), 0.5 * tz))
                            pole_s.Set(Gf.Vec3f(1.0, 1.0, tz))

                            if st % 12 == 0:
                                trail_rl_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_rl[0]), float(p_rl[1]), float(p_rl[2])))
                                if show_baseline:
                                    trail_bs_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_bs[0]), float(p_bs[1]), float(p_bs[2])))
                                trail_idx += 1

                            if follow_cam:
                                des_look = 0.60 * p_rl + 0.40 * p_ref
                                des_look[2] = max(1.1, des_look[2] - 0.15)
                                cam_look = 0.90 * cam_look + 0.10 * des_look
                                cam_eye = cam_look + cam_off
                                cam_eye[2] = max(1.5, cam_eye[2])
                                env.sim.set_camera_view(eye=cam_eye.tolist(), target=cam_look.tolist())

                            if st % 100 == 0 or st == total_steps - 1:
                                e_rl = float(np.linalg.norm(p_ref - p_rl))
                                ez_rl = float(abs(p_ref[2] - p_rl[2]))
                                e_bs = float(np.linalg.norm(p_ref - p_bs))
                                ez_bs = float(abs(p_ref[2] - p_bs[2]))
                                print(
                                    f"  t={st * dt:5.2f}s | RL 3D={e_rl:.3f}m (Z={ez_rl:.3f}m) | Base 3D={e_bs:.3f}m (Z={ez_bs:.3f}m)",
                                    flush=True,
                                )

                        rem = step_wall_dt - (time.perf_counter() - t_step_start)
                        if rem > 0.001:
                            time.sleep(rem)

            if not loop:
                break

        env.close()
