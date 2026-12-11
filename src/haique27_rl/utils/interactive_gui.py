"""Interactive Isaac Sim 6.2 GUI for live Haique27 Point-to-Point Move & Stable Hover control.

Supports THREE simultaneous control methods inside the Isaac Sim GUI:
  1. Native omni.ui floating control panel (X/Y/Z/Yaw sliders, preset waypoints, Mass DR, Wind, Push & Torque buttons).
  2. Direct 3D mouse dragging of the glowing green target sphere (/World/VisTarget) with Isaac Sim's Move Gizmo (W).
  3. Keyboard teleop inside Isaac Sim:
       - Arrow keys or I/K/J/L : Move target X / Y
       - PageUp/PageDown or U/O: Move target Z (altitude)
       - N / M                 : Rotate target Yaw
       - H or Space            : Return Home (0, 0, 2.5)
       - P                     : Inject 4.5 N external force push (0.35 s)
       - T                     : Inject 800 deg/s^2 roll torque impulse (0.10 s)
       - BackSpace             : Reset drone & clear trail
"""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from haique27_rl.utils.math_utils import xyzw_to_wxyz

from haique27_rl.envs.config import ACTION_DIM, DEG2RAD, HierarchicalConfig
from haique27_rl.envs.haique27_env import EvalScenarioSpec
from haique27_rl.models.onnx_export import StandaloneActorMLP
from haique27_rl.utils.video_recorder import _build_haique27_visual, _make_mat


def _compact_physx_for_gui(physics_cfg) -> None:
    """Shrink PhysX GPU contact/heap buffers for 2-drone GUI so it fits comfortably in <=3.5 GiB free VRAM."""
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
        if hasattr(physics_cfg, attr):
            setattr(physics_cfg, attr, val)


def _load_lightweight_actor(checkpoint_path: Path, h_cfg: HierarchicalConfig, device: str | torch.device) -> StandaloneActorMLP:
    """Load just the 189 KB Actor MLP directly (avoids allocating full PPO Critic/RolloutStorage VRAM)."""
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    actor = StandaloneActorMLP(h_cfg.actor_dim, h_cfg.ppo.actor_hidden_dims, h_cfg.ppo.activation)
    mapped = {k: v for k, v in ckpt["actor_state_dict"].items() if k.startswith("mlp.")}
    actor.load_state_dict(mapped, strict=True)
    actor.to(device)
    actor.eval()
    return actor


def run_interactive_gui(
    h_cfg: HierarchicalConfig,
    *,
    checkpoint_path: Path,
    show_baseline: bool = True,
    follow_cam: bool = False,
    speed: float = 1.0,
) -> None:
    """Launch real Isaac Sim 6.2 GUI with live interactive point-to-point drone control."""
    import warp as wp

    wp.config.enable_backward = False
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")

    from isaaclab.app import launch_simulation

    from haique27_rl.envs.haique27_env_cfg import build_env_cfg

    # Infinite-feel interactive session (never auto-resets every 12 s)
    h_gui = HierarchicalConfig.from_dict(h_cfg.to_dict())
    h_gui.timing.episode_length_s = 12.0  # keep allocation compact; we pin episode_length_buf below

    env_cfg = build_env_cfg(h_gui, num_envs=2, eval_mode=True, enable_sensor_noise=True, seed=101)
    env_cfg.sim.render_interval = h_gui.timing.decimation * 2  # 50 Hz smooth GUI rendering
    _compact_physx_for_gui(env_cfg.sim.physics)

    with launch_simulation(env_cfg, {"headless": False, "visualizer": ["kit"]}) as physics_cfg:
        if physics_cfg is not None:
            _compact_physx_for_gui(physics_cfg)
            env_cfg.sim.physics = physics_cfg

        import carb.input
        import isaaclab.sim as sim_utils
        import omni.appwindow
        import omni.kit.app
        import omni.ui as ui
        import omni.usd
        from isaaclab.assets import AssetBaseCfg
        from pxr import Gf, UsdGeom, UsdShade

        from haique27_rl.envs.haique27_env import HierarchicalFlightEnv

        # Studio lighting & floor material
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
        actor = _load_lightweight_actor(checkpoint_path, h_gui, device=env.device)

        kit_app = omni.kit.app.get_app()
        stage = omni.usd.get_context().get_stage()
        for env_i in range(2):
            gp = stage.GetPrimAtPath(f"/World/envs/env_{env_i}/Drone/Geometry")
            if gp.IsValid():
                UsdGeom.Imageable(gp).MakeInvisible()

        mats = {
            "carbon": _make_mat(stage, "/World/CtrlMats/carbon", (0.08, 0.08, 0.10), 0.35, 0.30),
            "titanium": _make_mat(stage, "/World/CtrlMats/titanium", (0.62, 0.65, 0.70), 0.25, 0.85),
            "prop_f": _make_mat(stage, "/World/CtrlMats/prop_f", (0.98, 0.36, 0.05), 0.25, 0.10, (0.22, 0.05, 0.0)),
            "prop_r": _make_mat(stage, "/World/CtrlMats/prop_r", (0.22, 0.26, 0.35), 0.30, 0.15),
            "gold": _make_mat(stage, "/World/CtrlMats/gold", (0.90, 0.70, 0.15), 0.25, 0.75),
            "jetson": _make_mat(stage, "/World/CtrlMats/jetson", (0.12, 0.65, 0.30), 0.35, 0.20),
            "gps": _make_mat(stage, "/World/CtrlMats/gps", (0.38, 0.42, 0.48), 0.40, 0.15),
            "battery": _make_mat(stage, "/World/CtrlMats/battery", (0.10, 0.36, 0.84), 0.30, 0.10),
            "ghost_body": _make_mat(stage, "/World/CtrlMats/ghost_body", (0.25, 0.72, 0.92), 0.30, 0.20, (0.05, 0.22, 0.32), opacity=0.45),
            "ghost_prop": _make_mat(stage, "/World/CtrlMats/ghost_prop", (0.45, 0.85, 0.98), 0.25, 0.10, (0.08, 0.25, 0.35), opacity=0.42),
            "target": _make_mat(stage, "/World/CtrlMats/target", (0.10, 0.95, 0.40), 0.20, 0.0, (0.15, 0.72, 0.25)),
            "pole": _make_mat(stage, "/World/CtrlMats/pole", (0.18, 0.85, 0.42), 0.40, 0.0, (0.06, 0.30, 0.12)),
            "grid": _make_mat(stage, "/World/CtrlMats/grid", (0.34, 0.41, 0.50), 0.80, 0.0),
            "grid_ax": _make_mat(stage, "/World/CtrlMats/grid_ax", (0.55, 0.64, 0.74), 0.60, 0.0),
            "trail_rl": _make_mat(stage, "/World/CtrlMats/trail_rl", (1.0, 0.55, 0.08), 0.25, 0.0, (0.45, 0.22, 0.02)),
            "trail_bs": _make_mat(stage, "/World/CtrlMats/trail_bs", (0.25, 0.78, 0.98), 0.30, 0.0, (0.06, 0.26, 0.38)),
        }

        # 1 m arena floor grid (-8..+8 m)
        for i in range(-8, 9):
            mk = "grid_ax" if i == 0 else "grid"
            w_line = 0.035 if i == 0 else 0.020
            for ax_n, sx, sy, px, py in [("x", 16.0, w_line, 0.0, float(i)), ("y", w_line, 16.0, float(i), 0.0)]:
                c = UsdGeom.Cube.Define(stage, f"/World/CtrlGrid/l_{ax_n}_{i + 8}")
                c.CreateSizeAttr(1.0)
                xf = UsdGeom.Xformable(c)
                xf.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.004))
                xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, 0.004))
                UsdShade.MaterialBindingAPI(c).Bind(mats[mk])

        rl_t, rl_o, rl_props = _build_haique27_visual(stage, "/World/VisDroneRL", mats, ghost=False)
        bs_t, bs_o, bs_props = _build_haique27_visual(stage, "/World/VisDroneBase", mats, ghost=True)

        # Draggable glowing green target sphere + vertical drop-pole
        tgt_sp = UsdGeom.Sphere.Define(stage, "/World/VisTarget")
        tgt_sp.CreateRadiusAttr(0.11)
        tgt_t = UsdGeom.Xformable(tgt_sp).AddTranslateOp()
        tgt_t.Set(Gf.Vec3d(0.0, 0.0, 2.5))
        UsdShade.MaterialBindingAPI(tgt_sp).Bind(mats["target"])

        pole = UsdGeom.Cylinder.Define(stage, "/World/VisTargetPole")
        pole.CreateRadiusAttr(0.012)
        pole.CreateHeightAttr(1.0)
        pole.CreateAxisAttr("Z")
        pole_xf = UsdGeom.Xformable(pole)
        pole_t = pole_xf.AddTranslateOp()
        pole_s = pole_xf.AddScaleOp()
        UsdShade.MaterialBindingAPI(pole).Bind(mats["pole"])

        n_trail = 90
        trail_rl_ops, trail_bs_ops = [], []
        for idx in range(n_trail):
            s1 = UsdGeom.Sphere.Define(stage, f"/World/CtrlTrail/rl_{idx}")
            s1.CreateRadiusAttr(0.022)
            op1 = UsdGeom.Xformable(s1).AddTranslateOp()
            op1.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(s1).Bind(mats["trail_rl"])
            trail_rl_ops.append(op1)

            s2 = UsdGeom.Sphere.Define(stage, f"/World/CtrlTrail/bs_{idx}")
            s2.CreateRadiusAttr(0.018)
            op2 = UsdGeom.Xformable(s2).AddTranslateOp()
            op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(s2).Bind(mats["trail_bs"])
            trail_bs_ops.append(op2)

        # Shared interactive control state
        state: dict[str, Any] = {
            "target": [0.0, 0.0, 2.5],
            "prev_target": [0.0, 0.0, 2.5],
            "vel_ff": [0.0, 0.0, 0.0],
            "yaw_deg": 0.0,
            "last_usd_target": [0.0, 0.0, 2.5],
            "usd_dirty": True,
            "agility": "normal",
            "agility_dirty": False,
            "mass_scale": 1.0,
            "mass_dirty": False,
            "wind_xy": [0.0, 0.0],
            "push_steps": 0,
            "push_vec": [4.5, 0.0, 0.0],
            "torque_steps": 0,
            "torque_vec": [float(h_gui.powertrain.inertia_nom[0] * 800.0 * DEG2RAD), 0.0, 0.0],
            "show_baseline": bool(show_baseline),
            "follow_cam": bool(follow_cam),
            "reset_req": False,
            "keys_held": set(),
            "syncing_ui": False,
            "move_active": False,
            "move_start_step": 0,
            "move_v_peak": 0.0,
            "move_settle_hold": 0,
            "last_v_peak": 0.0,
            "last_settle_s": None,
        }

        # Initialize UI models (sliders + live telemetry labels)
        m_x = ui.SimpleFloatModel(0.0)
        m_y = ui.SimpleFloatModel(0.0)
        m_z = ui.SimpleFloatModel(2.5)
        m_yaw = ui.SimpleFloatModel(0.0)
        m_wx = ui.SimpleFloatModel(0.0)
        m_wy = ui.SimpleFloatModel(0.0)
        m_base = ui.SimpleBoolModel(bool(show_baseline))
        m_fcam = ui.SimpleBoolModel(bool(follow_cam))

        def _sync_sliders_from_state() -> None:
            state["syncing_ui"] = True
            m_x.set_value(float(state["target"][0]))
            m_y.set_value(float(state["target"][1]))
            m_z.set_value(float(state["target"][2]))
            m_yaw.set_value(float(state["yaw_deg"]))
            state["syncing_ui"] = False

        def _set_target(x: float, y: float, z: float, yaw_deg: float | None = None, *, sync_ui: bool = True) -> None:
            state["target"][0] = float(np.clip(x, -7.0, 7.0))
            state["target"][1] = float(np.clip(y, -7.0, 7.0))
            state["target"][2] = float(np.clip(z, 0.55, 5.5))
            if yaw_deg is not None:
                state["yaw_deg"] = float(((yaw_deg + 180.0) % 360.0) - 180.0)
            state["usd_dirty"] = True
            if sync_ui:
                _sync_sliders_from_state()

        def _on_slider_change(_model):
            if state["syncing_ui"]:
                return
            _set_target(m_x.as_float, m_y.as_float, m_z.as_float, m_yaw.as_float, sync_ui=False)

        def _on_wind_change(_model):
            state["wind_xy"][0] = float(m_wx.as_float)
            state["wind_xy"][1] = float(m_wy.as_float)

        def _on_base_change(model):
            state["show_baseline"] = bool(model.as_bool)
            if not state["show_baseline"]:
                bs_t.Set(Gf.Vec3d(0.0, 0.0, -20.0))
                for op2 in trail_bs_ops:
                    op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))

        def _on_fcam_change(model):
            state["follow_cam"] = bool(model.as_bool)

        m_x.add_value_changed_fn(_on_slider_change)
        m_y.add_value_changed_fn(_on_slider_change)
        m_z.add_value_changed_fn(_on_slider_change)
        m_yaw.add_value_changed_fn(_on_slider_change)
        m_wx.add_value_changed_fn(_on_wind_change)
        m_wy.add_value_changed_fn(_on_wind_change)
        m_base.add_value_changed_fn(_on_base_change)
        m_fcam.add_value_changed_fn(_on_fcam_change)

        def _set_agility(profile: str) -> None:
            state["agility"] = str(profile).lower()
            state["agility_dirty"] = True

        def _set_mass(scale: float) -> None:
            state["mass_scale"] = float(scale)
            state["mass_dirty"] = True

        def _trigger_push() -> None:
            state["push_steps"] = 35  # 0.35 s @ 100 Hz

        def _trigger_torque() -> None:
            state["torque_steps"] = 10  # 0.10 s @ 100 Hz

        def _trigger_reset() -> None:
            state["reset_req"] = True

        # Build floating omni.ui Control Panel inside Isaac Sim
        ctrl_win = ui.Window(
            "Haique27 Point-to-Point Control",
            width=385,
            height=660,
            dockPreference=ui.DockPreference.RIGHT_TOP,
        )
        lbl_status = None
        lbl_rl = None
        lbl_bs = None
        lbl_p2p = None
        lbl_mass = None
        lbl_agil = None
        with ctrl_win.frame:
            with ui.ScrollingFrame():
                with ui.VStack(spacing=6, style={"margin": 6}):
                    ui.Label("Target Point (Sliders, Keys, or Drag Green Sphere!)", style={"font_size": 14, "color": 0xFF77EE99})

                    def _slider_row(name: str, model, vmin: float, vmax: float):
                        with ui.HStack(height=22, spacing=6):
                            ui.Label(name, width=82)
                            ui.FloatSlider(model=model, min=vmin, max=vmax, step=0.05)

                    _slider_row("Target X (m)", m_x, -6.0, 6.0)
                    _slider_row("Target Y (m)", m_y, -6.0, 6.0)
                    _slider_row("Target Z (m)", m_z, 0.6, 5.0)
                    _slider_row("Yaw (deg)", m_yaw, -180.0, 180.0)

                    ui.Spacer(height=4)
                    ui.Label("Quick Point-to-Point Presets", style={"color": 0xFFCCCCCC})
                    with ui.HStack(height=28, spacing=4):
                        ui.Button("Home (0,0,2.5)", clicked_fn=lambda: _set_target(0.0, 0.0, 2.5, 0.0))
                        ui.Button("Pt A (3,0,3.0)", clicked_fn=lambda: _set_target(3.0, 0.0, 3.0, 45.0))
                    with ui.HStack(height=28, spacing=4):
                        ui.Button("Pt B (2,2.5,2.0)", clicked_fn=lambda: _set_target(2.0, 2.5, 2.0, 90.0))
                        ui.Button("Pt C (-2.5,-2,3.2)", clicked_fn=lambda: _set_target(-2.5, -2.0, 3.2, -90.0))
                    with ui.HStack(height=28, spacing=4):
                        ui.Button(
                            "Random 3D Waypoint",
                            clicked_fn=lambda: _set_target(
                                random.uniform(-3.5, 3.5),
                                random.uniform(-3.5, 3.5),
                                random.uniform(1.1, 3.8),
                                random.uniform(-180.0, 180.0),
                            ),
                        )
                        ui.Button("Reset Drone", clicked_fn=_trigger_reset)

                    ui.Spacer(height=4)
                    ui.Label("Nudge Target (+/- 1.0 m)", style={"color": 0xFFCCCCCC})
                    with ui.HStack(height=26, spacing=4):
                        ui.Button("-X", clicked_fn=lambda: _set_target(state["target"][0] - 1.0, state["target"][1], state["target"][2]))
                        ui.Button("+X", clicked_fn=lambda: _set_target(state["target"][0] + 1.0, state["target"][1], state["target"][2]))
                        ui.Button("-Y", clicked_fn=lambda: _set_target(state["target"][0], state["target"][1] - 1.0, state["target"][2]))
                        ui.Button("+Y", clicked_fn=lambda: _set_target(state["target"][0], state["target"][1] + 1.0, state["target"][2]))
                        ui.Button("-Z", clicked_fn=lambda: _set_target(state["target"][0], state["target"][1], state["target"][2] - 0.5))
                        ui.Button("+Z", clicked_fn=lambda: _set_target(state["target"][0], state["target"][1], state["target"][2] + 0.5))

                    ui.Spacer(height=6)
                    ui.Label("Flight Agility Mode (Sqrt-P Cascade + Velocity DOB)", style={"font_size": 14, "color": 0xFFFFAA55})
                    lbl_agil = ui.Label("Mode: NORMAL (v_max=6.0 m/s, tilt=45 deg)")
                    with ui.HStack(height=26, spacing=4):
                        ui.Button("Smooth (3.2 m/s)", clicked_fn=lambda: _set_agility("smooth"))
                        ui.Button("Normal (6.0 m/s)", clicked_fn=lambda: _set_agility("normal"))
                        ui.Button("Sport (7.5 m/s)", clicked_fn=lambda: _set_agility("sport"))

                    ui.Spacer(height=6)
                    ui.Label("Live Disturbance & Mass DR Test", style={"font_size": 14, "color": 0xFF66BBFF})
                    lbl_mass = ui.Label(f"Current Mass Scale: 1.00x ({h_gui.powertrain.mass_nom:.3f} kg)")
                    with ui.HStack(height=26, spacing=4):
                        ui.Button("0.85x (-15%)", clicked_fn=lambda: _set_mass(0.85))
                        ui.Button("1.00x (Nom)", clicked_fn=lambda: _set_mass(1.00))
                        ui.Button("1.15x (+15%)", clicked_fn=lambda: _set_mass(1.15))
                        ui.Button("1.20x (OOD)", clicked_fn=lambda: _set_mass(1.20))

                    _slider_row("Wind X (N)", m_wx, -3.0, 3.0)
                    _slider_row("Wind Y (N)", m_wy, -3.0, 3.0)
                    with ui.HStack(height=28, spacing=4):
                        ui.Button("Zero Wind", clicked_fn=lambda: (m_wx.set_value(0.0), m_wy.set_value(0.0)))
                        ui.Button("Push 4.5 N (P)", clicked_fn=_trigger_push)
                        ui.Button("Torque 800 dps^2 (T)", clicked_fn=_trigger_torque)

                    ui.Spacer(height=4)
                    with ui.HStack(height=22, spacing=12):
                        with ui.HStack(spacing=4):
                            ui.CheckBox(model=m_base, width=18)
                            ui.Label("Show Cyan Baseline Ghost")
                        with ui.HStack(spacing=4):
                            ui.CheckBox(model=m_fcam, width=18)
                            ui.Label("Follow Cam")

                    ui.Spacer(height=6)
                    ui.Label("Live Telemetry", style={"font_size": 14, "color": 0xFFFFCC66})
                    lbl_status = ui.Label("Status: HOVER LOCKED", style={"color": 0xFF77EE99})
                    lbl_rl = ui.Label("RL (Orange): pos=(0,0,2.5) err=0.000m Z=0.000m")
                    lbl_bs = ui.Label("Baseline (Cyan): err=0.000m Z=0.000m")
                    lbl_p2p = ui.Label("Last P2P: v_peak=0.00 m/s | Settle(<10cm)=--", style={"color": 0xFF99EEFF})
                    ui.Spacer(height=4)
                    ui.Label(
                        "Keys: Arrows or I/K/J/L (XY) | PgUp/PgDn or U/O (Z)\n"
                        "      N/M (Yaw) | H/Space (Home) | P (Push) | T (Torque)\n"
                        "      Click Green Sphere + W key to drag in 3D!",
                        style={"font_size": 11, "color": 0xFFAAAAAA},
                    )

        # Subscribe to Isaac Sim keyboard events (Arrow keys + I/K/J/L/U/O/N/M/H/Space/P/T/BackSpace)
        input_iface = carb.input.acquire_input_interface()
        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        key_map = {
            carb.input.KeyboardInput.UP: "px",
            carb.input.KeyboardInput.I: "px",
            carb.input.KeyboardInput.DOWN: "nx",
            carb.input.KeyboardInput.K: "nx",
            carb.input.KeyboardInput.LEFT: "py",
            carb.input.KeyboardInput.J: "py",
            carb.input.KeyboardInput.RIGHT: "ny",
            carb.input.KeyboardInput.L: "ny",
            carb.input.KeyboardInput.PAGE_UP: "pz",
            carb.input.KeyboardInput.U: "pz",
            carb.input.KeyboardInput.PAGE_DOWN: "nz",
            carb.input.KeyboardInput.O: "nz",
            carb.input.KeyboardInput.N: "pyaw",
            carb.input.KeyboardInput.M: "nyaw",
        }

        def _on_key_event(event, *_args) -> bool:
            act = key_map.get(event.input)
            if event.type in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_REPEAT):
                if act is not None:
                    state["keys_held"].add(act)
                elif event.type == carb.input.KeyboardEventType.KEY_PRESS:
                    if event.input in (carb.input.KeyboardInput.H, carb.input.KeyboardInput.SPACE):
                        _set_target(0.0, 0.0, 2.5, 0.0)
                    elif event.input == carb.input.KeyboardInput.P:
                        _trigger_push()
                    elif event.input == carb.input.KeyboardInput.T:
                        _trigger_torque()
                    elif event.input == carb.input.KeyboardInput.BACKSPACE:
                        _trigger_reset()
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                if act is not None:
                    state["keys_held"].discard(act)
            return True

        key_sub = input_iface.subscribe_to_keyboard_events(keyboard, _on_key_event)

        # Initial scenario spec at (0, 0, 2.5)
        T = h_gui.episode_steps
        init_spec = EvalScenarioSpec(
            scenario_id="interactive_p2p",
            group="F2",
            label="interactive_p2p",
            is_bench=False,
            duration_s=12.0,
            init_pos=(0.0, 0.0, 2.5),
            init_rpy_deg=(0.0, 0.0, 0.0),
            mass_scale=1.0,
            inertia_scale=(1.0, 1.0, 1.0),
            delay_steps=1,
            pos_ref_traj=np.tile(np.array([[0.0, 0.0, 2.5]], dtype=np.float32), (T, 1)),
            yaw_ref_traj=np.zeros(T, dtype=np.float32),
            ext_force_w_traj=np.zeros((T, 3), dtype=np.float32),
            ext_torque_b_traj=np.zeros((T, 3), dtype=np.float32),
            noise_seed=2026,
        )
        env.set_eval_specs([init_spec, init_spec])
        obs, _ = env.reset()
        # Real long-duration outdoor EKF2 fuses compass/GPS so yaw does NOT drift linearly past 90 deg after 2 minutes!
        env.obs_adapter.yaw_drift_rate.zero_()
        env.obs_adapter.yaw_bias.clamp_(-3.0 * DEG2RAD, 3.0 * DEG2RAD)

        cam_off = np.array([2.8, -3.6, 1.8], dtype=np.float64)
        cam_look = np.array([0.0, 0.0, 2.3], dtype=np.float64)
        cam_eye = cam_look + cam_off
        try:
            env.sim.set_camera_view(eye=cam_eye.tolist(), target=cam_look.tolist())
        except Exception:
            pass

        dt = h_gui.policy_dt
        step_wall_dt = dt / max(float(speed), 0.1)
        step_idx = 0
        trail_idx = 0

        print(
            "\n=== HAIQUE27 INTERACTIVE ISAAC SIM GUI READY ===\n"
            "  Control Panel : 'Haique27 Point-to-Point Control' window inside Isaac Sim\n"
            "  3D Mouse Drag : Click the glowing Green Target Sphere & press W to move it anywhere in 3D!\n"
            "  Keyboard      : Arrows or I/K/J/L (XY) | PgUp/PgDn or U/O (Z) | N/M (Yaw)\n"
            "                  H/Space (Home) | P (4.5N Push) | T (Torque Kick) | BackSpace (Reset)\n",
            flush=True,
        )

        try:
            with torch.inference_mode():
                while kit_app.is_running():
                    t_start = time.perf_counter()

                    # 1. Handle full reset button / BackSpace
                    if state["reset_req"]:
                        state["reset_req"] = False
                        init_spec.mass_scale = state["mass_scale"]
                        env.set_eval_specs([init_spec, init_spec])
                        obs, _ = env.reset()
                        env.obs_adapter.yaw_drift_rate.zero_()
                        env.obs_adapter.yaw_bias.clamp_(-3.0 * DEG2RAD, 3.0 * DEG2RAD)
                        for op1, op2 in zip(trail_rl_ops, trail_bs_ops):
                            op1.Set(Gf.Vec3d(0.0, 0.0, -10.0))
                            op2.Set(Gf.Vec3d(0.0, 0.0, -10.0))
                        _set_target(0.0, 0.0, 2.5, 0.0)
                        step_idx = 0

                    # 2. Apply live Agility Profile & Mass DR switches immediately
                    if state["agility_dirty"]:
                        state["agility_dirty"] = False
                        env.outer_loop.set_agility_profile(state["agility"])
                        if lbl_agil is not None:
                            amap = {
                                "smooth": "Mode: SMOOTH (v_max=3.2 m/s, tilt=32 deg)",
                                "normal": "Mode: NORMAL (v_max=6.0 m/s, tilt=45 deg)",
                                "sport": "Mode: SPORT (v_max=7.5 m/s, tilt=50 deg)",
                            }
                            lbl_agil.text = amap.get(state["agility"], f"Mode: {state['agility'].upper()}")

                    if state["mass_dirty"]:
                        state["mass_dirty"] = False
                        env.mass_scale.fill_(state["mass_scale"])
                        env._apply_mass_inertia(torch.tensor([0, 1], dtype=torch.long, device=env.device))
                        if lbl_mass is not None:
                            lbl_mass.text = f"Current Mass Scale: {state['mass_scale']:.2f}x ({h_gui.powertrain.mass_nom * state['mass_scale']:.3f} kg)"

                    # 3. Check if user dragged the green target sphere in the 3D viewport!
                    if not state["usd_dirty"]:
                        usd_v = tgt_t.Get()
                        if usd_v is not None:
                            ux, uy, uz = float(usd_v[0]), float(usd_v[1]), float(usd_v[2])
                            lx, ly, lz = state["last_usd_target"]
                            if (ux - lx) ** 2 + (uy - ly) ** 2 + (uz - lz) ** 2 > 1e-4:
                                state["target"][0] = float(np.clip(ux, -7.0, 7.0))
                                state["target"][1] = float(np.clip(uy, -7.0, 7.0))
                                state["target"][2] = float(np.clip(uz, 0.55, 5.5))
                                state["last_usd_target"] = list(state["target"])
                                _sync_sliders_from_state()

                    # 4. Keyboard continuous target movement (scales with Smooth/Normal/Sport preset)
                    held = state["keys_held"]
                    if held:
                        dx = (1.0 if "px" in held else 0.0) - (1.0 if "nx" in held else 0.0)
                        dy = (1.0 if "py" in held else 0.0) - (1.0 if "ny" in held else 0.0)
                        dz = (1.0 if "pz" in held else 0.0) - (1.0 if "nz" in held else 0.0)
                        dyaw = (1.0 if "pyaw" in held else 0.0) - (1.0 if "nyaw" in held else 0.0)
                        if dx != 0.0 or dy != 0.0 or dz != 0.0 or dyaw != 0.0:
                            k_xy = {"smooth": 2.2, "normal": 3.5, "sport": 5.0}.get(state["agility"], 3.5)
                            k_z = {"smooth": 1.5, "normal": 2.2, "sport": 3.0}.get(state["agility"], 2.2)
                            _set_target(
                                state["target"][0] + dx * k_xy * dt,
                                state["target"][1] + dy * k_xy * dt,
                                state["target"][2] + dz * k_z * dt,
                                state["yaw_deg"] + dyaw * 110.0 * dt,
                                sync_ui=True,
                            )

                    # 4b. Compute target velocity feedforward (smooth dragging/keys) vs discrete P2P jump timer
                    cur_tgt = np.array(state["target"], dtype=np.float64)
                    prev_tgt = np.array(state["prev_target"], dtype=np.float64)
                    dp_tgt = cur_tgt - prev_tgt
                    dp_norm = float(np.linalg.norm(dp_tgt))
                    if dp_norm > 0.35:
                        # Discrete waypoint jump (preset button / nudge) -> zero FF & start settling stopwatch!
                        state["vel_ff"] = [0.0, 0.0, 0.0]
                        state["move_active"] = True
                        state["move_start_step"] = step_idx
                        state["move_v_peak"] = 0.0
                        state["move_settle_hold"] = 0
                        state["last_settle_s"] = None
                    else:
                        raw_v = np.clip(dp_tgt / dt, -6.0, 6.0)
                        v_prev = np.array(state["vel_ff"], dtype=np.float64)
                        v_ff = 0.70 * v_prev + 0.30 * raw_v
                        if float(np.linalg.norm(v_ff)) < 0.02:
                            v_ff[:] = 0.0
                        state["vel_ff"] = v_ff.tolist()
                    state["prev_target"] = cur_tgt.tolist()

                    # 5. Push live target, velocity feedforward, yaw, wind, force push, and torque impulse into env buffers
                    # Pin episode_length_buf so the env NEVER auto-truncates at 12 s, and keep long-horizon EKF2 bias bounded!
                    env.episode_length_buf.fill_(1)
                    env.obs_adapter.yaw_drift_rate.zero_()
                    env.obs_adapter.yaw_bias.clamp_(-3.0 * DEG2RAD, 3.0 * DEG2RAD)
                    env.obs_adapter.sim_time_s.clamp_(max=10.0)
                    env.obs_adapter.gyro_bias.clamp_(-1.0 * DEG2RAD, 1.0 * DEG2RAD)
                    tx, ty, tz = state["target"]
                    tgt_t_gpu = torch.tensor([tx, ty, tz], dtype=torch.float32, device=env.device)
                    vel_ff_gpu = torch.tensor(state["vel_ff"], dtype=torch.float32, device=env.device)
                    env._eval_pos_ref[:, 1] = tgt_t_gpu
                    env._eval_pos_ref[:, 2] = tgt_t_gpu
                    env._eval_vel_ref[:, 1] = vel_ff_gpu
                    env._eval_vel_ref[:, 2] = vel_ff_gpu
                    env._eval_yaw_ref[:, 1] = float(state["yaw_deg"] * DEG2RAD)
                    env._eval_yaw_ref[:, 2] = float(state["yaw_deg"] * DEG2RAD)

                    fx, fy, fz = state["wind_xy"][0], state["wind_xy"][1], 0.0
                    if state["push_steps"] > 0:
                        fx += state["push_vec"][0]
                        fy += state["push_vec"][1]
                        fz += state["push_vec"][2]
                        state["push_steps"] -= 1
                    ef_gpu = torch.tensor([fx, fy, fz], dtype=torch.float32, device=env.device)
                    env._eval_ext_force_w[:, 1] = ef_gpu
                    env._eval_ext_force_w[:, 2] = ef_gpu

                    if state["torque_steps"] > 0:
                        et_gpu = torch.tensor(state["torque_vec"], dtype=torch.float32, device=env.device)
                        state["torque_steps"] -= 1
                    else:
                        et_gpu = torch.zeros(3, dtype=torch.float32, device=env.device)
                    env._eval_ext_torque_b[:, 1] = et_gpu
                    env._eval_ext_torque_b[:, 2] = et_gpu

                    # 6. Step RL policy (env 0) + Zero-Res Baseline (env 1)
                    a_rl = actor(obs["policy"])
                    actions = torch.zeros(2, ACTION_DIM, device=env.device)
                    actions[0] = a_rl[0]
                    actions[1] = 0.0
                    obs, _, _, _, _ = env.step(actions)
                    tel = env.last_telemetry

                    # 6b. Track live P2P peak speed & settling stopwatch (<0.10 m & <0.15 m/s held for 0.10 s)
                    if state["move_active"]:
                        p_rl_now = tel["pos_local"][0].detach().cpu().numpy()
                        v_rl_now = float(torch.linalg.norm(tel["vel_w"][0]).item())
                        e_rl_now = float(np.linalg.norm(np.array([tx, ty, tz]) - p_rl_now))
                        state["move_v_peak"] = max(state["move_v_peak"], v_rl_now)
                        state["last_v_peak"] = state["move_v_peak"]
                        if e_rl_now < 0.10 and v_rl_now < 0.15:
                            state["move_settle_hold"] += 1
                            if state["move_settle_hold"] >= 10:
                                state["last_settle_s"] = (step_idx - state["move_start_step"] - 9) * dt
                                state["move_active"] = False
                        else:
                            state["move_settle_hold"] = 0

                    # 7. Update 3D visuals at 50 Hz
                    if step_idx % 2 == 0:
                        p_rl = tel["pos_local"][0].detach().cpu().numpy()
                        p_bs = tel["pos_local"][1].detach().cpu().numpy()
                        q_all = xyzw_to_wxyz(env._t(env.drone.data.root_quat_w)).detach().cpu().numpy()
                        q_rl, q_bs = q_all[0], q_all[1]

                        rl_t.Set(Gf.Vec3d(float(p_rl[0]), float(p_rl[1]), float(p_rl[2])))
                        rl_o.Set(Gf.Quatf(float(q_rl[0]), float(q_rl[1]), float(q_rl[2]), float(q_rl[3])))
                        if state["show_baseline"]:
                            bs_t.Set(Gf.Vec3d(float(p_bs[0]), float(p_bs[1]), float(p_bs[2])))
                            bs_o.Set(Gf.Quatf(float(q_bs[0]), float(q_bs[1]), float(q_bs[2]), float(q_bs[3])))

                        spin_ang = (step_idx * 47.0) % 360.0
                        for idx_p, (r1, r2) in enumerate(zip(rl_props, bs_props)):
                            sgn = 1.0 if idx_p in (0, 3) else -1.0
                            r1.Set(float(sgn * spin_ang + idx_p * 45.0))
                            r2.Set(float(sgn * spin_ang + idx_p * 45.0))

                        # Only write USD target position when updated via UI/keyboard (never fights mouse gizmo!)
                        if state["usd_dirty"]:
                            tgt_t.Set(Gf.Vec3d(tx, ty, tz))
                            state["last_usd_target"] = [tx, ty, tz]
                            state["usd_dirty"] = False
                        pole_t.Set(Gf.Vec3d(tx, ty, 0.5 * tz))
                        pole_s.Set(Gf.Vec3f(1.0, 1.0, max(0.05, tz)))

                        if step_idx % 10 == 0:
                            trail_rl_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_rl[0]), float(p_rl[1]), float(p_rl[2])))
                            if state["show_baseline"]:
                                trail_bs_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p_bs[0]), float(p_bs[1]), float(p_bs[2])))
                            trail_idx += 1

                        if state["follow_cam"]:
                            des_look = 0.65 * p_rl + 0.35 * np.array([tx, ty, tz])
                            des_look[2] = max(1.1, des_look[2] - 0.15)
                            cam_look = 0.90 * cam_look + 0.10 * des_look
                            cam_eye = cam_look + cam_off
                            cam_eye[2] = max(1.5, cam_eye[2])
                            env.sim.set_camera_view(eye=cam_eye.tolist(), target=cam_look.tolist())

                        # Update UI telemetry labels at 10 Hz
                        if step_idx % 10 == 0 and lbl_status is not None:
                            p_ref_np = np.array([tx, ty, tz], dtype=np.float64)
                            e_rl = float(np.linalg.norm(p_ref_np - p_rl))
                            ez_rl = float(abs(tz - p_rl[2]))
                            v_rl = float(torch.linalg.norm(tel["vel_w"][0]).item())
                            e_bs = float(np.linalg.norm(p_ref_np - p_bs))
                            ez_bs = float(abs(tz - p_bs[2]))
                            if state["push_steps"] > 0 or state["torque_steps"] > 0:
                                lbl_status.text = "Status: DISTURBANCE INJECTED!"
                            elif e_rl < 0.15 and v_rl < 0.15:
                                lbl_status.text = f"Status: HOVER LOCKED (err={e_rl:.3f}m)"
                            else:
                                lbl_status.text = f"Status: MOVING TO TARGET (dist={e_rl:.2f}m)"
                            lbl_rl.text = f"RL (Orange): ({p_rl[0]:+.2f},{p_rl[1]:+.2f},{p_rl[2]:.2f}) err={e_rl:.3f}m Z={ez_rl:.3f}m v={v_rl:.2f}"
                            lbl_bs.text = f"Base (Cyan): err={e_bs:.3f}m Z={ez_bs:.3f}m"
                            if lbl_p2p is not None:
                                st_str = f"{state['last_settle_s']:.2f} s" if state["last_settle_s"] is not None else "moving..."
                                lbl_p2p.text = f"Last P2P: v_peak={state['last_v_peak']:.2f} m/s | Settle(<10cm)={st_str}"

                    step_idx += 1
                    rem = step_wall_dt - (time.perf_counter() - t_start)
                    if rem > 0.001:
                        time.sleep(rem)
        finally:
            try:
                input_iface.unsubscribe_to_keyboard_events(keyboard, key_sub)
            except Exception:
                pass
            env.close()
