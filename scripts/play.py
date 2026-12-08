#!/usr/bin/env python3
"""Interactive Isaac Sim 6.2 RTX 3D playground for trained Haique27 RL policies.

Studio RTX 3D environment styled after the reference Haique27 interactive testbed
with default smooth Follow-Chase camera, live 3D wind vector arrow, and real-time
physics/sensor parameter controls (without leaving any non-physical shortcuts):

1. Camera modes (`C` key or UI buttons, Follow-Chase active by default):
   - Follow Chase, Close-Up Hover, Top Overhead, and Free Mouse Orbit.
2. Live 4-DoF Target control (ENU):
   - Auto / Manual switch, X/Y/Z/Yaw sliders, preset waypoints (Home, Sprint,
     7m Flip, Random 3D), +/-1m nudge buttons, 3D green sphere Move Gizmo (`W`),
     keyboard teleop, and terminal stdin commands.
3. Live Wind Field (Polar Wind Speed/Dir <-> X/Y synced + Gust sigma + Z scale):
   - Set Wind Speed (N) & Direction (deg) or Wind X/Y directly, tune OU Gust
     turbulence from 0 N (pure steady wind) to 1.5 N (turbulent gusts), adjust
     Z wind scale, or restore the environment's ABL random storm.
4. Live Vehicle Physics & Sensor DR (all backed by PhysX & propulsion/EKF2):
   - Payload / Mass Scale (0.75x - 1.60x), CoM X/Y offset (+/-25 mm), Thrust
     Gain (0.70x - 1.25x), Inertia Scale, Motor Tau (15 - 70 ms), Action Delay
     (0 - 45 ms), EKF2 Obs Noise scale (0.0x - 2.0x), and Push / Torque kicks.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import threading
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
from isaaclab.app import add_launcher_args, launch_simulation

from export_onnx import load_rsl_rl_actor_from_checkpoint
from haique27_rl.dynamics import ctbr_to_raw_action
from haique27_rl.dynamics.propulsion import F_QUAD_MAX_NOMINAL, GRAVITY_STD
from haique27_rl.envs import Haique27Env, Haique27EnvCfg
from haique27_rl.utils.math_utils import quat_apply_inverse_xyzw, quat_xyzw_to_wxyz
from render_video import _build_haique27_visual, _make_mat
from train import _resolve_repo_path, apply_yaml_to_env_cfg, load_yaml_config

CAM_MODES: tuple[str, ...] = ("follow", "close", "top", "free")


class _PlayEnv(Haique27Env):
    """Haique27Env extended with live GUI impulse forces, EKF2 noise scaling, and wind/physics overrides."""

    def __init__(self, cfg: Haique27EnvCfg) -> None:
        self._base_enable_wind = bool(cfg.enable_wind)
        self._base_enable_obs_noise = bool(cfg.enable_obs_noise)
        self._base_wind_z_scale = float(cfg.wind_z_scale)
        self._base_ekf2_noise = copy.deepcopy(cfg.ekf2_noise)
        self._base_white_noise = copy.deepcopy(cfg.obs_noise_std)
        super().__init__(cfg=cfg)
        self.gui_ext_force_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.gui_ext_torque_b = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.latest_total_wind_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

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
        wind_base = self.aero.step_wind(dt=self.physics_dt)
        wind_w = wind_base + self.gui_ext_force_w
        self.latest_total_wind_w.copy_(wind_w)
        wind_b = quat_apply_inverse_xyzw(quat_xyzw, wind_w)

        forces_b = torch.stack(
            [
                drag_b[:, 0] + wind_b[:, 0],
                drag_b[:, 1] + wind_b[:, 1],
                f_thrust_ge + drag_b[:, 2] + wind_b[:, 2],
            ],
            dim=-1,
        )
        # Match Haique27Env CoM torque convention cleanly while injecting live torque impulse
        torques_b = tau_actual + self.gui_ext_torque_b - torch.cross(-self.com_offset, wind_b, dim=-1)

        self.drone.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces_b.unsqueeze(1),
            torques=torques_b.unsqueeze(1),
            positions=-self.com_offset.unsqueeze(1),
            body_ids=self._body_ids,
            is_global=False,
        )

    def apply_obs_noise_scale(self, scale: float) -> None:
        """Scale live EKF2 / legacy sensor noise parameters and reset drift buffers."""
        s = max(0.0, float(scale))
        self.cfg.enable_obs_noise = s > 1e-4
        for field_name in (
            "grav_bias_std",
            "grav_white_std",
            "ang_vel_bias_std",
            "ang_vel_white_std",
            "rel_pos_ou_sigma",
            "rel_pos_white_std",
            "lin_vel_ou_sigma",
            "lin_vel_white_std",
            "yaw_bias_std",
            "yaw_white_std",
        ):
            setattr(self.cfg.ekf2_noise, field_name, float(getattr(self._base_ekf2_noise, field_name)) * s)
        for field_name in ("projected_gravity", "lin_vel", "ang_vel", "rel_pos_err", "yaw_rad"):
            setattr(self.cfg.obs_noise_std, field_name, float(getattr(self._base_white_noise, field_name)) * s)
        self._reset_obs_noise_state(self._env_arange)

    def apply_custom_wind(
        self,
        wind_x: float,
        wind_y: float,
        gust_sigma: float,
        z_scale: float,
    ) -> None:
        """Apply custom steady+gust world-ENU wind across all active environments."""
        use_wind = abs(wind_x) > 1e-4 or abs(wind_y) > 1e-4 or float(gust_sigma) > 1e-4
        self.cfg.enable_wind = use_wind
        self.aero.cfg.enable_wind = use_wind
        self.aero.cfg.wind_z_scale = max(0.0, float(z_scale))
        n = self.num_envs
        mean_t = torch.tensor([[float(wind_x), float(wind_y), 0.0]], dtype=torch.float32, device=self.device).expand(n, 3)
        sig_t = torch.full((n,), max(0.0, float(gust_sigma)), dtype=torch.float32, device=self.device)
        self.set_domain_params(wind_mean=mean_t, wind_sigma=sig_t)

    def restore_env_wind(self) -> None:
        """Restore the mode's default ABL/random wind configuration."""
        self.cfg.enable_wind = self._base_enable_wind
        self.aero.cfg.enable_wind = self._base_enable_wind
        self.aero.cfg.wind_z_scale = self._base_wind_z_scale
        self._randomize_domain_params(self._env_arange)


class InteractivePlayState:
    """Thread-safe shared state bridging omni.ui sliders, 3D gizmo, keyboard, stdin, and PhysX loop."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 1.5,
        yaw_deg: float = 0.0,
        cam_mode: str = "follow",
    ) -> None:
        self._lock = threading.Lock()
        # Target & motion
        self.manual = False
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.yaw_deg = float(yaw_deg)
        self.usd_dirty = True
        self.last_usd_target = [self.x, self.y, self.z]

        # Camera
        self.cam_mode = cam_mode if cam_mode in CAM_MODES else "follow"
        self.cam_zoom = 3.8
        self.cam_reset_snap = True

        # Live Wind Field
        self.wind_custom = False
        self.wind_speed = 0.0
        self.wind_dir_deg = 0.0
        self.wind_x = 0.0
        self.wind_y = 0.0
        self.wind_gust_sigma = 0.0
        self.wind_z_scale = 0.35
        self.wind_dirty = False
        self.restore_env_wind_req = False

        # Live Vehicle Physics & Disturbances
        self.mass_scale = 1.0
        self.com_x_mm = 0.0
        self.com_y_mm = 0.0
        self.thrust_gain = 1.0
        self.inertia_scale = 1.0
        self.motor_tau_ms = 30.0
        self.action_delay_ms = 0
        self.obs_noise_scale = 1.0
        self.phys_dirty = False
        self.noise_dirty = False
        self.phys_override_active = False

        self.push_steps = 0
        self.push_force_n = 4.5
        self.torque_steps = 0
        self.reset_req = False
        self.restore_nominal_req = False
        self.keys_held: set[str] = set()

        # P2P telemetry timers
        self.move_active = False
        self.move_start_step = 0
        self.move_v_peak = 0.0
        self.move_settle_hold = 0
        self.last_v_peak = 0.0
        self.last_settle_s: float | None = None

    def set_target(self, x: float, y: float, z: float, yaw_deg: float | None = None, *, manual: bool = True) -> None:
        with self._lock:
            self.x = float(np.clip(x, -6.0, 6.0))
            self.y = float(np.clip(y, -6.0, 6.0))
            self.z = float(np.clip(z, 0.45, 5.5))
            if yaw_deg is not None:
                self.yaw_deg = float(((yaw_deg + 180.0) % 360.0) - 180.0)
            self.manual = bool(manual)
            self.usd_dirty = True

    def set_manual(self, enabled: bool) -> None:
        with self._lock:
            self.manual = bool(enabled)

    def snapshot_target(self) -> tuple[bool, float, float, float, float]:
        with self._lock:
            return self.manual, self.x, self.y, self.z, self.yaw_deg

    def set_wind_polar(
        self,
        speed: float,
        dir_deg: float,
        *,
        gust: float | None = None,
        z_scale: float | None = None,
    ) -> None:
        with self._lock:
            spd = float(np.clip(speed, 0.0, 5.0))
            ang = float(dir_deg) % 360.0
            rad = math.radians(ang)
            self.wind_speed = spd
            self.wind_dir_deg = ang
            self.wind_x = spd * math.cos(rad)
            self.wind_y = spd * math.sin(rad)
            if gust is not None:
                self.wind_gust_sigma = float(np.clip(gust, 0.0, 1.5))
            if z_scale is not None:
                self.wind_z_scale = float(np.clip(z_scale, 0.0, 1.0))
            self.wind_custom = True
            self.wind_dirty = True

    def set_wind_xy(
        self,
        wx: float,
        wy: float,
        *,
        gust: float | None = None,
        z_scale: float | None = None,
    ) -> None:
        with self._lock:
            cx = float(np.clip(wx, -5.0, 5.0))
            cy = float(np.clip(wy, -5.0, 5.0))
            self.wind_x = cx
            self.wind_y = cy
            self.wind_speed = min(5.0, math.hypot(cx, cy))
            if math.hypot(cx, cy) > 1e-3:
                self.wind_dir_deg = math.degrees(math.atan2(cy, cx)) % 360.0
            if gust is not None:
                self.wind_gust_sigma = float(np.clip(gust, 0.0, 1.5))
            if z_scale is not None:
                self.wind_z_scale = float(np.clip(z_scale, 0.0, 1.0))
            self.wind_custom = True
            self.wind_dirty = True

    def sync_from_env(self, env: _PlayEnv) -> None:
        """Read current live domain parameters from env[0] into state."""
        with self._lock:
            self.mass_scale = float(env.mass_scale[0].item())
            self.com_x_mm = float(env.com_offset[0, 0].item()) * 1000.0
            self.com_y_mm = float(env.com_offset[0, 1].item()) * 1000.0
            self.thrust_gain = float(env.thrust_gain[0].item())
            self.inertia_scale = float(env.inertia_scale[0].item())
            self.motor_tau_ms = float(env.motor_tau[0].item()) * 1000.0
            self.action_delay_ms = int(env.action_delay_steps[0].item()) * 5
            self.wind_x = float(env.wind_mean_w[0, 0].item())
            self.wind_y = float(env.wind_mean_w[0, 1].item())
            self.wind_speed = min(5.0, math.hypot(self.wind_x, self.wind_y))
            if math.hypot(self.wind_x, self.wind_y) > 1e-3:
                self.wind_dir_deg = math.degrees(math.atan2(self.wind_y, self.wind_x)) % 360.0
            self.wind_gust_sigma = float(env.wind_sigma[0].item())
            self.wind_z_scale = float(env.aero.cfg.wind_z_scale)
            self.obs_noise_scale = 1.0 if env.cfg.enable_obs_noise else 0.0


def _sync_ui_models(state: InteractivePlayState, ui_sync: dict[str, Any]) -> None:
    """Safely push state values to omni.ui slider/checkbox models without re-triggering callbacks."""
    if not ui_sync:
        return
    try:
        ui_sync["updating"] = True
        manual, x, y, z, yaw_deg = state.snapshot_target()
        for key, val in (
            ("manual", manual),
            ("x", x),
            ("y", y),
            ("z", z),
            ("yaw", yaw_deg),
            ("cam_zoom", state.cam_zoom),
            ("wind_speed", state.wind_speed),
            ("wind_dir", state.wind_dir_deg),
            ("wx", state.wind_x),
            ("wy", state.wind_y),
            ("wind_gust", state.wind_gust_sigma),
            ("wind_z_scale", state.wind_z_scale),
            ("mass", state.mass_scale),
            ("com_x", state.com_x_mm),
            ("com_y", state.com_y_mm),
            ("thrust_gain", state.thrust_gain),
            ("inertia", state.inertia_scale),
            ("motor_tau", state.motor_tau_ms),
            ("delay_ms", float(state.action_delay_ms)),
            ("obs_noise", state.obs_noise_scale),
        ):
            if key in ui_sync:
                ui_sync[key].set_value(val)
        if "cam_lbl" in ui_sync:
            cam_names = {
                "follow": "Cam: FOLLOW CHASE (C to cycle)",
                "close": "Cam: CLOSE-UP HOVER (C to cycle)",
                "top": "Cam: TOP OVERHEAD (C to cycle)",
                "free": "Cam: FREE ORBIT (mouse unlocked)",
            }
            ui_sync["cam_lbl"].text = cam_names.get(state.cam_mode, f"Cam: {state.cam_mode.upper()}")
        if "wind_src_lbl" in ui_sync:
            ui_sync["wind_src_lbl"].text = (
                "Wind Source: CUSTOM (Polar / XY / Gust Sliders)"
                if state.wind_custom
                else "Wind Source: ENV ABL DEFAULT (auto-switches on slider move)"
            )
    except Exception:
        pass
    finally:
        ui_sync["updating"] = False


def _start_stdin_listener(state: InteractivePlayState, ui_sync: dict[str, Any]) -> None:
    """Listen for non-blocking terminal commands when launched from an interactive shell."""
    if not sys.stdin or not sys.stdin.isatty():
        return

    def _worker() -> None:
        print(
            "[play] Terminal commands ready: 'x y z [yaw_deg]' (e.g. '1.5 -1.0 2.5 90'), 'home', or 'auto'.",
            flush=True,
        )
        for line in sys.stdin:
            cmd = line.strip()
            if not cmd:
                continue
            low = cmd.lower()
            if low == "auto":
                state.set_manual(False)
                _sync_ui_models(state, ui_sync)
                print("[play] Target mode -> AUTO", flush=True)
                continue
            if low == "home":
                state.set_target(0.0, 0.0, 1.5, 0.0)
                _sync_ui_models(state, ui_sync)
                print("[play] Target -> HOME (0.0, 0.0, 1.5, yaw=0 deg)", flush=True)
                continue
            parts = cmd.replace(",", " ").split()
            if len(parts) in (3, 4):
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    yaw_deg = float(parts[3]) if len(parts) == 4 else None
                    state.set_target(x, y, z, yaw_deg)
                    _sync_ui_models(state, ui_sync)
                    _, sx, sy, sz, syaw = state.snapshot_target()
                    print(f"[play] Target -> ({sx:.2f}, {sy:.2f}, {sz:.2f}, yaw={syaw:.1f} deg)", flush=True)
                except ValueError:
                    print(f"[play] Invalid numbers: {cmd}", flush=True)
            else:
                print("[play] Usage: 'x y z [yaw_deg]' | 'home' | 'auto'", flush=True)

    threading.Thread(target=_worker, daemon=True).start()


def _build_target_ui(
    state: InteractivePlayState,
    ui_sync: dict[str, Any],
    nom_mass_kg: float,
) -> object | None:
    """Create a rich docked omni.ui studio control panel for 4-DoF target, camera, wind, and physics tuning."""
    try:
        import omni.ui as ui
    except Exception:
        return None

    win = ui.Window(
        "HaiQueV6 Interactive Control",
        width=420,
        height=820,
        dockPreference=ui.DockPreference.RIGHT_TOP,
    )

    def _slider_row(label: str, key: str, vmin: float, vmax: float, init: float, step: float = 0.05) -> Any:
        with ui.HStack(height=21, spacing=6):
            ui.Label(label, width=116)
            slider = ui.FloatSlider(min=vmin, max=vmax, step=step)
            slider.model.set_value(init)
            ui_sync[key] = slider.model
        return slider.model

    def _jump_to(tx: float, ty: float, tz: float, tyaw: float) -> None:
        state.set_target(tx, ty, tz, tyaw, manual=True)
        _sync_ui_models(state, ui_sync)

    def _cycle_cam(target_mode: str | None = None) -> None:
        if target_mode is None:
            nxt = CAM_MODES[(CAM_MODES.index(state.cam_mode) + 1) % len(CAM_MODES)]
        else:
            nxt = target_mode
        state.cam_mode = nxt
        state.cam_reset_snap = True
        _sync_ui_models(state, ui_sync)

    def _trigger_push(force_n: float = 4.5) -> None:
        state.push_force_n = float(force_n)
        state.push_steps = 18  # 0.36 s @ 50 Hz

    def _trigger_torque() -> None:
        state.torque_steps = 5  # 0.10 s @ 50 Hz

    with win.frame:
        with ui.ScrollingFrame():
            with ui.VStack(spacing=5, height=0, style={"margin": 6}):
                # --- Section 1: 4-DoF Target & Camera ---
                ui.Label("1. Target & Follow Camera (ENU)", style={"font_size": 15, "color": 0xFF77EE99})
                with ui.HStack(height=21):
                    ui.Label("Manual Target Override:", width=160)
                    cb_man = ui.CheckBox(width=24)
                    cb_man.model.set_value(state.manual)
                    ui_sync["manual"] = cb_man.model

                m_x = _slider_row("Target X (m):", "x", -6.0, 6.0, state.x)
                m_y = _slider_row("Target Y (m):", "y", -6.0, 6.0, state.y)
                m_z = _slider_row("Target Z (m):", "z", 0.5, 5.0, state.z)
                m_yaw = _slider_row("Yaw (deg):", "yaw", -180.0, 180.0, state.yaw_deg, step=1.0)

                def _on_target_slider(_m: Any) -> None:
                    if ui_sync.get("updating"):
                        return
                    state.set_target(m_x.as_float, m_y.as_float, m_z.as_float, m_yaw.as_float)
                    if not cb_man.model.as_bool:
                        ui_sync["updating"] = True
                        cb_man.model.set_value(True)
                        ui_sync["updating"] = False

                cb_man.model.add_value_changed_fn(
                    lambda m: None if ui_sync.get("updating") else state.set_manual(bool(m.as_bool))
                )
                for m in (m_x, m_y, m_z, m_yaw):
                    m.add_value_changed_fn(_on_target_slider)

                with ui.HStack(height=25, spacing=4):
                    ui.Button("Home (0,0,1.5)", clicked_fn=lambda: _jump_to(0.0, 0.0, 1.5, 0.0))
                    ui.Button("Sprint (+3,0,1.5)", clicked_fn=lambda: _jump_to(3.0, 0.0, 1.5, 0.0))
                    ui.Button(
                        "Random 3D",
                        clicked_fn=lambda: _jump_to(
                            random.uniform(-3.5, 3.5),
                            random.uniform(-3.5, 3.5),
                            random.uniform(1.0, 3.6),
                            random.uniform(-180.0, 180.0),
                        ),
                    )
                with ui.HStack(height=25, spacing=4):
                    def _jump_flip_x() -> None:
                        _, cx, _cy, _cz, _cyaw = state.snapshot_target()
                        _jump_to(-3.5 if cx > 0.0 else 3.5, 0.0, 1.5, 0.0)

                    def _go_auto() -> None:
                        state.set_manual(False)
                        _sync_ui_models(state, ui_sync)

                    ui.Button("7m Flip (+/-3.5m)", clicked_fn=_jump_flip_x)
                    ui.Button("Auto Mode", clicked_fn=_go_auto)
                    ui.Button("Reset Drone (BkSp)", clicked_fn=lambda: setattr(state, "reset_req", True))

                with ui.HStack(height=23, spacing=4):
                    ui.Button("-X", clicked_fn=lambda: _jump_to(state.x - 1.0, state.y, state.z, state.yaw_deg))
                    ui.Button("+X", clicked_fn=lambda: _jump_to(state.x + 1.0, state.y, state.z, state.yaw_deg))
                    ui.Button("-Y", clicked_fn=lambda: _jump_to(state.x, state.y - 1.0, state.z, state.yaw_deg))
                    ui.Button("+Y", clicked_fn=lambda: _jump_to(state.x, state.y + 1.0, state.z, state.yaw_deg))
                    ui.Button("-Z", clicked_fn=lambda: _jump_to(state.x, state.y, state.z - 0.5, state.yaw_deg))
                    ui.Button("+Z", clicked_fn=lambda: _jump_to(state.x, state.y, state.z + 0.5, state.yaw_deg))

                cam_lbl = ui.Label("Cam: FOLLOW CHASE (C to cycle)", style={"color": 0xFF99EEFF})
                ui_sync["cam_lbl"] = cam_lbl
                with ui.HStack(height=25, spacing=4):
                    ui.Button("Follow", clicked_fn=lambda: _cycle_cam("follow"))
                    ui.Button("Close-Up", clicked_fn=lambda: _cycle_cam("close"))
                    ui.Button("Top View", clicked_fn=lambda: _cycle_cam("top"))
                    ui.Button("Free Orbit", clicked_fn=lambda: _cycle_cam("free"))
                m_czoom = _slider_row("Cam Zoom (m):", "cam_zoom", 1.8, 8.0, state.cam_zoom, step=0.1)
                m_czoom.add_value_changed_fn(
                    lambda m: None if ui_sync.get("updating") else setattr(state, "cam_zoom", float(m.as_float))
                )

                # --- Section 2: Live Wind Speed / Direction / Gust ---
                ui.Spacer(height=3)
                ui.Label("2. Live Wind Field (Speed / Dir / Gust)", style={"font_size": 15, "color": 0xFF66BBFF})
                wind_src_lbl = ui.Label("Wind Source: ENV ABL DEFAULT", style={"font_size": 11, "color": 0xFFAAAAAA})
                ui_sync["wind_src_lbl"] = wind_src_lbl

                m_wspd = _slider_row("Wind Speed (N):", "wind_speed", 0.0, 5.0, state.wind_speed, step=0.05)
                m_wdir = _slider_row("Wind Dir (deg):", "wind_dir", 0.0, 360.0, state.wind_dir_deg, step=1.0)
                m_wx = _slider_row("Wind X (N):", "wx", -5.0, 5.0, state.wind_x, step=0.05)
                m_wy = _slider_row("Wind Y (N):", "wy", -5.0, 5.0, state.wind_y, step=0.05)
                m_wgust = _slider_row("Gust Sigma (N):", "wind_gust", 0.0, 1.5, state.wind_gust_sigma, step=0.05)
                m_wz = _slider_row("Z Wind Scale:", "wind_z_scale", 0.0, 1.0, state.wind_z_scale, step=0.05)

                def _on_polar_wind(_m: Any) -> None:
                    if ui_sync.get("updating"):
                        return
                    state.set_wind_polar(m_wspd.as_float, m_wdir.as_float, gust=m_wgust.as_float, z_scale=m_wz.as_float)
                    _sync_ui_models(state, ui_sync)

                def _on_xy_wind(_m: Any) -> None:
                    if ui_sync.get("updating"):
                        return
                    state.set_wind_xy(m_wx.as_float, m_wy.as_float, gust=m_wgust.as_float, z_scale=m_wz.as_float)
                    _sync_ui_models(state, ui_sync)

                for m in (m_wspd, m_wdir, m_wgust, m_wz):
                    m.add_value_changed_fn(_on_polar_wind)
                for m in (m_wx, m_wy):
                    m.add_value_changed_fn(_on_xy_wind)

                def _wind_preset(spd: float, deg: float, gust: float, z_sc: float) -> None:
                    state.set_wind_polar(spd, deg, gust=gust, z_scale=z_sc)
                    _sync_ui_models(state, ui_sync)

                with ui.HStack(height=25, spacing=4):
                    ui.Button("Calm (0N)", clicked_fn=lambda: _wind_preset(0.0, 0.0, 0.0, 0.0))
                    ui.Button("3N Front", clicked_fn=lambda: _wind_preset(3.0, 180.0, 0.0, 0.0))
                    ui.Button("3N Side", clicked_fn=lambda: _wind_preset(3.0, 90.0, 0.0, 0.0))
                    ui.Button("4.5N Gust", clicked_fn=lambda: _wind_preset(3.5, 225.0, 0.85, 0.35))
                    ui.Button("Env ABL", clicked_fn=lambda: setattr(state, "restore_env_wind_req", True))

                # --- Section 3: Payload, CoM, Propulsion & Sensor DR ---
                ui.Spacer(height=3)
                ui.Label("3. Payload, CoM, Propulsion & Delay DR", style={"font_size": 15, "color": 0xFFFFAA55})
                m_mass = _slider_row(f"Mass ({nom_mass_kg:.2f}kg x):", "mass", 0.75, 1.60, state.mass_scale, step=0.01)
                m_cx = _slider_row("CoM X (mm):", "com_x", -25.0, 25.0, state.com_x_mm, step=0.5)
                m_cy = _slider_row("CoM Y (mm):", "com_y", -25.0, 25.0, state.com_y_mm, step=0.5)
                m_tg = _slider_row("Thrust Gain:", "thrust_gain", 0.70, 1.25, state.thrust_gain, step=0.01)
                m_iner = _slider_row("Inertia Scale:", "inertia", 0.70, 1.50, state.inertia_scale, step=0.02)
                m_tau = _slider_row("Motor Tau (ms):", "motor_tau", 15.0, 70.0, state.motor_tau_ms, step=1.0)
                m_dly = _slider_row("Delay (ms):", "delay_ms", 0.0, 45.0, float(state.action_delay_ms), step=5.0)
                m_noi = _slider_row("EKF2 Noise (x):", "obs_noise", 0.0, 2.0, state.obs_noise_scale, step=0.05)

                def _on_phys_slider(_m: Any) -> None:
                    if ui_sync.get("updating"):
                        return
                    state.mass_scale = float(m_mass.as_float)
                    state.com_x_mm = float(m_cx.as_float)
                    state.com_y_mm = float(m_cy.as_float)
                    state.thrust_gain = float(m_tg.as_float)
                    state.inertia_scale = float(m_iner.as_float)
                    state.motor_tau_ms = float(m_tau.as_float)
                    state.action_delay_ms = int(round(float(m_dly.as_float) / 5.0)) * 5
                    state.phys_override_active = True
                    state.phys_dirty = True

                def _on_noise_slider(_m: Any) -> None:
                    if ui_sync.get("updating"):
                        return
                    state.obs_noise_scale = float(m_noi.as_float)
                    state.phys_override_active = True
                    state.noise_dirty = True

                for m in (m_mass, m_cx, m_cy, m_tg, m_iner, m_tau, m_dly):
                    m.add_value_changed_fn(_on_phys_slider)
                m_noi.add_value_changed_fn(_on_noise_slider)

                def _set_mass_preset(sc: float) -> None:
                    state.mass_scale = float(sc)
                    state.phys_override_active = True
                    state.phys_dirty = True
                    _sync_ui_models(state, ui_sync)

                with ui.HStack(height=24, spacing=4):
                    ui.Button("0.85x (-15%)", clicked_fn=lambda: _set_mass_preset(0.85))
                    ui.Button("1.00x (Nom)", clicked_fn=lambda: _set_mass_preset(1.00))
                    ui.Button("1.15x (+15%)", clicked_fn=lambda: _set_mass_preset(1.15))
                    ui.Button("1.40x (+40%)", clicked_fn=lambda: _set_mass_preset(1.40))

                with ui.HStack(height=25, spacing=4):
                    ui.Button("Push 4.5N (P)", clicked_fn=lambda: _trigger_push(4.5))
                    ui.Button("Push 7.0N", clicked_fn=lambda: _trigger_push(7.0))
                    ui.Button("Torque (T)", clicked_fn=_trigger_torque)
                    ui.Button("Restore Nom", clicked_fn=lambda: setattr(state, "restore_nominal_req", True))

                # --- Section 4: Live Telemetry ---
                ui.Spacer(height=3)
                ui.Label("4. Live Flight & Physics Telemetry", style={"font_size": 15, "color": 0xFFFFCC66})
                status_lbl = ui.Label("Mode: AUTO | pos=(0.00, 0.00, 1.50)", height=19)
                err_lbl = ui.Label("Err: 0.000m (Z=0.000m) | v=0.00 m/s", height=19)
                wind_lbl = ui.Label("Wind: 0.00 N | Peak v=0.00 | Settle=--", height=19)
                phys_lbl = ui.Label(f"Mass: {nom_mass_kg:.2f}kg | CoM=(0,0)mm | Delay=0ms", height=19, style={"color": 0xFFFFD599})
                ui_sync["status_lbl"] = status_lbl
                ui_sync["err_lbl"] = err_lbl
                ui_sync["wind_lbl"] = wind_lbl
                ui_sync["phys_lbl"] = phys_lbl
                ui_sync["trigger_push"] = _trigger_push
                ui_sync["trigger_torque"] = _trigger_torque
                ui_sync["cycle_cam"] = _cycle_cam

                ui.Label(
                    "Keys: Arrows/IJKL (XY) | PgUp/PgDn or U/O (Z) | N/M (Yaw) | C (Cam)\n"
                    "      H/Space (Home) | P (4.5N Push) | T (Torque) | BackSpace (Reset)\n"
                    "Drag: Check Manual Target -> Click Green Sphere + W key to drag in 3D",
                    style={"font_size": 11, "color": 0xFFAAAAAA},
                )
    return win


def _compute_camera_pose(
    cam_mode: str,
    cam_zoom: float,
    p_l0: np.ndarray,
    tp_l0: np.ndarray,
    cam_look: np.ndarray,
    snap: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smoothed (eye, lookat) camera vectors for Follow / Close-Up / Top modes."""
    z_dist = max(1.5, float(cam_zoom))
    if cam_mode == "close":
        des_look = p_l0 + np.array([0.0, 0.0, 0.05], dtype=np.float64)
        base_dir = np.array([2.6, -3.4, 1.45], dtype=np.float64)
        base_dir /= np.linalg.norm(base_dir)
        off = base_dir * min(z_dist, 2.3)
    elif cam_mode == "top":
        des_look = 0.55 * p_l0 + 0.45 * tp_l0
        off = np.array([0.0, -0.45, max(3.0, z_dist * 1.45)], dtype=np.float64)
    else:
        des_look = 0.65 * p_l0 + 0.35 * tp_l0
        des_look[2] = max(0.8, des_look[2] - 0.1)
        base_dir = np.array([2.6, -3.4, 1.7], dtype=np.float64)
        base_dir /= np.linalg.norm(base_dir)
        off = base_dir * z_dist

    next_look = des_look if snap else (0.88 * cam_look + 0.12 * des_look)
    cam_eye = next_look + off
    cam_eye[2] = max(0.5, cam_eye[2])
    return cam_eye, next_look


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 3D RTX playback for quadrotor RL policies.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--onnx", type=Path, default=None, help="Path to exported .onnx policy.")
    parser.add_argument("--mode", type=str, choices=("baseline", "dr", "full"), default="full")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument("--task_mode", type=str, choices=("static", "moving", "hybrid"), default="moving")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of drones to visualize (default: 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0).")
    parser.add_argument("--follow_cam", action="store_true", help="Keep default Follow-Chase camera enabled.")
    parser.add_argument("--no_follow_cam", action="store_true", help="Disable Follow-Chase camera at startup (Free Orbit).")
    parser.add_argument(
        "--cam_mode",
        type=str,
        choices=CAM_MODES,
        default="follow",
        help="Initial camera mode: follow, close, top, or free (default: follow).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Optional step limit for automated/smoke runs (0 = interactive loop until window closes).",
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=4,
        default=None,
        metavar=("X", "Y", "Z", "YAW_DEG"),
        help="Start with a fixed manual target (x y z yaw_deg).",
    )
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    if not getattr(args, "visualizer", None):
        args.visualizer = "kit"
    return args


def _apply_pending_state_to_env(state: InteractivePlayState, env: _PlayEnv, ui_sync: dict[str, Any]) -> None:
    """Apply buffered UI slider overrides safely on the main simulation thread."""
    if state.restore_nominal_req:
        state.restore_nominal_req = False
        state.mass_scale = 1.0
        state.com_x_mm = 0.0
        state.com_y_mm = 0.0
        state.thrust_gain = 1.0
        state.inertia_scale = 1.0
        state.motor_tau_ms = 30.0
        state.action_delay_ms = 0
        state.obs_noise_scale = 1.0 if env._base_enable_obs_noise else 0.0
        state.phys_override_active = False
        state.phys_dirty = True
        state.noise_dirty = True
        _sync_ui_models(state, ui_sync)

    if state.phys_dirty:
        state.phys_dirty = False
        n = env.num_envs
        delay_steps = max(0, min(9, int(round(state.action_delay_ms / 5.0))))
        env.set_domain_params(
            mass_scale=torch.full((n,), float(state.mass_scale), dtype=torch.float32, device=env.device),
            inertia_scale=torch.full((n,), float(state.inertia_scale), dtype=torch.float32, device=env.device),
            thrust_gain=torch.full((n,), float(state.thrust_gain), dtype=torch.float32, device=env.device),
            com_offset=torch.tensor(
                [[state.com_x_mm * 1e-3, state.com_y_mm * 1e-3, 0.0]],
                dtype=torch.float32,
                device=env.device,
            ).expand(n, 3),
            motor_tau=torch.full((n,), float(state.motor_tau_ms) * 1e-3, dtype=torch.float32, device=env.device),
            action_delay_steps=torch.full((n,), delay_steps, dtype=torch.long, device=env.device),
        )

    if state.noise_dirty:
        state.noise_dirty = False
        env.apply_obs_noise_scale(state.obs_noise_scale)

    if state.restore_env_wind_req:
        state.restore_env_wind_req = False
        state.wind_custom = False
        state.wind_dirty = False
        env.restore_env_wind()
        state.sync_from_env(env)
        _sync_ui_models(state, ui_sync)

    if state.wind_dirty:
        state.wind_dirty = False
        env.apply_custom_wind(state.wind_x, state.wind_y, state.wind_gust_sigma, state.wind_z_scale)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checkpoint is None and args.onnx is None:
        print("[play] Must specify either --checkpoint <path.pt> or --onnx <path.onnx>.", file=sys.stderr)
        return 1
    if args.num_envs <= 0:
        print(f"[play] --num_envs must be >= 1, got {args.num_envs}", file=sys.stderr)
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

    env_cfg = Haique27EnvCfg.from_mode(args.mode) if hasattr(Haique27EnvCfg, "from_mode") else Haique27EnvCfg(mode=args.mode)
    apply_yaml_to_env_cfg(env_cfg, yaml_data)
    env_cfg.mode = args.mode
    env_cfg.task_mode = args.task_mode
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.num_envs = int(args.num_envs)
    env_cfg.dr_ramp_steps = 0
    env_cfg.seed = int(args.seed)
    env_cfg.episode_length_s = 12.0  # pin episode_length_buf in loop for infinite session
    if hasattr(env_cfg, "viewer"):
        env_cfg.viewer.eye = (2.8, -3.6, 2.2)
        env_cfg.viewer.lookat = (0.0, 0.0, 1.5)

    init_cam_mode = "free" if args.no_follow_cam else str(args.cam_mode)
    state = InteractivePlayState(cam_mode=init_cam_mode)
    if args.target is not None:
        state.set_target(args.target[0], args.target[1], args.target[2], args.target[3], manual=True)

    with launch_simulation(env_cfg, args):
        import carb.input
        import isaaclab.sim as sim_utils
        import omni.appwindow
        import omni.kit.app
        import omni.usd
        from isaaclab.assets import AssetBaseCfg
        from pxr import Gf, UsdGeom, UsdShade

        # Studio lighting, floor, 1 m grid, detailed drone proxies & live wind arrow
        env_cfg.scene.ground.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.14, 0.17, 0.21), roughness=0.85
        )
        env_cfg.scene.light.spawn = sim_utils.DomeLightCfg(intensity=920.0, color=(0.82, 0.88, 0.96))
        env_cfg.scene.sun = AssetBaseCfg(
            prim_path="/World/sun",
            spawn=sim_utils.DistantLightCfg(intensity=3100.0, color=(1.0, 0.98, 0.92)),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.82, 0.42, 0.38, 0.0)),
        )

        kit_app = omni.kit.app.get_app()
        env = _PlayEnv(cfg=env_cfg)
        stage = omni.usd.get_context().get_stage()

        for env_i in range(env.num_envs):
            dp = stage.GetPrimAtPath(f"/World/envs/env_{env_i}/Drone")
            if dp.IsValid():
                UsdGeom.Imageable(dp).MakeInvisible()

        mats = {
            "carbon": _make_mat(stage, "/World/PlayMats/carbon", (0.08, 0.08, 0.10), 0.35, 0.30),
            "titanium": _make_mat(stage, "/World/PlayMats/titanium", (0.62, 0.65, 0.70), 0.25, 0.85),
            "prop_f": _make_mat(stage, "/World/PlayMats/prop_f", (0.98, 0.36, 0.05), 0.25, 0.10, (0.22, 0.05, 0.0)),
            "prop_r": _make_mat(stage, "/World/PlayMats/prop_r", (0.22, 0.26, 0.35), 0.30, 0.15),
            "gold": _make_mat(stage, "/World/PlayMats/gold", (0.90, 0.70, 0.15), 0.25, 0.75),
            "jetson": _make_mat(stage, "/World/PlayMats/jetson", (0.12, 0.65, 0.30), 0.35, 0.20),
            "gps": _make_mat(stage, "/World/PlayMats/gps", (0.38, 0.42, 0.48), 0.40, 0.15),
            "battery": _make_mat(stage, "/World/PlayMats/battery", (0.10, 0.36, 0.84), 0.30, 0.10),
            "target": _make_mat(stage, "/World/PlayMats/target", (0.10, 0.95, 0.40), 0.20, 0.0, (0.15, 0.72, 0.25)),
            "arrow": _make_mat(stage, "/World/PlayMats/arrow", (1.0, 0.78, 0.05), 0.25, 0.1, (0.35, 0.25, 0.0)),
            "pole": _make_mat(stage, "/World/PlayMats/pole", (0.18, 0.85, 0.42), 0.40, 0.0, (0.06, 0.30, 0.12)),
            "grid": _make_mat(stage, "/World/PlayMats/grid", (0.34, 0.41, 0.50), 0.80, 0.0),
            "grid_ax": _make_mat(stage, "/World/PlayMats/grid_ax", (0.55, 0.64, 0.74), 0.60, 0.0),
            "trail": _make_mat(stage, "/World/PlayMats/trail", (1.0, 0.55, 0.08), 0.25, 0.0, (0.45, 0.22, 0.02)),
            "wind": _make_mat(stage, "/World/PlayMats/wind", (0.20, 0.82, 1.0), 0.25, 0.10, (0.12, 0.55, 0.75)),
            "origin": _make_mat(stage, "/World/PlayMats/origin", (0.20, 0.68, 0.85), 0.35, 0.10, (0.05, 0.22, 0.30)),
        }

        for i in range(-8, 9):
            mk = "grid_ax" if i == 0 else "grid"
            w_line = 0.035 if i == 0 else 0.020
            for ax_n, sx, sy, px, py in [("x", 16.0, w_line, 0.0, float(i)), ("y", w_line, 16.0, float(i), 0.0)]:
                c = UsdGeom.Cube.Define(stage, f"/World/PlayGrid/l_{ax_n}_{i + 8}")
                c.CreateSizeAttr(1.0)
                xf = UsdGeom.Xformable(c)
                xf.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.004))
                xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, 0.004))
                UsdShade.MaterialBindingAPI(c).Bind(mats[mk])

        pad = UsdGeom.Cylinder.Define(stage, "/World/OriginPad")
        pad.CreateRadiusAttr(0.24)
        pad.CreateHeightAttr(0.006)
        pad.CreateAxisAttr("Z")
        UsdGeom.Xformable(pad).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.003))
        UsdShade.MaterialBindingAPI(pad).Bind(mats["origin"])

        vis_drones = [_build_haique27_visual(stage, f"/World/VisDrone_{i}", mats) for i in range(env.num_envs)]

        # Target sphere + golden yaw cone + vertical drop pole
        tgt_xf = UsdGeom.Xform.Define(stage, "/World/TargetMarker")
        target_translate_op = tgt_xf.AddTranslateOp()
        target_rotate_z_op = tgt_xf.AddRotateZOp()
        target_translate_op.Set(Gf.Vec3d(state.x, state.y, state.z))
        tgt_sphere = UsdGeom.Sphere.Define(stage, "/World/TargetMarker/Sphere")
        tgt_sphere.CreateRadiusAttr(0.105)
        UsdShade.MaterialBindingAPI(tgt_sphere).Bind(mats["target"])

        arrow = UsdGeom.Cone.Define(stage, "/World/TargetMarker/TargetYawArrow")
        arrow.CreateAxisAttr("X")
        arrow.CreateRadiusAttr(0.038)
        arrow.CreateHeightAttr(0.18)
        UsdGeom.Xformable(arrow).AddTranslateOp().Set(Gf.Vec3d(0.19, 0.0, 0.0))
        UsdShade.MaterialBindingAPI(arrow).Bind(mats["arrow"])

        pole = UsdGeom.Cylinder.Define(stage, "/World/VisTargetPole")
        pole.CreateRadiusAttr(0.012)
        pole.CreateHeightAttr(1.0)
        pole.CreateAxisAttr("Z")
        pole_xf = UsdGeom.Xformable(pole)
        pole_t = pole_xf.AddTranslateOp()
        pole_s = pole_xf.AddScaleOp()
        UsdShade.MaterialBindingAPI(pole).Bind(mats["pole"])

        # Live 3D Cyan Wind Vector Arrow floating above env[0] drone
        wind_xf = UsdGeom.Xform.Define(stage, "/World/VisWindArrow")
        wind_t_op = wind_xf.AddTranslateOp()
        wind_rz_op = wind_xf.AddRotateZOp()
        wind_img = UsdGeom.Imageable(wind_xf)
        wind_shaft = UsdGeom.Cylinder.Define(stage, "/World/VisWindArrow/Shaft")
        wind_shaft.CreateRadiusAttr(0.014)
        wind_shaft.CreateHeightAttr(1.0)
        wind_shaft.CreateAxisAttr("X")
        wind_shaft_xf = UsdGeom.Xformable(wind_shaft)
        wind_shaft_t = wind_shaft_xf.AddTranslateOp()
        wind_shaft_s = wind_shaft_xf.AddScaleOp()
        UsdShade.MaterialBindingAPI(wind_shaft).Bind(mats["wind"])

        wind_tip = UsdGeom.Cone.Define(stage, "/World/VisWindArrow/Tip")
        wind_tip.CreateAxisAttr("X")
        wind_tip.CreateRadiusAttr(0.040)
        wind_tip.CreateHeightAttr(0.13)
        wind_tip_t = UsdGeom.Xformable(wind_tip).AddTranslateOp()
        UsdShade.MaterialBindingAPI(wind_tip).Bind(mats["wind"])
        wind_img.MakeInvisible()

        n_trail = 90
        trail_ops = []
        for idx in range(n_trail):
            sp = UsdGeom.Sphere.Define(stage, f"/World/PlayTrail/p_{idx}")
            sp.CreateRadiusAttr(0.022)
            op = UsdGeom.Xformable(sp).AddTranslateOp()
            op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
            UsdShade.MaterialBindingAPI(sp).Bind(mats["trail"])
            trail_ops.append(op)

        if actor_pt is not None:
            actor_pt = actor_pt.to(device=env.device).eval()

        obs, _ = env.reset(seed=int(args.seed))
        state.sync_from_env(env)
        nom_mass_kg = float(env._nominal_total_mass_kg)

        ui_sync: dict[str, Any] = {}
        _ui_win = _build_target_ui(state, ui_sync, nom_mass_kg)
        _sync_ui_models(state, ui_sync)
        _start_stdin_listener(state, ui_sync)

        key_sub = None
        try:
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

            def _on_key_event(event: Any, *_a: Any) -> bool:
                act = key_map.get(event.input)
                if event.type in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_REPEAT):
                    if act is not None:
                        state.keys_held.add(act)
                    elif event.type == carb.input.KeyboardEventType.KEY_PRESS:
                        if event.input in (carb.input.KeyboardInput.H, carb.input.KeyboardInput.SPACE):
                            state.set_target(0.0, 0.0, 1.5, 0.0, manual=True)
                            _sync_ui_models(state, ui_sync)
                        elif event.input == carb.input.KeyboardInput.C and "cycle_cam" in ui_sync:
                            ui_sync["cycle_cam"]()
                        elif event.input == carb.input.KeyboardInput.P and "trigger_push" in ui_sync:
                            ui_sync["trigger_push"](4.5)
                        elif event.input == carb.input.KeyboardInput.T and "trigger_torque" in ui_sync:
                            ui_sync["trigger_torque"]()
                        elif event.input == carb.input.KeyboardInput.BACKSPACE:
                            state.reset_req = True
                elif event.type == carb.input.KeyboardEventType.KEY_RELEASE and act is not None:
                    state.keys_held.discard(act)
                return True

            key_sub = input_iface.subscribe_to_keyboard_events(keyboard, _on_key_event)
        except Exception as exc:
            print(f"[play] Note: keyboard teleop unavailable ({exc}); sliders & terminal still active.", flush=True)

        try:
            drone = env.drone if hasattr(env, "drone") else env.scene["drone"]
            dt_policy = float(getattr(env, "step_dt", 0.02))
            max_rate = float(getattr(env.cfg, "max_rate", 3.0))
            thrust_mapping = str(getattr(env.cfg, "thrust_mapping", "cubic"))
            in_name = onnx_session.get_inputs()[0].name if onnx_session is not None else None
            speed = max(0.05, float(args.speed))

            try:
                env.sim.set_camera_view(eye=[2.8, -3.6, 2.2], target=[0.0, 0.0, 1.5])
            except Exception:
                pass

            print(
                f"[play] Interactive 3D viewport ready (is_rendering={env.sim.is_rendering}, mode={args.mode}, task_mode={args.task_mode}, cam={state.cam_mode}).\n"
                "  Panel    : 'HaiQueV6 Interactive Control' (Target / Follow Cam / Wind Polar+XY+Gust / Mass+CoM+Delay+EKF2)\n"
                "  3D Drag  : Check Manual Target -> click green /World/TargetMarker & press W to drag.\n"
                "  Keyboard : Arrows/IJKL (XY) | PgUp/PgDn or U/O (Z) | N/M (Yaw) | C (Cam) | H/Space (Home) | P (Push) | T (Torque)",
                flush=True,
            )

            step_count = 0
            trail_idx = 0
            was_manual = False
            prev_tgt_arr = np.array([state.x, state.y, state.z], dtype=np.float64)
            cam_look = np.array([0.0, 0.0, 1.5], dtype=np.float64)
            last_phys_apply_t = 0.0

            while kit_app.is_running():
                if args.max_steps > 0 and step_count >= args.max_steps:
                    print(f"[play] Reached max_steps={args.max_steps}; exiting cleanly.", flush=True)
                    break
                t0 = time.perf_counter()

                if state.reset_req:
                    state.reset_req = False
                    obs, _ = env.reset(seed=int(args.seed))
                    for op in trail_ops:
                        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
                    trail_idx = 0
                    step_count = 0
                    if state.phys_override_active:
                        state.phys_dirty = True
                        state.noise_dirty = True
                    if state.wind_custom:
                        state.wind_dirty = True
                    if not state.phys_override_active and not state.wind_custom:
                        state.sync_from_env(env)
                        _sync_ui_models(state, ui_sync)

                # Pin episode_length_buf so infinite session never auto-truncates every 12 s
                env.episode_length_buf.fill_(1)

                # Throttle PhysX inertial cache flushes (>= 0.12 s) while dragging sliders smoothly
                if (state.phys_dirty or state.restore_nominal_req) and (time.perf_counter() - last_phys_apply_t) >= 0.12:
                    _apply_pending_state_to_env(state, env, ui_sync)
                    last_phys_apply_t = time.perf_counter()
                elif state.noise_dirty or state.wind_dirty or state.restore_env_wind_req:
                    _apply_pending_state_to_env(state, env, ui_sync)

                # Sync 3D Move Gizmo target sphere drag
                if not state.usd_dirty and state.manual:
                    usd_v = target_translate_op.Get()
                    if usd_v is not None:
                        ux, uy, uz = float(usd_v[0]), float(usd_v[1]), float(usd_v[2])
                        lx, ly, lz = state.last_usd_target
                        if (ux - lx) ** 2 + (uy - ly) ** 2 + (uz - lz) ** 2 > 1e-4:
                            state.set_target(ux, uy, uz, manual=True)
                            state.last_usd_target = [state.x, state.y, state.z]
                            state.usd_dirty = False
                            _sync_ui_models(state, ui_sync)

                # Continuous keyboard teleop
                if state.keys_held:
                    dx = (1.0 if "px" in state.keys_held else 0.0) - (1.0 if "nx" in state.keys_held else 0.0)
                    dy = (1.0 if "py" in state.keys_held else 0.0) - (1.0 if "ny" in state.keys_held else 0.0)
                    dz = (1.0 if "pz" in state.keys_held else 0.0) - (1.0 if "nz" in state.keys_held else 0.0)
                    dyaw = (1.0 if "pyaw" in state.keys_held else 0.0) - (1.0 if "nyaw" in state.keys_held else 0.0)
                    if dx != 0.0 or dy != 0.0 or dz != 0.0 or dyaw != 0.0:
                        state.set_target(
                            state.x + dx * 3.0 * dt_policy,
                            state.y + dy * 3.0 * dt_policy,
                            state.z + dz * 2.0 * dt_policy,
                            state.yaw_deg + dyaw * 90.0 * dt_policy,
                            manual=True,
                        )
                        _sync_ui_models(state, ui_sync)

                manual, tx, ty, tz, tyaw_deg = state.snapshot_target()
                if manual:
                    pos_local = torch.tensor([[tx, ty, tz]], dtype=torch.float32, device=env.device).expand(env.num_envs, 3)
                    pos_w = pos_local + env.scene.env_origins
                    yaw_t = torch.full((env.num_envs,), math.radians(tyaw_deg), dtype=torch.float32, device=env.device)
                    env.set_target_poses(pos_w=pos_w, yaw=yaw_t)
                    was_manual = True
                    cur_arr = np.array([tx, ty, tz], dtype=np.float64)
                    if float(np.linalg.norm(cur_arr - prev_tgt_arr)) > 0.35:
                        state.move_active = True
                        state.move_start_step = step_count
                        state.move_v_peak = 0.0
                        state.move_settle_hold = 0
                        state.last_settle_s = None
                    prev_tgt_arr = cur_arr
                elif was_manual:
                    env._manual_target_override[:] = False
                    was_manual = False

                if state.push_steps > 0:
                    env.gui_ext_force_w[:, 0] = state.push_force_n
                    env.gui_ext_force_w[:, 1:] = 0.0
                    state.push_steps -= 1
                else:
                    env.gui_ext_force_w.zero_()

                if state.torque_steps > 0:
                    env.gui_ext_torque_b[:, 0] = 0.0573
                    env.gui_ext_torque_b[:, 1:] = 0.0
                    state.torque_steps -= 1
                else:
                    env.gui_ext_torque_b.zero_()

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

                obs, _rew, term, trunc, _extras = env.step(raw_act)
                step_count += 1

                # Re-apply user physics/wind sliders immediately if an env crashed and auto-reset
                if torch.any(term | trunc):
                    if state.phys_override_active:
                        state.phys_dirty = True
                        state.noise_dirty = True
                    if state.wind_custom:
                        state.wind_dirty = True

                # Sync detailed 3D drone proxies + spinning rotors
                pos_w_all = drone.data.root_link_pos_w.torch
                q_wxyz_all = quat_xyzw_to_wxyz(drone.data.root_link_quat_w.torch).detach().cpu().numpy()
                spin_ang = (step_count * 47.0) % 360.0
                for env_i, (d_t, d_o, d_props) in enumerate(vis_drones):
                    pw = pos_w_all[env_i].detach().cpu().tolist()
                    qw = q_wxyz_all[env_i]
                    d_t.Set(Gf.Vec3d(float(pw[0]), float(pw[1]), float(pw[2])))
                    d_o.Set(Gf.Quatf(float(qw[0]), float(qw[1]), float(qw[2]), float(qw[3])))
                    for idx_p, rop in enumerate(d_props):
                        sgn = 1.0 if idx_p in (0, 3) else -1.0
                        rop.Set(float(sgn * spin_ang + idx_p * 45.0))

                # Sync target sphere, yaw cone & drop-pole
                tp = env.target_pos_w[0].detach().cpu().tolist()
                tz_val = max(0.05, float(tp[2]))
                target_translate_op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))
                target_rotate_z_op.Set(math.degrees(float(env.target_yaw[0].item())))
                pole_t.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), 0.5 * tz_val))
                pole_s.Set(Gf.Vec3f(1.0, 1.0, tz_val))
                state.last_usd_target = [float(tp[0]), float(tp[1]), float(tp[2])]
                state.usd_dirty = False

                # Sync live 3D Cyan Wind Vector Arrow floating above env[0] drone
                w0 = env.latest_total_wind_w[0].detach().cpu().numpy()
                w0_xy = float(math.hypot(float(w0[0]), float(w0[1])))
                p0_w = pos_w_all[0].detach().cpu().tolist()
                if w0_xy > 0.05:
                    wind_img.MakeVisible()
                    w_len = min(1.45, 0.16 + 0.24 * w0_xy)
                    wind_t_op.Set(Gf.Vec3d(float(p0_w[0]), float(p0_w[1]), float(p0_w[2]) + 0.34))
                    wind_rz_op.Set(math.degrees(math.atan2(float(w0[1]), float(w0[0]))))
                    wind_shaft_t.Set(Gf.Vec3d(0.5 * w_len, 0.0, 0.0))
                    wind_shaft_s.Set(Gf.Vec3f(w_len, 1.0, 1.0))
                    wind_tip_t.Set(Gf.Vec3d(w_len + 0.055, 0.0, 0.0))
                else:
                    wind_img.MakeInvisible()

                if step_count % 2 == 0:
                    trail_ops[trail_idx % n_trail].Set(Gf.Vec3d(float(p0_w[0]), float(p0_w[1]), float(p0_w[2])))
                    trail_idx += 1

                p_l = (pos_w_all[0] - env.scene.env_origins[0]).detach().cpu().numpy()
                tp_l = (env.target_pos_w[0] - env.scene.env_origins[0]).detach().cpu().numpy()

                if state.cam_mode != "free":
                    cam_eye, cam_look = _compute_camera_pose(
                        state.cam_mode, state.cam_zoom, p_l, tp_l, cam_look, state.cam_reset_snap
                    )
                    state.cam_reset_snap = False
                    try:
                        env.sim.set_camera_view(eye=cam_eye.tolist(), target=cam_look.tolist())
                    except Exception:
                        pass

                v_now = float(torch.linalg.norm(drone.data.root_link_lin_vel_w.torch[0]).item())
                e_3d = float(np.linalg.norm(tp_l - p_l))
                e_z = float(abs(tp_l[2] - p_l[2]))

                if state.move_active:
                    state.move_v_peak = max(state.move_v_peak, v_now)
                    state.last_v_peak = state.move_v_peak
                    if e_3d < 0.10 and v_now < 0.15:
                        state.move_settle_hold += 1
                        if state.move_settle_hold >= 5:
                            state.last_settle_s = (step_count - state.move_start_step - 4) * dt_policy
                            state.move_active = False
                    else:
                        state.move_settle_hold = 0

                if step_count % 5 == 0 and "status_lbl" in ui_sync:
                    mode_txt = f"MANUAL -> ({tx:.2f}, {ty:.2f}, {tz:.2f})" if manual else f"AUTO ({args.task_mode})"
                    ui_sync["status_lbl"].text = f"{mode_txt} | pos=({p_l[0]:.2f}, {p_l[1]:.2f}, {p_l[2]:.2f})"
                    ui_sync["err_lbl"].text = f"Err: {e_3d:.3f}m (Z={e_z:.3f}m) | v={v_now:.2f} | Peak={state.last_v_peak:.2f}m/s"
                    w_tot = float(np.linalg.norm(w0))
                    w_ang = math.degrees(math.atan2(float(w0[1]), float(w0[0]))) % 360.0 if w0_xy > 0.05 else 0.0
                    stl = f"{state.last_settle_s:.2f}s" if state.last_settle_s is not None else "--"
                    ui_sync["wind_lbl"].text = f"Wind: {w_tot:.2f}N @{w_ang:.0f}deg (Fx={w0[0]:+.1f},Fy={w0[1]:+.1f}) | Settle={stl}"
                    m_cur = nom_mass_kg * state.mass_scale
                    twr_eff = (F_QUAD_MAX_NOMINAL * state.thrust_gain) / (m_cur * GRAVITY_STD)
                    ui_sync["phys_lbl"].text = (
                        f"Mass: {m_cur:.2f}kg (TWR={twr_eff:.2f}) | CoM=({state.com_x_mm:+.0f},{state.com_y_mm:+.0f})mm | Delay={state.action_delay_ms}ms"
                    )

                sleep_s = (dt_policy / speed) - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("\n[play] Interrupted by user.", flush=True)
        except Exception as exc:
            import traceback

            print(f"\n[play] ERROR during interactive loop: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            return 1
        finally:
            if key_sub is not None:
                try:
                    carb.input.acquire_input_interface().unsubscribe_to_keyboard_events(keyboard, key_sub)
                except Exception:
                    pass
            _ui_win = None
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
