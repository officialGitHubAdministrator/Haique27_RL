#!/usr/bin/env python3
"""Interactive 3D visualization player for trained quadrotor RL policies.

Uses Isaac Lab 3.0's ``launch_simulation(env_cfg, args)`` so the Kit RTX
viewport and ``SimulationContext.is_rendering`` are properly wired, aims the
camera at the quadrotor(s), and provides:
  1. An in-window ``omni.ui`` panel ("Target Control") with X/Y/Z/Yaw sliders,
     Manual/Auto toggle, and Reset Home button.
  2. Non-blocking terminal input (type ``x y z [yaw_deg]``, ``home``, or ``auto``).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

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
from quadrotor_rl.dynamics import ctbr_to_raw_action
from quadrotor_rl.envs import QuadrotorEnv, QuadrotorEnvCfg
from train import _resolve_repo_path, apply_yaml_to_env_cfg, load_yaml_config


class InteractiveTargetState:
    """Thread-safe shared state for manual 4-DoF target override."""

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 1.5, yaw_deg: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.manual = False
        self.x = x
        self.y = y
        self.z = z
        self.yaw_deg = yaw_deg

    def set_target(self, x: float, y: float, z: float, yaw_deg: float | None = None) -> None:
        with self._lock:
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)
            if yaw_deg is not None:
                self.yaw_deg = float(yaw_deg)
            self.manual = True

    def set_manual(self, enabled: bool) -> None:
        with self._lock:
            self.manual = bool(enabled)

    def snapshot(self) -> tuple[bool, float, float, float, float]:
        with self._lock:
            return self.manual, self.x, self.y, self.z, self.yaw_deg


def _start_stdin_listener(state: InteractiveTargetState, ui_sync: dict[str, object]) -> None:
    """Listen for terminal commands without blocking the simulation loop."""
    if not sys.stdin or not sys.stdin.isatty():
        return

    def _worker() -> None:
        print(
            "[play] Terminal commands ready: type 'x y z [yaw_deg]' (e.g. '1.5 -1.0 2.5 90'), "
            "'home', or 'auto'.",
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
                    _, sx, sy, sz, syaw = state.snapshot()
                    print(f"[play] Target -> ({sx:.2f}, {sy:.2f}, {sz:.2f}, yaw={syaw:.1f} deg)", flush=True)
                except ValueError:
                    print(f"[play] Invalid numbers: {cmd}", flush=True)
            else:
                print("[play] Usage: 'x y z [yaw_deg]' | 'home' | 'auto'", flush=True)

    threading.Thread(target=_worker, daemon=True).start()


def _sync_ui_models(state: InteractiveTargetState, ui_sync: dict[str, object]) -> None:
    if not ui_sync:
        return
    manual, x, y, z, yaw_deg = state.snapshot()
    try:
        ui_sync["updating"] = True
        ui_sync["manual"].set_value(manual)  # type: ignore[union-attr]
        ui_sync["x"].set_value(x)  # type: ignore[union-attr]
        ui_sync["y"].set_value(y)  # type: ignore[union-attr]
        ui_sync["z"].set_value(z)  # type: ignore[union-attr]
        ui_sync["yaw"].set_value(yaw_deg)  # type: ignore[union-attr]
    except Exception:
        pass
    finally:
        ui_sync["updating"] = False


def _build_target_ui(state: InteractiveTargetState, ui_sync: dict[str, object]) -> object | None:
    """Create an in-window omni.ui floating panel for interactive target control."""
    try:
        import omni.ui as ui
    except Exception:
        return None

    win = ui.Window("Target Control", width=320, height=230)
    with win.frame:
        with ui.VStack(spacing=6, height=0):
            ui.Label("Interactive 4-DoF Target (ENU)", height=20)

            with ui.HStack(height=22):
                ui.Label("Manual Override:", width=120)
                cb = ui.CheckBox(width=24)
                ui_sync["manual"] = cb.model

            def _make_slider(label: str, key: str, vmin: float, vmax: float, init: float):
                with ui.HStack(height=22):
                    ui.Label(label, width=85)
                    slider = ui.FloatSlider(min=vmin, max=vmax)
                    slider.model.set_value(init)
                    ui_sync[key] = slider.model
                return slider.model

            m_x = _make_slider("X (m):", "x", -4.0, 4.0, state.x)
            m_y = _make_slider("Y (m):", "y", -4.0, 4.0, state.y)
            m_z = _make_slider("Z (m):", "z", 0.5, 4.5, state.z)
            m_yaw = _make_slider("Yaw (deg):", "yaw", -180.0, 180.0, state.yaw_deg)

            def _on_slider(_m) -> None:
                if ui_sync.get("updating"):
                    return
                state.set_target(m_x.as_float, m_y.as_float, m_z.as_float, m_yaw.as_float)
                if not cb.model.as_bool:
                    ui_sync["updating"] = True
                    cb.model.set_value(True)
                    ui_sync["updating"] = False

            def _on_manual(m) -> None:
                if ui_sync.get("updating"):
                    return
                state.set_manual(bool(m.as_bool))

            cb.model.add_value_changed_fn(_on_manual)
            for m in (m_x, m_y, m_z, m_yaw):
                m.add_value_changed_fn(_on_slider)

            with ui.HStack(height=28, spacing=8):
                def _go_home() -> None:
                    state.set_target(0.0, 0.0, 1.5, 0.0)
                    _sync_ui_models(state, ui_sync)

                def _go_auto() -> None:
                    state.set_manual(False)
                    _sync_ui_models(state, ui_sync)

                ui.Button("Home (0, 0, 1.5)", clicked_fn=_go_home)
                ui.Button("Auto Mode", clicked_fn=_go_auto)

            status_lbl = ui.Label("Mode: AUTO", height=20)
            ui_sync["status_lbl"] = status_lbl
    return win


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 3D playback for quadrotor RL policies.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--onnx", type=Path, default=None, help="Path to exported .onnx policy.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("baseline", "dr", "full"),
        default="full",
        help="Environment physics/DR mode (default: full).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config path (defaults to configs/env/<mode>.yaml).",
    )
    parser.add_argument(
        "--task_mode",
        type=str,
        choices=("static", "moving", "hybrid"),
        default="moving",
        help="Target trajectory mode (default: moving).",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="Number of drones to visualize (default: 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0).")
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

    env_cfg = QuadrotorEnvCfg.from_mode(args.mode) if hasattr(QuadrotorEnvCfg, "from_mode") else QuadrotorEnvCfg(mode=args.mode)
    apply_yaml_to_env_cfg(env_cfg, yaml_data)
    env_cfg.mode = args.mode
    env_cfg.task_mode = args.task_mode
    env_cfg.scene.num_envs = int(args.num_envs)
    if hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = int(args.num_envs)
    if hasattr(env_cfg, "dr_ramp_steps"):
        env_cfg.dr_ramp_steps = 0
    if hasattr(env_cfg, "seed"):
        env_cfg.seed = int(args.seed)
    # Disable 12s timeout auto-reset during interactive playback
    env_cfg.episode_length_s = 100000.0

    if hasattr(env_cfg, "viewer"):
        env_cfg.viewer.eye = (4.5, 4.5, 3.2)
        env_cfg.viewer.lookat = (0.0, 0.0, 1.5)

    state = InteractiveTargetState()
    if args.target is not None:
        state.set_target(args.target[0], args.target[1], args.target[2], args.target[3])

    with launch_simulation(env_cfg, args):
        import omni.kit.app

        kit_app = omni.kit.app.get_app()
        env = QuadrotorEnv(cfg=env_cfg)
        ui_sync: dict[str, object] = {}
        _ui_win = _build_target_ui(state, ui_sync)
        _sync_ui_models(state, ui_sync)
        _start_stdin_listener(state, ui_sync)

        # Lightweight pure-USD target marker (no PreviewSurface/MaterialX shader compile)
        target_translate_op = None
        try:
            import omni.usd
            from pxr import Gf, UsdGeom, Vt

            stage = omni.usd.get_context().get_stage()
            sphere = UsdGeom.Sphere.Define(stage, "/World/TargetMarker")
            sphere.CreateRadiusAttr(0.08)
            sphere.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.15, 0.15)]))
            target_translate_op = sphere.AddTranslateOp()
        except Exception as exc:
            print(f"[play] Warning: could not create USD target marker: {exc}", flush=True)

        try:
            if actor_pt is not None:
                actor_pt = actor_pt.to(device=env.device).eval()

            obs, _ = env.reset(seed=int(args.seed))
            drone = env.drone if hasattr(env, "drone") else env.scene["drone"]
            dt_policy = float(getattr(env, "step_dt", 0.02))
            max_rate = float(getattr(env.cfg, "max_rate", 3.0))
            thrust_mapping = str(getattr(env.cfg, "thrust_mapping", "cubic"))
            in_name = onnx_session.get_inputs()[0].name if onnx_session is not None else None
            speed = max(0.05, float(args.speed))

            print(
                f"[play] 3D viewport is running (is_rendering={env.sim.is_rendering}). "
                "Use the 'Target Control' window or close Isaac Sim to exit.",
                flush=True,
            )
            step_count = 0
            was_manual = False
            while kit_app.is_running():
                t0 = time.perf_counter()

                manual, tx, ty, tz, tyaw_deg = state.snapshot()
                if manual:
                    pos_local = torch.tensor([[tx, ty, tz]], dtype=torch.float32, device=env.device).expand(env.num_envs, 3)
                    pos_w = pos_local + env.scene.env_origins
                    yaw_t = torch.full((env.num_envs,), math.radians(tyaw_deg), dtype=torch.float32, device=env.device)
                    env.set_target_poses(pos_w=pos_w, yaw=yaw_t)
                    was_manual = True
                elif was_manual:
                    env._manual_target_override[:] = False
                    was_manual = False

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

                obs, _rew, _term, _trunc, _extras = env.step(raw_act)
                step_count += 1

                if target_translate_op is not None and hasattr(env, "target_pos_w"):
                    tp = env.target_pos_w[0].detach().cpu().tolist()
                    target_translate_op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))

                if step_count % 10 == 0 and "status_lbl" in ui_sync:
                    p_l = (drone.data.root_link_pos_w.torch[0] - env.scene.env_origins[0]).detach().cpu().tolist()
                    mode_txt = f"MANUAL -> ({tx:.2f}, {ty:.2f}, {tz:.2f})" if manual else f"AUTO ({args.task_mode})"
                    ui_sync["status_lbl"].text = f"{mode_txt} | pos=({p_l[0]:.2f}, {p_l[1]:.2f}, {p_l[2]:.2f})"  # type: ignore[union-attr]

                sleep_s = (dt_policy / speed) - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("\n[play] Interrupted by user.")
        finally:
            _ui_win = None
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
