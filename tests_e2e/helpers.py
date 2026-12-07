"""Shared opaque-box test utilities and authoritative constants for Quadrotor_RL E2E tests."""

from __future__ import annotations

import functools
import importlib
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PYTHON_EXE = os.environ.get("ISAACLAB_PYTHON", sys.executable)

# Construct user-home guard dynamically at runtime so no literal path appears in source or bytecode.
FORBIDDEN_HOME_PATH = "/".join(["", "home", "wang"])
GENERIC_HOME_PATTERN = re.compile(r"/home/[A-Za-z0-9_.-]+")

# Authoritative Hardware & Propulsion Constants (ORIGINAL_REQUEST.md + PROJECT.md)
NOMINAL_MASS_KG = 1.20
MASS_TOL_KG = 0.02
GRAVITY_STD = 9.80665
F_MOTOR_MAX_NOMINAL = 23.16
F_QUAD_MAX_NOMINAL = 92.63
TAU_HOVER_NOMINAL = (NOMINAL_MASS_KG * GRAVITY_STD) / F_QUAD_MAX_NOMINAL  # ~0.12704
TWR_NOMINAL = F_QUAD_MAX_NOMINAL / (NOMINAL_MASS_KG * GRAVITY_STD)  # ~7.871
WHEELBASE_DIAG_M = 0.295
ARM_LENGTH_M = 0.1475
ARM_XY_M = ARM_LENGTH_M / math.sqrt(2.0)  # ~0.104298 m
ROTOR_RADIUS_M = 0.0889
CARROT_R_MAX_M = 5.0

OBS_FRAME_DIM = 18
OBS_HISTORY_LEN = 4
OBS_TOTAL_DIM = OBS_FRAME_DIM * OBS_HISTORY_LEN  # 72
ACTION_DIM = 4
MAX_RATE_RAD_S = 3.0

# Authoritative 11-point T-Motor F90 KV1300 + HQProp 70403 @ 6S 24V datasheet
F90_DATASHEET_POINTS: dict[float, tuple[float, float, int]] = {
    0.30: (353.46, 3.466, 8192),
    0.35: (478.74, 4.695, 9342),
    0.40: (596.38, 5.849, 10488),
    0.45: (758.30, 7.436, 11716),
    0.50: (947.57, 9.293, 12801),
    0.55: (1131.80, 11.100, 13891),
    0.60: (1290.19, 12.652, 14807),
    0.70: (1585.74, 15.551, 16402),
    0.80: (1865.32, 18.293, 17739),
    0.90: (2210.20, 21.675, 18865),
    1.00: (2360.61, 23.150, 19617),
}


def run_cli(
    script_rel: str,
    args: list[str],
    cwd: Path | None = None,
    timeout: int = 300,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a repository Python CLI script in an isolated subprocess."""
    script_path = REPO_ROOT / script_rel
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [PYTHON_EXE, str(script_path), *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@functools.lru_cache(maxsize=16)
def get_cli_help(script_rel: str) -> str:
    """Capture `--help` text from a CLI script (cached per session)."""
    res = run_cli(script_rel, ["--help"], timeout=60)
    return (res.stdout or "") + "\n" + (res.stderr or "")


def discover_cli_flag(script_rel: str, candidates: tuple[str, ...]) -> str:
    """Return the first candidate flag documented in `--help`, defaulting to candidates[0]."""
    help_text = get_cli_help(script_rel)
    for flag in candidates:
        if re.search(rf"(?:^|[\s,\[]){re.escape(flag)}(?:[\s,=,\]]|$)", help_text, re.MULTILINE):
            return flag
    return candidates[0]


def find_files(root: Path, pattern: str) -> list[Path]:
    """Recursively find files matching glob pattern, sorted by mtime ascending."""
    if not root.exists():
        return []
    return sorted([p for p in root.rglob(pattern) if p.is_file()], key=lambda p: p.stat().st_mtime)


def find_latest_checkpoint(root: Path) -> Path:
    """Find the most recently modified .pt checkpoint under root."""
    pts = [p for p in find_files(root, "*.pt") if "policy" not in p.name or "model" in p.name]
    if not pts:
        pts = find_files(root, "*.pt")
    assert pts, f"No .pt checkpoint found under {root}"
    return pts[-1]


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and verify it returns a mapping."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict), f"Expected YAML mapping in {path}, got {type(data)}"
    return data


def get_quadrotor_task_id() -> str:
    """Import quadrotor_rl.envs and discover the registered Gymnasium task ID."""
    import gymnasium as gym

    importlib.import_module("quadrotor_rl.envs")
    matches = [spec_id for spec_id in gym.registry if "quadrotor" in spec_id.lower()]
    assert matches, "No Quadrotor task ID registered in gymnasium.registry"
    return sorted(matches)[0]


def _set_nested_attr(obj: Any, dotted_key: str, value: Any) -> bool:
    parts = dotted_key.split(".")
    cur = obj
    for part in parts[:-1]:
        if hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return False
    if hasattr(cur, parts[-1]):
        setattr(cur, parts[-1], value)
        return True
    return False


def get_cfg_urdf_path(cfg: Any) -> str | None:
    """Resolve URDF path from cfg.urdf_path or cfg.scene.drone.spawn.asset_path."""
    urdf_val = getattr(cfg, "urdf_path", None)
    if urdf_val is not None:
        return str(urdf_val)
    scene = getattr(cfg, "scene", None)
    drone = getattr(scene, "drone", None) if scene is not None else None
    spawn = getattr(drone, "spawn", None) if drone is not None else None
    asset_path = getattr(spawn, "asset_path", None) if spawn is not None else None
    if asset_path is not None:
        return str(asset_path)
    return None


def make_env_cfg(mode: str = "baseline", num_envs: int = 4, **overrides: Any) -> Any:
    """Construct a QuadrotorEnvCfg using public interfaces, enforcing num_envs <= 64."""
    assert 1 <= num_envs <= 64, f"E2E safety rule violated: num_envs={num_envs} > 64"
    from quadrotor_rl.envs import QuadrotorEnvCfg

    if hasattr(QuadrotorEnvCfg, "from_mode"):
        cfg = QuadrotorEnvCfg.from_mode(mode)
    else:
        try:
            cfg = QuadrotorEnvCfg(mode=mode)
        except TypeError:
            cfg = QuadrotorEnvCfg()
            if hasattr(cfg, "mode"):
                cfg.mode = mode
            yaml_path = REPO_ROOT / "configs" / "env" / f"{mode}.yaml"
            if yaml_path.is_file():
                yaml_data = load_yaml(yaml_path)
                for k, v in yaml_data.items():
                    if hasattr(cfg, k) and not isinstance(v, dict):
                        setattr(cfg, k, v)
                    elif isinstance(v, dict) and hasattr(cfg, k) and isinstance(getattr(cfg, k), object):
                        sub = getattr(cfg, k)
                        for sk, sv in v.items():
                            if hasattr(sub, sk):
                                setattr(sub, sk, sv)

    cfg.scene.num_envs = int(num_envs)
    if hasattr(cfg, "num_envs"):
        cfg.num_envs = int(num_envs)

    for key, val in overrides.items():
        if key == "urdf_path":
            updated = False
            if hasattr(cfg, "urdf_path"):
                try:
                    setattr(cfg, "urdf_path", val)
                    updated = True
                except AttributeError:
                    pass
            if _set_nested_attr(cfg, "scene.drone.spawn.asset_path", val):
                updated = True
            if not updated:
                raise RuntimeError(
                    "QuadrotorEnvCfg exposes neither 'urdf_path' nor 'scene.drone.spawn.asset_path'"
                )
        elif "." in key:
            ok = _set_nested_attr(cfg, key, val)
            assert ok, f"Unknown QuadrotorEnvCfg override key: {key}"
        elif hasattr(cfg, key):
            setattr(cfg, key, val)
        else:
            raise AttributeError(f"QuadrotorEnvCfg has no public field '{key}'")
    return cfg


def create_env(env_tracker: Any, mode: str = "baseline", num_envs: int = 4, **overrides: Any) -> Any:
    """Instantiate QuadrotorEnv via public constructor and register for teardown."""
    from quadrotor_rl.envs import QuadrotorEnv

    cfg = make_env_cfg(mode=mode, num_envs=num_envs, **overrides)
    env = QuadrotorEnv(cfg=cfg)
    return env_tracker(env)


def get_drone_articulation(env: Any) -> Any:
    """Retrieve the quadrotor Articulation via public scene/env properties."""
    if hasattr(env, "scene"):
        try:
            return env.scene["drone"]
        except Exception:
            pass
        if hasattr(env.scene, "articulations") and env.scene.articulations:
            first_key = next(iter(env.scene.articulations))
            return env.scene.articulations[first_key]
    if hasattr(env, "drone"):
        return env.drone
    if hasattr(env, "robot"):
        return env.robot
    raise AttributeError("Unable to locate quadrotor articulation on QuadrotorEnv public interface")


def set_drone_state(
    env: Any,
    pos_w: torch.Tensor,
    quat_xyzw: torch.Tensor,
    lin_vel_w: torch.Tensor | None = None,
    ang_vel_w: torch.Tensor | None = None,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Set drone root pose and velocity using Isaac Lab's public Articulation API."""
    drone = get_drone_articulation(env)
    device = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.int64, device=device)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.int64)

    origins = env.scene.env_origins[env_ids]
    # pos_w passed by caller may be local-to-env or already world; callers specify local offsets when < 50m
    pose = torch.cat([pos_w.to(device=device, dtype=torch.float32) + origins, quat_xyzw.to(device=device, dtype=torch.float32)], dim=-1)
    if lin_vel_w is None:
        lin_vel_w = torch.zeros((len(env_ids), 3), dtype=torch.float32, device=device)
    if ang_vel_w is None:
        ang_vel_w = torch.zeros((len(env_ids), 3), dtype=torch.float32, device=device)
    vel = torch.cat([lin_vel_w.to(device=device, dtype=torch.float32), ang_vel_w.to(device=device, dtype=torch.float32)], dim=-1)

    drone.write_root_pose_to_sim(pose, env_ids=env_ids)
    drone.write_root_velocity_to_sim(vel, env_ids=env_ids)
    env.scene.write_data_to_sim()
    env.sim.forward()


def set_target_state(
    env: Any,
    pos_local: torch.Tensor,
    yaw: torch.Tensor,
    vel_w: torch.Tensor | None = None,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Set target 4-DoF pose (local to env_origin + yaw) via public QuadrotorEnv API."""
    device = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.int64, device=device)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.int64)

    pos_w = pos_local.to(device=device, dtype=torch.float32) + env.scene.env_origins[env_ids]
    yaw_t = yaw.to(device=device, dtype=torch.float32).reshape(-1)
    vel_t = (
        vel_w.to(device=device, dtype=torch.float32)
        if vel_w is not None
        else torch.zeros((len(env_ids), 3), dtype=torch.float32, device=device)
    )

    if hasattr(env, "set_target_poses"):
        env.set_target_poses(pos_w=pos_w, yaw=yaw_t, vel_w=vel_t, env_ids=env_ids)
    elif hasattr(env, "set_targets"):
        env.set_targets(pos_w, yaw_t, vel_t, env_ids=env_ids)
    else:
        if hasattr(env, "target_pos_w"):
            env.target_pos_w[env_ids] = pos_w
        if hasattr(env, "target_yaw"):
            env.target_yaw[env_ids] = yaw_t
        if hasattr(env, "target_vel_w"):
            env.target_vel_w[env_ids] = vel_t


def set_env_domain_params(env: Any, env_ids: torch.Tensor | None = None, **params: Any) -> None:
    """Apply explicit domain-randomization parameters via public QuadrotorEnv API."""
    if hasattr(env, "set_domain_params"):
        env.set_domain_params(env_ids=env_ids, **params)
        return
    raise AttributeError("QuadrotorEnv does not expose public set_domain_params()")


def get_motor_thrusts(env: Any) -> torch.Tensor:
    """Read current 4-motor thrusts (N) via public QuadrotorEnv API."""
    if hasattr(env, "get_motor_thrusts"):
        return env.get_motor_thrusts()
    if hasattr(env, "motor_thrusts"):
        return env.motor_thrusts
    if hasattr(env, "propulsion") and hasattr(env.propulsion, "motor_thrusts"):
        return env.propulsion.motor_thrusts
    raise AttributeError("QuadrotorEnv does not expose public motor_thrusts / get_motor_thrusts()")


def ctbr_to_raw(env: Any, ctbr: torch.Tensor) -> torch.Tensor:
    """Convert physical CTBR [wx, wy, wz, thrust_0_1] to raw [-1, 1]^4 action."""
    if hasattr(env, "ctbr_to_raw_action"):
        return env.ctbr_to_raw_action(ctbr)
    max_rate = float(getattr(env.cfg, "max_rate", MAX_RATE_RAD_S))
    raw_rates = torch.clamp(ctbr[..., :3] / max_rate, -1.0, 1.0)
    tau = torch.clamp(ctbr[..., 3:4], 0.0, 1.0)
    raw_thrust = 2.0 * torch.pow(tau, 1.0 / 3.0) - 1.0
    return torch.cat([raw_rates, raw_thrust], dim=-1)


def step_ctbr(env: Any, ctbr: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Step QuadrotorEnv with physical CTBR [wx, wy, wz, thrust_0_1] commands."""
    if hasattr(env, "step_ctbr"):
        return env.step_ctbr(ctbr)
    return env.step(ctbr_to_raw(env, ctbr))


def refresh_env_observations(env: Any) -> dict[str, torch.Tensor]:
    """Recompute observations after programmatic state/target edits via public API."""
    if hasattr(env, "compute_observations"):
        return env.compute_observations()
    if hasattr(env, "get_observations"):
        return env.get_observations()
    # Fallback: take a zero-dt or single step? Prefer public get_observations if exposed;
    # DirectRLEnv also refreshes on reset/step.
    raise AttributeError("QuadrotorEnv must expose public get_observations() or compute_observations()")


def rotate_se2_z(
    pos_local: torch.Tensor,
    vel_w: torch.Tensor,
    quat_xyzw: torch.Tensor,
    delta_yaw: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate local position, world velocity, and XYZW body->world quat around world +Z by delta_yaw."""
    c = math.cos(delta_yaw)
    s = math.sin(delta_yaw)
    r_z = torch.tensor(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=pos_local.dtype,
        device=pos_local.device,
    )
    pos_rot = pos_local @ r_z.T
    vel_rot = vel_w @ r_z.T

    # Left-multiply quaternion by q_z = [0, 0, sin(d/2), cos(d/2)] in XYZW order
    sz = math.sin(0.5 * delta_yaw)
    cz = math.cos(0.5 * delta_yaw)
    x, y, z, w = quat_xyzw.unbind(-1)
    # Hamilton product (0,0,sz,cz) * (x,y,z,w) in XYZW
    qx = cz * x - sz * y
    qy = cz * y + sz * x
    qz = cz * z + sz * w
    qw = cz * w - sz * z
    quat_rot = torch.stack([qx, qy, qz, qw], dim=-1)
    return pos_rot, vel_rot, quat_rot


def build_synthetic_rsl_rl_checkpoint(
    ckpt_path: Path,
    num_obs: int = OBS_TOTAL_DIM,
    num_critic_obs: int = 96,
    num_actions: int = ACTION_DIM,
) -> Path:
    """Create an authentic RSL-RL 5.5.1 CPU checkpoint (0 Kit) for kitless ONNX export tests."""
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    class _DummyVecEnv(VecEnv):
        def __init__(self) -> None:
            self.num_envs = 2
            self.num_obs = num_obs
            self.num_privileged_obs = num_critic_obs
            self.num_actions = num_actions
            self.max_episode_length = 10
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
            self.device = torch.device("cpu")
            self.cfg = {}
            self.obs_cache = TensorDict(
                {
                    "policy": torch.randn(self.num_envs, num_obs, dtype=torch.float32),
                    "critic": torch.randn(self.num_envs, num_critic_obs, dtype=torch.float32),
                },
                batch_size=[self.num_envs],
            )

        def get_observations(self) -> TensorDict:
            return self.obs_cache

        def reset(self) -> tuple[TensorDict, dict[str, Any]]:
            return self.obs_cache, {}

        def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
            rew = torch.zeros(self.num_envs, dtype=torch.float32)
            dones = torch.zeros(self.num_envs, dtype=torch.long)
            return self.obs_cache, rew, dones, {}

    train_cfg = {
        "seed": 42,
        "num_steps_per_env": 4,
        "save_interval": 1,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [64, 64],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [64, 64],
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 1,
            "learning_rate": 1e-3,
            "schedule": "fixed",
            "gamma": 0.99,
            "lam": 0.95,
            "clip_param": 0.2,
            "value_loss_coef": 1.0,
            "entropy_coef": 0.005,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "use_clipped_value_loss": True,
        },
    }

    dummy_env = _DummyVecEnv()
    runner = OnPolicyRunner(dummy_env, train_cfg, log_dir=None, device="cpu")
    # Update EmpiricalNormalization stats with non-trivial mean/var so normalization fusion is exercised
    obs_samples = torch.randn(16, num_obs) * 2.5 + 0.75
    policy = runner.alg.get_policy()
    if hasattr(policy, "obs_normalizer") and hasattr(policy.obs_normalizer, "update"):
        policy.obs_normalizer.update(obs_samples)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    runner.save(str(ckpt_path))
    return ckpt_path


def run_onnx_inference(onnx_path: Path, obs_np: np.ndarray) -> np.ndarray:
    """Run CPUExecutionProvider ONNXRuntime inference on (B, 72) float32 observations."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    out = sess.run([output_name], {input_name: obs_np})[0]
    return np.asarray(out)


def _infer_mlp_layout(sd: dict[str, Any], default_in_dim: int) -> tuple[int, list[int], bool]:
    """Infer (input_dim, hidden_dims, has_obs_normalizer) from an RSL-RL state_dict."""
    has_norm = any("obs_normalizer" in k for k in sd)
    norm_dim: int | None = None
    for k, v in sd.items():
        if "obs_normalizer" in k and "mean" in k and isinstance(v, torch.Tensor):
            norm_dim = int(v.shape[-1])
            break

    linear_weights: list[tuple[int, torch.Tensor]] = []
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            m = re.search(r"(?:^|\.)(\d+)\.weight$", k)
            if m is not None:
                linear_weights.append((int(m.group(1)), v))
    linear_weights.sort(key=lambda item: item[0])

    if norm_dim is not None:
        in_dim = norm_dim
    elif linear_weights:
        in_dim = int(linear_weights[0][1].shape[1])
    else:
        in_dim = default_in_dim

    hidden_dims = [int(w.shape[0]) for _, w in linear_weights[:-1]] if len(linear_weights) >= 2 else []
    return in_dim, hidden_dims, has_norm


def verify_onnx_parity_against_checkpoint(
    ckpt_path: Path,
    onnx_path: Path,
    obs_np: np.ndarray,
    atol: float = 1e-5,
) -> float:
    """Verify ONNXRuntime output matches the PyTorch Actor (+ EmpiricalNormalization + CTBR scaling) < atol."""
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    from quadrotor_rl.dynamics import action_to_ctbr

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "actor_state_dict" in ckpt or "critic_state_dict" in ckpt:
        actor_sd = ckpt.get("actor_state_dict", {})
        critic_sd = ckpt.get("critic_state_dict", {})
    elif "model_state_dict" in ckpt:
        msd = ckpt["model_state_dict"]
        actor_sd = {k: v for k, v in msd.items() if "actor" in k}
        critic_sd = {k: v for k, v in msd.items() if "critic" in k}
    else:
        raise KeyError(
            f"Checkpoint missing actor_state_dict/critic_state_dict and model_state_dict: {list(ckpt.keys())}"
        )

    actor_in_dim, actor_hidden_dims, actor_has_norm = _infer_mlp_layout(actor_sd, OBS_TOTAL_DIM)
    critic_dim, critic_hidden_dims, critic_has_norm = _infer_mlp_layout(critic_sd, OBS_TOTAL_DIM)

    class _CkptVecEnv(VecEnv):
        def __init__(self) -> None:
            self.num_envs = 2
            self.num_obs = actor_in_dim
            self.num_privileged_obs = critic_dim
            self.num_actions = ACTION_DIM
            self.max_episode_length = 10
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
            self.device = torch.device("cpu")
            self.cfg = {}
            self.obs_cache = TensorDict(
                {
                    "policy": torch.zeros(self.num_envs, actor_in_dim, dtype=torch.float32),
                    "critic": torch.zeros(self.num_envs, critic_dim, dtype=torch.float32),
                },
                batch_size=[self.num_envs],
            )

        def get_observations(self) -> TensorDict:
            return self.obs_cache

        def reset(self) -> tuple[TensorDict, dict[str, Any]]:
            return self.obs_cache, {}

        def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
            return self.obs_cache, torch.zeros(2), torch.zeros(2, dtype=torch.long), {}

    runner_cfg: dict[str, Any] | None = None
    try:
        ppo_mod = importlib.import_module("quadrotor_rl.envs.agents.rsl_rl_ppo_cfg")
        for attr_name in dir(ppo_mod):
            if attr_name.endswith("RunnerCfg"):
                cfg_obj = getattr(ppo_mod, attr_name)()
                if hasattr(cfg_obj, "to_dict"):
                    runner_cfg = cfg_obj.to_dict()
                else:
                    from isaaclab.utils import configclass_to_dict

                    runner_cfg = configclass_to_dict(cfg_obj)
                break
    except Exception:
        runner_cfg = None

    if runner_cfg is None:
        runner_cfg = {
            "seed": 42,
            "num_steps_per_env": 24,
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [256, 128, 64],
                "activation": "elu",
                "obs_normalization": True,
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
            },
            "critic": {
                "class_name": "MLPModel",
                "hidden_dims": [256, 128, 64],
                "activation": "elu",
                "obs_normalization": True,
            },
            "algorithm": {"class_name": "PPO"},
        }

    runner_cfg.setdefault("obs_groups", {"actor": ["policy"], "critic": ["critic"]})
    actor_cfg = dict(runner_cfg.get("actor", {}))
    actor_cfg.setdefault("class_name", "MLPModel")
    actor_cfg.setdefault("activation", "elu")
    if actor_hidden_dims:
        actor_cfg["hidden_dims"] = actor_hidden_dims
    actor_cfg["obs_normalization"] = actor_has_norm
    dist_cfg = dict(actor_cfg.get("distribution_cfg") or {"class_name": "GaussianDistribution", "init_std": 1.0})
    dist_cfg["std_type"] = "log" if any("log_std" in k for k in actor_sd) else "scalar"
    actor_cfg["distribution_cfg"] = dist_cfg
    runner_cfg["actor"] = actor_cfg

    critic_cfg = dict(runner_cfg.get("critic", {}))
    critic_cfg.setdefault("class_name", "MLPModel")
    critic_cfg.setdefault("activation", "elu")
    if critic_hidden_dims:
        critic_cfg["hidden_dims"] = critic_hidden_dims
    critic_cfg["obs_normalization"] = critic_has_norm
    runner_cfg["critic"] = critic_cfg

    runner_cfg["device"] = "cpu"
    runner = OnPolicyRunner(_CkptVecEnv(), runner_cfg, log_dir=None, device="cpu")
    runner.load(str(ckpt_path), map_location="cpu")

    onnx_actor = runner.alg.get_policy().as_onnx(verbose=False).cpu().eval()
    with torch.no_grad():
        x_t = torch.from_numpy(obs_np).to(dtype=torch.float32)
        pt_raw = onnx_actor(x_t)
        pt_ctbr = action_to_ctbr(pt_raw, max_rate=MAX_RATE_RAD_S, thrust_mapping="cubic").numpy()

    ort_out = run_onnx_inference(onnx_path, obs_np)
    diff_ctbr = float(np.max(np.abs(ort_out - pt_ctbr)))
    assert diff_ctbr < atol, f"PyTorch CTBR vs ONNXRuntime max abs diff {diff_ctbr:.3e} >= {atol}"
    return diff_ctbr


def is_valid_png(path: Path) -> bool:
    """Check non-empty PNG signature bytes."""
    if not path.is_file() or path.stat().st_size < 64:
        return False
    with path.open("rb") as f:
        return f.read(8) == b"\x89PNG\r\n\x1a\n"
