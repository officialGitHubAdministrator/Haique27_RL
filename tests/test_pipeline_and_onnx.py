"""Kitless CPU unit tests for Haique27_RL M3 pipeline scripts and ONNX opset 16 export."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FORBIDDEN_HOME = "/".join(["", "home", "wang"])
OBS_DIM = 54
CRITIC_DIM = 75
ACTION_DIM = 4


def _run_script(script_name: str, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def _build_synthetic_rsl_rl_ckpt(ckpt_path: Path, hidden_dims: list[int] | None = None) -> Path:
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    torch.manual_seed(7)
    h_dims = hidden_dims or [64, 32]

    class _DummyVecEnv(VecEnv):
        def __init__(self) -> None:
            self.num_envs = 2
            self.num_obs = OBS_DIM
            self.num_privileged_obs = CRITIC_DIM
            self.num_actions = ACTION_DIM
            self.max_episode_length = 10
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
            self.device = torch.device("cpu")
            self.cfg = {}
            self.obs_cache = TensorDict(
                {
                    "policy": torch.randn(self.num_envs, OBS_DIM, dtype=torch.float32),
                    "critic": torch.randn(self.num_envs, CRITIC_DIM, dtype=torch.float32),
                },
                batch_size=[self.num_envs],
            )

        def get_observations(self) -> TensorDict:
            return self.obs_cache

        def reset(self):
            return self.obs_cache, {}

        def step(self, actions: torch.Tensor):
            return self.obs_cache, torch.zeros(self.num_envs), torch.zeros(self.num_envs, dtype=torch.long), {}

    train_cfg = {
        "seed": 7,
        "num_steps_per_env": 4,
        "save_interval": 1,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": h_dims,
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": h_dims,
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 1,
            "learning_rate": 3e-4,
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

    runner = OnPolicyRunner(_DummyVecEnv(), train_cfg, log_dir=None, device="cpu")
    policy = runner.alg.get_policy()
    if hasattr(policy, "obs_normalizer") and hasattr(policy.obs_normalizer, "update"):
        # Populate non-trivial mean and variance to verify normalizer fusion
        policy.obs_normalizer.update(torch.randn(32, OBS_DIM) * 3.0 - 1.25)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    runner.save(str(ckpt_path))
    return ckpt_path


def _is_valid_png(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 64 and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_export_onnx_single_file_opset16_and_parity(tmp_path: Path) -> None:
    ckpt = _build_synthetic_rsl_rl_ckpt(tmp_path / "model_10.pt")
    onnx_out = tmp_path / "exported" / "haique27_policy.onnx"

    res = _run_script(
        "export_onnx.py",
        ["--checkpoint", str(ckpt), "--output", str(onnx_out), "--verify"],
    )
    assert res.returncode == 0, f"export_onnx.py failed:\n{res.stdout}\n{res.stderr}"
    assert onnx_out.is_file() and onnx_out.stat().st_size > 1024
    assert not list(onnx_out.parent.glob("*.onnx.data"))

    # Copy to isolated directory to verify self-contained weights
    iso_dir = tmp_path / "isolated"
    iso_dir.mkdir()
    iso_onnx = iso_dir / "haique27_policy.onnx"
    shutil.copy2(onnx_out, iso_onnx)

    model = onnx.load(str(iso_onnx))
    onnx.checker.check_model(model)
    opsets = [imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")]
    assert 16 in opsets
    assert model.graph.input[0].name == "obs"
    assert model.graph.output[0].name == "action"

    # Verify CTBR physical bounds and parity on 100 normal + extreme inputs
    from export_onnx import Haique27OnnxPolicy, load_rsl_rl_actor_from_checkpoint

    actor, obs_dim, act_dim = load_rsl_rl_actor_from_checkpoint(ckpt)
    assert obs_dim == OBS_DIM and act_dim == ACTION_DIM
    pt_model = Haique27OnnxPolicy(actor, max_rate=3.0, thrust_mapping="cubic").eval()

    sess = ort.InferenceSession(str(iso_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    for obs_np, tol in (
        (rng.normal(0.0, 2.0, size=(100, OBS_DIM)).astype(np.float32), 1e-5),
        ((rng.choice([-1.0, 1.0], size=(16, OBS_DIM)) * 1e3).astype(np.float32), 5e-5),
    ):
        with torch.no_grad():
            pt_out = pt_model(torch.from_numpy(obs_np)).numpy()
        ort_out = np.asarray(sess.run(["action"], {"obs": obs_np})[0], dtype=np.float32)
        assert ort_out.shape == (obs_np.shape[0], ACTION_DIM)
        assert np.all(np.isfinite(ort_out))
        assert np.max(np.abs(ort_out - pt_out)) < tol
        # Physical CTBR bounds: rates in [-3.0, 3.0], thrust in [0, 1]
        assert np.all(np.abs(ort_out[:, :3]) <= 3.0 + 1e-5)
        assert np.all((ort_out[:, 3] >= -1e-6) & (ort_out[:, 3] <= 1.0 + 1e-6))


def test_export_onnx_invalid_and_missing_checkpoint(tmp_path: Path) -> None:
    r_missing = _run_script(
        "export_onnx.py",
        ["--checkpoint", str(tmp_path / "does_not_exist.pt"), "--output", str(tmp_path / "a.onnx")],
    )
    assert r_missing.returncode != 0

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"corrupt_payload")
    r_corrupt = _run_script(
        "export_onnx.py",
        ["--checkpoint", str(corrupt), "--output", str(tmp_path / "b.onnx")],
    )
    assert r_corrupt.returncode != 0


def test_train_cli_validation_and_outside_cwd(tmp_path: Path) -> None:
    r_help = _run_script("train.py", ["--help"], cwd=tmp_path)
    assert r_help.returncode == 0
    for flag in ("--mode", "--config", "--num_envs", "--max_iterations", "--headless", "--log_dir"):
        assert flag in r_help.stdout

    assert _run_script("train.py", ["--mode", "bogus"]).returncode != 0
    assert _run_script("train.py", ["--mode", "baseline", "--num_envs", "0"]).returncode != 0
    assert _run_script("train.py", ["--mode", "baseline", "--max_iterations", "0"]).returncode != 0
    assert _run_script("train.py", ["--mode", "baseline", "--max_iterations", "-5"]).returncode != 0
    assert _run_script("train.py", ["--config", str(tmp_path / "missing.yaml")]).returncode != 0


def test_eval_cli_validation_and_corrupt_checkpoint(tmp_path: Path) -> None:
    r_help = _run_script("eval.py", ["--help"], cwd=tmp_path)
    assert r_help.returncode == 0
    for flag in ("--checkpoint", "--num_envs", "--headless", "--output_dir", "--seed", "--onnx"):
        assert flag in r_help.stdout

    assert _run_script("eval.py", ["--checkpoint", str(tmp_path / "missing.pt"), "--headless"]).returncode != 0

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not_a_checkpoint")
    assert _run_script("eval.py", ["--checkpoint", str(corrupt), "--headless"]).returncode != 0


def test_train_curve_and_eval_trajectory_plotting(tmp_path: Path) -> None:
    from torch.utils.tensorboard import SummaryWriter

    from eval import save_eval_trajectory_plots
    from train import save_training_curves_png

    tb_dir = tmp_path / "tb_run"
    writer = SummaryWriter(log_dir=str(tb_dir))
    for it in range(1, 6):
        writer.add_scalar("Train/mean_reward", float(it) * 2.5, it)
        writer.add_scalar("Train/mean_episode_length", 100.0 + it * 20.0, it)
        writer.add_scalar("Metrics/pos_error", 1.5 / it, it)
        writer.add_scalar("Metrics/yaw_error_deg", 30.0 / it, it)
    writer.flush()
    writer.close()

    curve_png = save_training_curves_png(tb_dir)
    assert _is_valid_png(curve_png)

    t = np.linspace(0.0, 2.0, 50, dtype=np.float32)
    dummy_tr = {
        "t": t,
        "pos": np.stack([np.sin(t), np.cos(t), np.ones_like(t) * 1.5], axis=-1),
        "target_pos": np.stack([np.zeros_like(t), np.zeros_like(t), np.ones_like(t) * 1.5], axis=-1),
        "yaw_deg": np.zeros_like(t),
        "target_yaw_deg": np.full_like(t, 45.0),
        "pos_err_m": np.linspace(1.0, 0.1, 50, dtype=np.float32),
        "yaw_err_deg": np.linspace(45.0, 5.0, 50, dtype=np.float32),
        "ctbr": np.tile(np.array([0.0, 0.0, 0.0, 0.127], dtype=np.float32), (50, 1)),
    }
    eval_png = save_eval_trajectory_plots({"static": dummy_tr, "moving": dummy_tr}, tmp_path / "eval_plots")
    assert _is_valid_png(eval_png)


def test_runner_override_helper() -> None:
    from train import apply_runner_overrides

    base = {
        "seed": 42,
        "num_steps_per_env": 24,
        "max_iterations": 1500,
        "save_interval": 50,
        "actor": {"distribution_cfg": {"init_std": 0.8}},
        "algorithm": {"learning_rate": 3e-4},
    }
    args = SimpleNamespace(seed=99, max_iterations=10, save_interval=None, experiment_name=None, run_name="")
    merged = apply_runner_overrides(base, {"learning_rate": 5e-4, "init_std": 0.5, "save_interval": 50}, args)
    assert merged["seed"] == 99
    assert merged["max_iterations"] == 10
    assert merged["save_interval"] == 10
    assert merged["algorithm"]["learning_rate"] == pytest.approx(5e-4)
    assert merged["actor"]["distribution_cfg"]["init_std"] == pytest.approx(0.5)


def test_eval_mode_resolution_and_crash_classification(tmp_path: Path) -> None:
    from eval import _classify_crashes, parse_args, validate_cli_args

    ckpt = _build_synthetic_rsl_rl_ckpt(tmp_path / "ckpt_eval_mode.pt")
    args = parse_args(["--checkpoint", str(ckpt), "--config", str(REPO_ROOT / "configs" / "env" / "baseline.yaml")])
    resolved_mode, _ = validate_cli_args(args)
    assert resolved_mode == "baseline"

    dummy_env = SimpleNamespace(
        cfg=SimpleNamespace(ground_z_threshold=0.15, arena_radius=12.0, arena_z_max=8.0, max_tilt_deg=85.0)
    )
    term_mask = torch.tensor([True, True, True], dtype=torch.bool)
    pre_pos = torch.tensor([[0.0, 0.0, 0.14], [0.0, 0.0, 2.0], [12.1, 0.0, 2.0]], dtype=torch.float32)
    # env 1 inverted (qx=1, qw=0 -> tilt=180 deg)
    pre_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    pre_vel = torch.zeros((3, 3), dtype=torch.float32)
    pre_ang = torch.zeros((3, 3), dtype=torch.float32)
    causes = _classify_crashes(dummy_env, term_mask, pre_pos, pre_quat, pre_vel, pre_ang, dt_policy=0.02)
    assert causes == {"ground_contact": 1, "flip": 1, "arena_exit": 1, "other": 0}


def test_ctbr_smoothness_accumulator_and_reset_masking() -> None:
    from eval import CTBRSmoothnessAccumulator

    acc = CTBRSmoothnessAccumulator(num_envs=2, max_rate=3.0, device="cpu")
    # Step 0: env0 steady low rate, env1 rail-saturated at 3.0 rad/s
    c0 = torch.tensor([[0.0, 0.0, 0.0, 0.12], [3.0, 0.0, 0.0, 0.20]], dtype=torch.float32)
    # Mark env1 done after step 0 so step 1 delta only counts env0
    acc.update(c0, done_after_step=torch.tensor([False, True]))
    # Step 1: env0 changes by [0.3, 0.6, 0.0] rad/s and +0.03 thrust; env1 jumps massively after reset (ignored in delta)
    c1 = torch.tensor([[0.3, 0.6, 0.0, 0.15], [-2.94, 0.0, 0.0, 0.90]], dtype=torch.float32)
    acc.update(c1, done_after_step=torch.tensor([False, False]))

    s = acc.summarize()
    # Only env0's step 0->1 delta counted: mean(|0.3|, |0.6|, |0.0|) = 0.3 rad/s, |0.15 - 0.12| = 0.03
    assert s["mean_action_delta_rate_rad_s"] == pytest.approx(0.3, abs=1e-6)
    assert s["mean_action_delta_thrust"] == pytest.approx(0.03, abs=1e-6)
    # 2 of 4 env-steps hit >= 0.98 * 3.0 = 2.94 rad/s (env1 at step 0 = 3.0, step 1 = 2.94)
    assert s["rail_saturation_frac"] == pytest.approx(0.5, abs=1e-6)
    expected_rms = float(np.sqrt((0.0 + 9.0 + 0.09 + 0.36 + 2.94**2) / (3.0 * 4.0)))
    assert s["rms_rate_cmd_rad_s"] == pytest.approx(expected_rms, abs=1e-5)


def test_shell_scripts_and_portability_hygiene() -> None:
    for sh_name in ("run_5060_smoke.sh", "run_4090_train.sh"):
        sh_path = SCRIPTS_DIR / sh_name
        assert sh_path.is_file()
        assert os.access(sh_path, os.X_OK), f"{sh_name} should be executable"
        chk = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
        assert chk.returncode == 0, f"bash -n failed for {sh_name}: {chk.stderr}"

    # Verify zero hardcoded user home paths across scripts/, README.md, and this test file
    text_suffixes = {".py", ".sh", ".md", ".yaml", ".yml", ".json", ".toml"}
    files_to_check = list(SCRIPTS_DIR.rglob("*")) + [REPO_ROOT / "README.md", Path(__file__)]
    for fpath in files_to_check:
        if fpath.is_file() and fpath.suffix in text_suffixes:
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            assert FORBIDDEN_HOME not in txt, f"Hardcoded home path leaked in {fpath}"
