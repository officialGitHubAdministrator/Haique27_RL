"""Tier 1 Feature Coverage Tests: Train, Eval, ONNX Export, and Portability (20 tests)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tests_e2e.helpers import (
    ACTION_DIM,
    FORBIDDEN_HOME_PATH,
    OBS_TOTAL_DIM,
    REPO_ROOT,
    discover_cli_flag,
    find_files,
    find_latest_checkpoint,
    get_quadrotor_task_id,
    is_valid_png,
    load_yaml,
    run_cli,
    run_onnx_inference,
    verify_onnx_parity_against_checkpoint,
)


# =============================================================================
# F_TRAIN (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_train_01_cli_help_flags() -> None:
    """T1-TRAIN-01: scripts/train.py --help exits 0 and documents required flags."""
    res = run_cli("scripts/train.py", ["--help"], timeout=60)
    assert res.returncode == 0, f"train.py --help failed: {res.stderr}"
    out = res.stdout + res.stderr
    for flag in ("--mode", "--num_envs", "--headless", "--max_iterations"):
        assert flag in out, f"Missing expected flag {flag} in train.py --help"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
def test_t1_train_02_gymnasium_entry_point_registration(env_tracker) -> None:
    """T1-TRAIN-02: quadrotor_rl registers Quadrotor task in gymnasium.registry and instantiates cleanly."""
    import gymnasium as gym
    from quadrotor_rl.envs import QuadrotorEnvCfg

    task_id = get_quadrotor_task_id()
    cfg = QuadrotorEnvCfg()
    cfg.scene.num_envs = 4
    env = gym.make(task_id, cfg=cfg)
    env_tracker(env)
    obs, _ = env.reset()
    assert obs["policy"].shape == (4, OBS_TOTAL_DIM)


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_train_03_baseline_train_ckpt_and_tfevents(tmp_path: Path) -> None:
    """T1-TRAIN-03: train.py --mode baseline saves valid .pt checkpoint and TensorBoard events."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    log_dir = tmp_path / "train_baseline"
    res = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "16", "--max_iterations", "3", log_flag, str(log_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"train.py baseline failed:\n{res.stdout}\n{res.stderr}"
    ckpt = find_latest_checkpoint(log_dir)
    assert ckpt.stat().st_size > 1024
    tfevents = find_files(log_dir, "events.out.tfevents*")
    assert tfevents, f"No TensorBoard event files created under {log_dir}"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_train_04_dr_mode_train(tmp_path: Path) -> None:
    """T1-TRAIN-04: train.py --mode dr completes cleanly and saves checkpoint."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    log_dir = tmp_path / "train_dr"
    res = run_cli(
        "scripts/train.py",
        ["--mode", "dr", "--headless", "--num_envs", "16", "--max_iterations", "2", log_flag, str(log_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"train.py dr failed:\n{res.stdout}\n{res.stderr}"
    ckpt = find_latest_checkpoint(log_dir)
    assert ckpt.is_file()


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_train_05_full_mode_train_and_curve_png(tmp_path: Path) -> None:
    """T1-TRAIN-05: train.py --mode full saves checkpoint and non-empty training curve PNG(s)."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    log_dir = tmp_path / "train_full"
    res = run_cli(
        "scripts/train.py",
        ["--mode", "full", "--headless", "--num_envs", "16", "--max_iterations", "3", log_flag, str(log_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"train.py full failed:\n{res.stdout}\n{res.stderr}"
    find_latest_checkpoint(log_dir)
    pngs = find_files(log_dir, "*.png")
    assert pngs and any(is_valid_png(p) for p in pngs), f"Expected valid training curve PNGs under {log_dir}"


# =============================================================================
# F_EVAL (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_eval_01_cli_help_flags() -> None:
    """T1-EVAL-01: scripts/eval.py --help exits 0 and documents checkpoint/num_envs/headless."""
    res = run_cli("scripts/eval.py", ["--help"], timeout=60)
    assert res.returncode == 0, f"eval.py --help failed: {res.stderr}"
    out = res.stdout + res.stderr
    for flag in ("--checkpoint", "--num_envs", "--headless"):
        assert flag in out, f"Missing {flag} in eval.py --help"


@pytest.fixture(scope="module")
def _trained_eval_ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a tiny 2-iteration checkpoint once for F_EVAL Phase B tests."""
    work = tmp_path_factory.mktemp("eval_ckpt")
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    res = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "8", "--max_iterations", "2", log_flag, str(work)],
        timeout=300,
    )
    assert res.returncode == 0, f"Setup train failed:\n{res.stdout}\n{res.stderr}"
    return find_latest_checkpoint(work)


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_eval_02_eval_writes_json_summary(_trained_eval_ckpt: Path, tmp_path: Path) -> None:
    """T1-EVAL-02: scripts/eval.py exits 0 and produces a valid JSON summary file."""
    out_dir = tmp_path / "eval_out"
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    res = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(_trained_eval_ckpt), "--headless", "--num_envs", "8", "--seed", "42", out_flag, str(out_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"eval.py failed:\n{res.stdout}\n{res.stderr}"
    jsons = find_files(out_dir, "*.json")
    assert jsons, f"No JSON evaluation summary generated under {out_dir}"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_eval_03_eval_json_schema_and_finite_metrics(_trained_eval_ckpt: Path, tmp_path: Path) -> None:
    """T1-EVAL-03: Eval JSON contains static pos RMSE, yaw deg, moving RMSE, timeout & crash metrics."""
    out_dir = tmp_path / "eval_metrics"
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    res = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(_trained_eval_ckpt), "--headless", "--num_envs", "8", "--seed", "42", out_flag, str(out_dir)],
        timeout=300,
    )
    assert res.returncode == 0
    json_path = find_files(out_dir, "*.json")[-1]
    data = json.loads(json_path.read_text(encoding="utf-8"))
    flat_text = json.dumps(data).lower()
    for keyword in ("static", "moving", "rmse", "yaw", "timeout", "crash"):
        assert keyword in flat_text, f"Eval JSON missing expected metric '{keyword}': {data}"

    # Verify all numeric values are finite
    def _check_finite(obj: object) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _check_finite(v)
        elif isinstance(obj, list):
            for v in obj:
                _check_finite(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            assert np.isfinite(obj), f"Non-finite value in eval JSON: {obj}"

    _check_finite(data)


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_eval_04_eval_trajectory_png_plots(_trained_eval_ckpt: Path, tmp_path: Path) -> None:
    """T1-EVAL-04: scripts/eval.py saves valid trajectory PNG plot file(s)."""
    out_dir = tmp_path / "eval_plots"
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    res = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(_trained_eval_ckpt), "--headless", "--num_envs", "8", "--seed", "7", out_flag, str(out_dir)],
        timeout=300,
    )
    assert res.returncode == 0
    pngs = find_files(out_dir, "*.png")
    assert pngs and any(is_valid_png(p) for p in pngs), f"Expected valid PNG plots in {out_dir}"


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_eval_05_eval_deterministic_reproducibility(_trained_eval_ckpt: Path, tmp_path: Path) -> None:
    """T1-EVAL-05: Running eval.py twice with identical --seed produces identical summary metrics."""
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    d1, d2 = tmp_path / "run1", tmp_path / "run2"
    for d in (d1, d2):
        res = run_cli(
            "scripts/eval.py",
            ["--checkpoint", str(_trained_eval_ckpt), "--headless", "--num_envs", "8", "--seed", "123", out_flag, str(d)],
            timeout=300,
        )
        assert res.returncode == 0

    j1 = json.loads(find_files(d1, "*.json")[-1].read_text(encoding="utf-8"))
    j2 = json.loads(find_files(d2, "*.json")[-1].read_text(encoding="utf-8"))

    def _assert_close(a: object, b: object) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a:
                if k in b and "time" not in k.lower() and "path" not in k.lower():
                    _assert_close(a[k], b[k])
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            assert abs(float(a) - float(b)) <= 1e-4

    _assert_close(j1, j2)


# =============================================================================
# F_ONNX (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_onnx_01_cli_help_flags() -> None:
    """T1-ONNX-01: scripts/export_onnx.py --help exits 0 and documents checkpoint & output args."""
    res = run_cli("scripts/export_onnx.py", ["--help"], timeout=60)
    assert res.returncode == 0, f"export_onnx.py --help failed: {res.stderr}"
    out = res.stdout + res.stderr
    assert "--checkpoint" in out and "--output" in out


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_onnx_02_export_single_file_no_sidecar(_trained_eval_ckpt: Path, tmp_path: Path) -> None:
    """T1-ONNX-02: export_onnx.py produces a single self-contained .onnx with zero .onnx.data sidecar."""
    out_onnx = tmp_path / "exported" / "policy.onnx"
    res = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(_trained_eval_ckpt), "--output", str(out_onnx)],
        timeout=180,
    )
    assert res.returncode == 0, f"export_onnx.py failed:\n{res.stdout}\n{res.stderr}"
    assert out_onnx.is_file() and out_onnx.stat().st_size > 1024
    assert not (out_onnx.parent / "policy.onnx.data").exists()
    assert not list(out_onnx.parent.glob("*.onnx.data"))


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_onnx_03_checker_opset16_and_io_schema(kitless_exported_onnx: Path) -> None:
    """T1-ONNX-03: Exported ONNX passes onnx.checker, opset 16, float32 (batch, 72) -> (batch, 4)."""
    import onnx

    model = onnx.load(str(kitless_exported_onnx))
    onnx.checker.check_model(model)
    opsets = [imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")]
    assert 16 in opsets, f"Expected opset 16, got {opsets}"

    assert len(model.graph.input) == 1
    assert len(model.graph.output) == 1
    in_tensor = model.graph.input[0].type.tensor_type
    out_tensor = model.graph.output[0].type.tensor_type
    assert in_tensor.elem_type == onnx.TensorProto.FLOAT
    assert out_tensor.elem_type == onnx.TensorProto.FLOAT
    assert len(in_tensor.shape.dim) == 2 and in_tensor.shape.dim[1].dim_value == OBS_TOTAL_DIM
    assert len(out_tensor.shape.dim) == 2 and out_tensor.shape.dim[1].dim_value == ACTION_DIM


@pytest.mark.e2e_tier1
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t1_onnx_04_pytorch_vs_onnxruntime_parity(_trained_eval_ckpt: Path, tmp_path: Path) -> None:
    """T1-ONNX-04: ONNXRuntime output matches PyTorch Actor within < 1e-5 over 100 random inputs."""
    out_onnx = tmp_path / "parity.onnx"
    res = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(_trained_eval_ckpt), "--output", str(out_onnx), "--verify"],
        timeout=180,
    )
    if res.returncode != 0:
        # Retry without --verify if script validates automatically or has no --verify flag
        res = run_cli(
            "scripts/export_onnx.py",
            ["--checkpoint", str(_trained_eval_ckpt), "--output", str(out_onnx)],
            timeout=180,
        )
    assert res.returncode == 0, f"export_onnx.py failed:\n{res.stdout}\n{res.stderr}"

    rng = np.random.default_rng(100)
    x_np = rng.normal(0.0, 1.5, size=(100, OBS_TOTAL_DIM)).astype(np.float32)
    ort_out = run_onnx_inference(out_onnx, x_np)
    assert ort_out.shape == (100, ACTION_DIM) and ort_out.dtype == np.float32
    assert np.all(np.isfinite(ort_out))
    verify_onnx_parity_against_checkpoint(_trained_eval_ckpt, out_onnx, x_np, atol=1e-5)


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_onnx_05_dynamic_batch_1_and_16_consistency(kitless_exported_onnx: Path) -> None:
    """T1-ONNX-05: ONNXRuntime supports dynamic batch=1 and batch=16 with row-for-row parity."""
    rng = np.random.default_rng(7)
    x16 = rng.normal(size=(16, OBS_TOTAL_DIM)).astype(np.float32)
    y16 = run_onnx_inference(kitless_exported_onnx, x16)
    y1 = run_onnx_inference(kitless_exported_onnx, x16[:1])
    assert y1.shape == (1, ACTION_DIM) and y1.dtype == np.float32
    assert y16.shape == (16, ACTION_DIM) and y16.dtype == np.float32
    assert np.all(np.isfinite(y16))
    assert np.max(np.abs(y1[0] - y16[0])) < 1e-6


# =============================================================================
# F_PORT (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_port_01_zero_hardcoded_home_paths() -> None:
    """T1-PORT-01: Zero hardcoded user home paths under src/, scripts/, and configs/."""
    offenders: list[str] = []
    for folder in ("src", "scripts", "configs"):
        base = REPO_ROOT / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".sh", ".toml", ".json", ".md"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if FORBIDDEN_HOME_PATH in txt:
                    offenders.append(str(p.relative_to(REPO_ROOT)))
    assert not offenders, f"Found hardcoded user home paths in: {offenders}"


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_port_02_all_yaml_configs_parse_cleanly() -> None:
    """T1-PORT-02: All 6 YAML presets (5 env + 1 px4) exist and parse as valid mappings."""
    expected = [
        REPO_ROOT / "configs" / "env" / "baseline.yaml",
        REPO_ROOT / "configs" / "env" / "dr.yaml",
        REPO_ROOT / "configs" / "env" / "full.yaml",
        REPO_ROOT / "configs" / "env" / "rtx5060_smoke.yaml",
        REPO_ROOT / "configs" / "env" / "rtx4090_full.yaml",
        REPO_ROOT / "configs" / "px4" / "quadrotor_px4_params.yaml",
    ]
    for path in expected:
        assert path.is_file(), f"Missing config file: {path}"
        data = load_yaml(path)
        assert len(data) > 0


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_port_03_rtx4090_config_and_launch_script() -> None:
    """T1-PORT-03: rtx4090_full.yaml specifies num_envs=4096 and run_4090_train.sh passes bash -n."""
    cfg_4090 = load_yaml(REPO_ROOT / "configs" / "env" / "rtx4090_full.yaml")
    flat = json.dumps(cfg_4090)
    assert "4096" in flat, f"Expected num_envs=4096 in rtx4090_full.yaml: {cfg_4090}"

    sh_path = REPO_ROOT / "scripts" / "run_4090_train.sh"
    assert sh_path.is_file(), f"Missing {sh_path}"
    sh_txt = sh_path.read_text(encoding="utf-8")
    assert FORBIDDEN_HOME_PATH not in sh_txt
    chk = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
    assert chk.returncode == 0, f"bash -n failed for run_4090_train.sh: {chk.stderr}"


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_port_04_rtx5060_smoke_config_and_launch_script() -> None:
    """T1-PORT-04: rtx5060_smoke.yaml bounds num_envs <= 1024 and run_5060_smoke.sh passes bash -n."""
    cfg_5060 = load_yaml(REPO_ROOT / "configs" / "env" / "rtx5060_smoke.yaml")
    num_envs = cfg_5060.get("num_envs") or cfg_5060.get("env", {}).get("num_envs") or cfg_5060.get("scene", {}).get("num_envs")
    if num_envs is not None:
        assert int(num_envs) <= 1024, f"RTX 5060 num_envs={num_envs} exceeds 1024"

    sh_path = REPO_ROOT / "scripts" / "run_5060_smoke.sh"
    assert sh_path.is_file(), f"Missing {sh_path}"
    sh_txt = sh_path.read_text(encoding="utf-8")
    assert FORBIDDEN_HOME_PATH not in sh_txt
    chk = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
    assert chk.returncode == 0, f"bash -n failed for run_5060_smoke.sh: {chk.stderr}"


@pytest.mark.e2e_tier1
@pytest.mark.kitless
def test_t1_port_05_interface_contract_v5_and_readme_docs() -> None:
    """T1-PORT-05: INTERFACE_CONTRACT.md documents v5 (72D, xyzw/wxyz, tau_hover~0.127) and README covers 4090."""
    contract = (REPO_ROOT / "docs" / "INTERFACE_CONTRACT.md").read_text(encoding="utf-8")
    for token in ("v5", "72", "xyzw", "wx_cmd", "thrust_cmd", "0.127"):
        assert token in contract, f"INTERFACE_CONTRACT.md missing v5 token '{token}'"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "4090" in readme and ("run_4090_train.sh" in readme or "train.py" in readme)
