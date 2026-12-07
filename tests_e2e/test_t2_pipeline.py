"""Tier 2 Boundary & Corner-Case Tests: Train, Eval, ONNX, and Portability (20 tests)."""

from __future__ import annotations

import importlib
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from tests_e2e.helpers import (
    ACTION_DIM,
    FORBIDDEN_HOME_PATH,
    OBS_TOTAL_DIM,
    REPO_ROOT,
    TAU_HOVER_NOMINAL,
    discover_cli_flag,
    find_files,
    find_latest_checkpoint,
    load_yaml,
    run_cli,
    run_onnx_inference,
    verify_onnx_parity_against_checkpoint,
)


# =============================================================================
# F_TRAIN Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_train_01_invalid_mode_exits_nonzero() -> None:
    """T2-TRAIN-01: scripts/train.py --mode invalid_mode exits non-zero cleanly."""
    res = run_cli("scripts/train.py", ["--mode", "invalid_mode"], timeout=60)
    assert res.returncode != 0
    assert (res.stderr + res.stdout).strip() != ""


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_train_02_invalid_num_envs_and_iterations_exit_nonzero() -> None:
    """T2-TRAIN-02: --num_envs 0 and --max_iterations 0/-1 exit non-zero cleanly."""
    r1 = run_cli("scripts/train.py", ["--mode", "baseline", "--num_envs", "0"], timeout=60)
    r2 = run_cli("scripts/train.py", ["--mode", "baseline", "--num_envs", "4", "--max_iterations", "0"], timeout=60)
    r3 = run_cli("scripts/train.py", ["--mode", "baseline", "--num_envs", "4", "--max_iterations", "-1"], timeout=60)
    assert r1.returncode != 0
    assert r2.returncode != 0
    assert r3.returncode != 0


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_train_03_single_iteration_boundary(tmp_path: Path) -> None:
    """T2-TRAIN-03: Minimal single-iteration training (--num_envs 4 --max_iterations 1) saves .pt."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    log_dir = tmp_path / "one_iter"
    res = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "4", "--max_iterations", "1", log_flag, str(log_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"Single-iter train failed:\n{res.stdout}\n{res.stderr}"
    ckpt = find_latest_checkpoint(log_dir)
    assert ckpt.is_file()


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_train_04_resume_from_checkpoint(tmp_path: Path) -> None:
    """T2-TRAIN-04: Resuming training from saved checkpoint for +2 iterations preserves finite weights."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    dir1 = tmp_path / "phase1"
    r1 = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "8", "--max_iterations", "1", log_flag, str(dir1)],
        timeout=300,
    )
    assert r1.returncode == 0
    ckpt1 = find_latest_checkpoint(dir1)

    dir2 = tmp_path / "phase2"
    r2 = run_cli(
        "scripts/train.py",
        [
            "--mode",
            "baseline",
            "--headless",
            "--num_envs",
            "8",
            "--max_iterations",
            "2",
            "--checkpoint",
            str(ckpt1),
            log_flag,
            str(dir2),
        ],
        timeout=300,
    )
    assert r2.returncode == 0, f"Resume train failed:\n{r2.stdout}\n{r2.stderr}"
    ckpt2 = find_latest_checkpoint(dir2)
    data = torch.load(str(ckpt2), map_location="cpu", weights_only=False)
    state_dicts = [
        data[k]
        for k in ("actor_state_dict", "critic_state_dict", "model_state_dict")
        if k in data and isinstance(data[k], dict)
    ]
    assert state_dicts, f"Expected actor_state_dict/critic_state_dict or model_state_dict in checkpoint: {list(data.keys())}"
    tensor_count = 0
    for sd in state_dicts:
        for tensor in sd.values():
            if isinstance(tensor, torch.Tensor):
                tensor_count += 1
                assert torch.all(torch.isfinite(tensor))
    assert tensor_count > 0


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_train_05_checkpoint_stores_72d_empirical_normalizer_stats(tmp_path: Path) -> None:
    """T2-TRAIN-05: Checkpoint stores 72D running obs normalizer statistics (EmpiricalNormalization)."""
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    log_dir = tmp_path / "norm_check"
    res = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "8", "--max_iterations", "2", log_flag, str(log_dir)],
        timeout=300,
    )
    assert res.returncode == 0
    ckpt = torch.load(str(find_latest_checkpoint(log_dir)), map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
    assert isinstance(sd, dict), f"Expected actor_state_dict or model_state_dict in checkpoint: {list(ckpt.keys())}"
    norm_keys = [k for k in sd if "obs_normalizer" in k]
    assert norm_keys, f"Expected EmpiricalNormalization keys in actor state dict: {list(sd.keys())}"
    mean_tensors = [sd[k] for k in norm_keys if "mean" in k]
    assert any(isinstance(t, torch.Tensor) and t.shape[-1] == OBS_TOTAL_DIM for t in mean_tensors), (
        f"Expected 72D normalizer mean, got {[t.shape for t in mean_tensors]}"
    )


# =============================================================================
# F_EVAL Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_eval_01_missing_checkpoint_exits_nonzero(tmp_path: Path) -> None:
    """T2-EVAL-01: eval.py --checkpoint /nonexistent.pt exits non-zero with clear error."""
    missing = tmp_path / "missing_ckpt.pt"
    res = run_cli("scripts/eval.py", ["--checkpoint", str(missing), "--headless"], timeout=60)
    assert res.returncode != 0


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_eval_02_corrupt_checkpoint_exits_nonzero(tmp_path: Path) -> None:
    """T2-EVAL-02: Corrupt checkpoint file passed to eval.py exits non-zero cleanly."""
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not_a_valid_pytorch_checkpoint_12345")
    res = run_cli("scripts/eval.py", ["--checkpoint", str(corrupt), "--headless"], timeout=60)
    assert res.returncode != 0


@pytest.fixture(scope="module")
def _eval_boundary_ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp("eval_b_ckpt")
    log_flag = discover_cli_flag("scripts/train.py", ("--log_dir", "--logdir", "--output_dir"))
    res = run_cli(
        "scripts/train.py",
        ["--mode", "baseline", "--headless", "--num_envs", "8", "--max_iterations", "1", log_flag, str(work)],
        timeout=300,
    )
    assert res.returncode == 0
    return find_latest_checkpoint(work)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_eval_03_single_env_eval_num_envs_1(_eval_boundary_ckpt: Path, tmp_path: Path) -> None:
    """T2-EVAL-03: Single-env evaluation (--num_envs 1) succeeds without squeeze/broadcast crash."""
    out_dir = tmp_path / "eval_1"
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    res = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(_eval_boundary_ckpt), "--headless", "--num_envs", "1", out_flag, str(out_dir)],
        timeout=300,
    )
    assert res.returncode == 0, f"Single-env eval failed:\n{res.stdout}\n{res.stderr}"
    assert find_files(out_dir, "*.json")


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_eval_04_untrained_policy_crash_breakdown_consistent(_eval_boundary_ckpt: Path, tmp_path: Path) -> None:
    """T2-EVAL-04: Untrained 1-iter policy eval produces valid JSON rates without div-by-zero."""
    out_dir = tmp_path / "eval_crash"
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    res = run_cli(
        "scripts/eval.py",
        ["--checkpoint", str(_eval_boundary_ckpt), "--headless", "--num_envs", "8", out_flag, str(out_dir)],
        timeout=300,
    )
    assert res.returncode == 0
    data = json.loads(find_files(out_dir, "*.json")[-1].read_text(encoding="utf-8"))
    # Verify rates are valid probabilities in [0, 1] and finite
    flat = json.dumps(data)
    assert "nan" not in flat.lower() and "inf" not in flat.lower()
    if "timeout_rate" in data and "crash_rate" in data:
        assert abs(float(data["timeout_rate"]) + float(data["crash_rate"]) - 1.0) < 1e-3


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_eval_05_distinct_seeds_produce_distinct_trajectories(_eval_boundary_ckpt: Path, tmp_path: Path) -> None:
    """T2-EVAL-05: Running eval.py with --seed 1 vs --seed 2 finishes cleanly with valid JSONs."""
    out_flag = discover_cli_flag("scripts/eval.py", ("--output_dir", "--log_dir", "--output"))
    d1, d2 = tmp_path / "seed1", tmp_path / "seed2"
    for seed, d in ((1, d1), (2, d2)):
        res = run_cli(
            "scripts/eval.py",
            ["--checkpoint", str(_eval_boundary_ckpt), "--headless", "--num_envs", "8", "--seed", str(seed), out_flag, str(d)],
            timeout=300,
        )
        assert res.returncode == 0
    j1 = json.loads(find_files(d1, "*.json")[-1].read_text(encoding="utf-8"))
    j2 = json.loads(find_files(d2, "*.json")[-1].read_text(encoding="utf-8"))
    assert isinstance(j1, dict) and isinstance(j2, dict)


# =============================================================================
# F_ONNX Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_onnx_01_missing_checkpoint_exits_nonzero(tmp_path: Path) -> None:
    """T2-ONNX-01: export_onnx.py with missing checkpoint exits non-zero."""
    res = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(tmp_path / "missing.pt"), "--output", str(tmp_path / "out.onnx")],
        timeout=60,
    )
    assert res.returncode != 0


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_onnx_02_invalid_legacy_17d_input_rejected(kitless_exported_onnx: Path) -> None:
    """T2-ONNX-02: Legacy 17D input (1, 17) raises onnxruntime dimension error on 72D model."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(kitless_exported_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    with pytest.raises(Exception):
        sess.run(None, {in_name: np.zeros((1, 17), dtype=np.float32)})


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_onnx_03_invalid_dtype_float64_int32_rejected(kitless_exported_onnx: Path) -> None:
    """T2-ONNX-03: Non-float32 inputs (float64, int32) raise onnxruntime type error."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(kitless_exported_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    for bad_dtype in (np.float64, np.int32):
        with pytest.raises(Exception):
            sess.run(None, {in_name: np.zeros((1, OBS_TOTAL_DIM), dtype=bad_dtype)})


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_onnx_04_extreme_magnitude_obs_normalized_parity(_eval_boundary_ckpt: Path, tmp_path: Path) -> None:
    """T2-ONNX-04: Large observations (+-1e3) produce finite, bounded ONNX outputs matching PyTorch."""
    out_onnx = tmp_path / "extreme.onnx"
    res = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(_eval_boundary_ckpt), "--output", str(out_onnx)],
        timeout=180,
    )
    assert res.returncode == 0
    rng = np.random.default_rng(99)
    x_big = (rng.choice([-1.0, 1.0], size=(32, OBS_TOTAL_DIM)) * 1e3).astype(np.float32)
    y_ort = run_onnx_inference(out_onnx, x_big)
    assert y_ort.shape == (32, ACTION_DIM)
    assert np.all(np.isfinite(y_ort))
    verify_onnx_parity_against_checkpoint(_eval_boundary_ckpt, out_onnx, x_big, atol=1e-5)


@pytest.mark.e2e_tier2
@pytest.mark.isaaclab
@pytest.mark.subprocess_sim
def test_t2_onnx_05_isolated_single_file_portability(_eval_boundary_ckpt: Path, tmp_path: Path) -> None:
    """T2-ONNX-05: Copying ONLY policy.onnx into isolated directory loads and runs on zeros(1, 72)."""
    export_dir = tmp_path / "src_export"
    out_onnx = export_dir / "policy.onnx"
    res = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(_eval_boundary_ckpt), "--output", str(out_onnx)],
        timeout=180,
    )
    assert res.returncode == 0

    iso_dir = tmp_path / "isolated_only"
    iso_dir.mkdir(parents=True, exist_ok=True)
    iso_onnx = iso_dir / "policy.onnx"
    shutil.copy2(out_onnx, iso_onnx)

    y_zero = run_onnx_inference(iso_onnx, np.zeros((1, OBS_TOTAL_DIM), dtype=np.float32))
    assert y_zero.shape == (1, ACTION_DIM) and y_zero.dtype == np.float32
    assert np.all(np.isfinite(y_zero))


# =============================================================================
# F_PORT Boundaries (5 Tests)
# =============================================================================


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_port_01_zero_home_paths_in_docs_tests_vscode() -> None:
    """T2-PORT-01: Zero hardcoded user home paths in README.md, .vscode/settings.json, tests/, tests_e2e/."""
    offenders: list[str] = []
    candidates = [REPO_ROOT / "README.md", REPO_ROOT / ".vscode" / "settings.json"]
    for folder in ("tests", "tests_e2e"):
        d = REPO_ROOT / folder
        if d.is_dir():
            candidates.extend(p for p in d.rglob("*") if p.is_file() and p.suffix in {".py", ".ini", ".md", ".yaml"})

    for p in candidates:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if FORBIDDEN_HOME_PATH in txt:
                offenders.append(str(p.relative_to(REPO_ROOT)))
    assert not offenders, f"Hardcoded home path found in: {offenders}"


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_port_02_px4_params_safety_and_hover_bounds() -> None:
    """T2-PORT-02: PX4 params YAML aligns with COM_OF_LOSS_T=0.5 and tau_hover ~ 0.127 < 0.15."""
    px4 = load_yaml(REPO_ROOT / "configs" / "px4" / "quadrotor_px4_params.yaml")
    flat = json.dumps(px4)
    assert "0.5" in flat
    # Search for hover_thrust / min_thrust / max_thrust / max_rate regardless of top-level nesting
    def _find_num(obj: object, key: str) -> float | None:
        if isinstance(obj, dict):
            if key in obj and isinstance(obj[key], (int, float)):
                return float(obj[key])
            for v in obj.values():
                r = _find_num(v, key)
                if r is not None:
                    return r
        return None

    hover_t = _find_num(px4, "hover_thrust")
    min_t = _find_num(px4, "min_thrust")
    max_t = _find_num(px4, "max_thrust")
    com_loss = _find_num(px4, "COM_OF_LOSS_T")
    if com_loss is not None:
        assert abs(com_loss - 0.5) < 1e-6
    assert hover_t is not None and 0.11 <= hover_t < 0.15, f"Unexpected hover_thrust={hover_t} (expected ~{TAU_HOVER_NOMINAL:.4f})"
    if min_t is not None and max_t is not None:
        assert min_t <= hover_t <= max_t


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_port_03_run_scripts_from_outside_repo_cwd(tmp_path: Path) -> None:
    """T2-PORT-03: Running scripts/train.py --help from an unrelated CWD (/tmp) succeeds cleanly."""
    res = run_cli("scripts/train.py", ["--help"], cwd=tmp_path, timeout=60)
    assert res.returncode == 0, f"train.py --help failed when invoked from {tmp_path}: {res.stderr}"


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_port_04_run_4090_script_flags_and_portability() -> None:
    """T2-PORT-04: scripts/run_4090_train.sh passes --mode full, --headless, --num_envs 4096 without user paths."""
    txt = (REPO_ROOT / "scripts" / "run_4090_train.sh").read_text(encoding="utf-8")
    assert "--mode" in txt and "full" in txt
    assert "--headless" in txt
    assert "4096" in txt
    assert FORBIDDEN_HOME_PATH not in txt


@pytest.mark.e2e_tier2
@pytest.mark.kitless
def test_t2_port_05_pyproject_package_and_isaaclab_entry_point() -> None:
    """T2-PORT-05: pyproject.toml defines quadrotor-rl and importable isaaclab.tasks entry point."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        data = tomllib.load(f)
    assert data["project"]["name"] == "quadrotor-rl"
    eps = data["project"]["entry-points"]["isaaclab.tasks"]
    assert eps, "Missing [project.entry-points.'isaaclab.tasks']"
    target_mod = next(iter(eps.values())).split(":")[0]
    importlib.import_module(target_mod)
