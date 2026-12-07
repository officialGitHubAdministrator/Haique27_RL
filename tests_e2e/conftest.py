"""Pytest configuration, 3-phase ordering, and lazy Kit singleton for Quadrotor_RL E2E tests."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_SIM_APP_HOLDER: dict[str, Any] = {"app": None}


def _has_marker(item: pytest.Item, name: str) -> bool:
    return item.get_closest_marker(name) is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Order E2E tests into 3 sequential phases to protect 8 GB VRAM on local GPUs.

    Phase A: kitless tests (0 VRAM, no Kit)
    Phase B: isaaclab and subprocess_sim (child processes exit and free VRAM before Kit starts)
    Phase C: isaaclab and not subprocess_sim (share one lazy AppLauncher singleton)
    """
    phase_a: list[pytest.Item] = []
    phase_b: list[pytest.Item] = []
    phase_c: list[pytest.Item] = []

    for item in items:
        is_isaac = _has_marker(item, "isaaclab")
        is_sub = _has_marker(item, "subprocess_sim")
        is_kitless = _has_marker(item, "kitless")

        if is_isaac and is_sub:
            phase_b.append(item)
        elif is_isaac:
            phase_c.append(item)
        elif is_kitless:
            phase_a.append(item)
        else:
            phase_a.append(item)

    items[:] = phase_a + phase_b + phase_c


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the dynamically resolved repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def sim_app() -> Any:
    """Lazily launch a single headless Isaac Sim / Kit instance for Phase C tests."""
    if _SIM_APP_HOLDER["app"] is None:
        from isaaclab.app import AppLauncher

        saved_argv = sys.argv[:]
        try:
            sys.argv = [sys.argv[0]]
            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            launcher = AppLauncher(headless=True)
            _SIM_APP_HOLDER["app"] = launcher
        finally:
            sys.argv = saved_argv
    return _SIM_APP_HOLDER["app"]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Cleanly close the shared headless Kit singleton at the end of the session."""
    launcher = _SIM_APP_HOLDER.get("app")
    if launcher is not None:
        _SIM_APP_HOLDER["app"] = None
        try:
            launcher.app.close()
        except SystemExit:
            pass
        except Exception:
            pass


@pytest.fixture
def env_tracker(sim_app: Any):
    """Create and track QuadrotorEnv instances, ensuring clean stage and GPU teardown."""
    created: list[Any] = []

    def _register(env: Any) -> Any:
        created.append(env)
        return env

    yield _register

    for env in reversed(created):
        try:
            env.close()
        except Exception:
            pass

    try:
        import isaaclab.sim as sim_utils

        sim_utils.clear_stage()
    except Exception:
        pass

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@pytest.fixture(scope="session")
def kitless_exported_onnx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build an authentic RSL-RL 5.5.1 checkpoint (pure PyTorch, 0 Kit) and export via scripts/export_onnx.py."""
    from tests_e2e.helpers import build_synthetic_rsl_rl_checkpoint, run_cli

    work_dir = tmp_path_factory.mktemp("kitless_onnx")
    ckpt_path = work_dir / "model_kitless.pt"
    onnx_path = work_dir / "policy_kitless.onnx"
    build_synthetic_rsl_rl_checkpoint(ckpt_path)
    res = run_cli(
        "scripts/export_onnx.py",
        ["--checkpoint", str(ckpt_path), "--output", str(onnx_path)],
        timeout=120,
    )
    assert res.returncode == 0, f"Kitless export_onnx.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert onnx_path.is_file(), f"Expected ONNX file at {onnx_path}"
    return onnx_path
