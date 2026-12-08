"""Runtime hardware & software environment metadata helper."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from datetime import datetime, timezone
from typing import Any

import torch

from haique27_rl.envs.config import project_root, urdf_path


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not_installed"


def collect_system_info() -> dict[str, Any]:
    """Collect OS, Python, PyTorch, CUDA, GPU, Isaac Lab, and RSL-RL version metadata."""
    gpu_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "device_name": props.name,
                "total_vram_mib": round(props.total_memory / (1024**2), 1),
                "cuda_version": torch.version.cuda,
            }
        )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "gpu": gpu_info,
        "isaaclab_version": _pkg_version("isaaclab"),
        "isaacsim_version": _pkg_version("isaacsim"),
        "rsl_rl_version": _pkg_version("rsl-rl-lib"),
        "project_root": str(project_root()),
        "urdf_path": str(urdf_path()),
        "urdf_exists": urdf_path().exists(),
    }
