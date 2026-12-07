#!/usr/bin/env python3
"""Export an RSL-RL 5.5.1 Quadrotor checkpoint to a single-file ONNX opset 16 graph.

This script runs 100% kitless on CPU without Isaac Sim or GPU dependencies.
It fuses EmpiricalNormalization (inside the RSL-RL actor) and physical FLU CTBR
scaling (`action_to_ctbr`) directly into the exported ONNX graph:

    obs: float32[batch, 72] -> action: float32[batch, 4]  ([wx, wy, wz, thrust])
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
import yaml

from quadrotor_rl.dynamics import action_to_ctbr

DEFAULT_OBS_DIM = 72
DEFAULT_ACTION_DIM = 4
DEFAULT_MAX_RATE = 3.0
DEFAULT_THRUST_MAPPING = "cubic"


class QuadrotorOnnxPolicy(nn.Module):
    """Wraps an RSL-RL ONNX-ready actor with deterministic FLU CTBR action scaling."""

    def __init__(
        self,
        actor_module: nn.Module,
        max_rate: float = DEFAULT_MAX_RATE,
        thrust_mapping: str = DEFAULT_THRUST_MAPPING,
    ) -> None:
        super().__init__()
        self.actor = actor_module
        self.max_rate = float(max_rate)
        self.thrust_mapping = str(thrust_mapping)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw_action = self.actor(obs)
        return action_to_ctbr(
            raw_action,
            max_rate=self.max_rate,
            thrust_mapping=self.thrust_mapping,
        )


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
            match = re.search(r"(?:^|\.)(\d+)\.weight$", k)
            if match is not None:
                linear_weights.append((int(match.group(1)), v))
    linear_weights.sort(key=lambda item: item[0])

    if norm_dim is not None:
        in_dim = norm_dim
    elif linear_weights:
        in_dim = int(linear_weights[0][1].shape[1])
    else:
        in_dim = default_in_dim

    hidden_dims = [int(w.shape[0]) for _, w in linear_weights[:-1]] if len(linear_weights) >= 2 else []
    return in_dim, hidden_dims, has_norm


def _infer_action_dim(sd: dict[str, Any], default_action_dim: int = DEFAULT_ACTION_DIM) -> int:
    """Infer actor output action dimension from linear weights."""
    linear_weights: list[tuple[int, torch.Tensor]] = []
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            match = re.search(r"(?:^|\.)(\d+)\.weight$", k)
            if match is not None:
                linear_weights.append((int(match.group(1)), v))
    linear_weights.sort(key=lambda item: item[0])
    if linear_weights:
        return int(linear_weights[-1][1].shape[0])
    return default_action_dim


def load_rsl_rl_actor_from_checkpoint(
    ckpt_path: Path,
    activation: str = "elu",
) -> tuple[nn.Module, int, int]:
    """Load an RSL-RL 5.5.1 checkpoint on CPU and return (onnx_actor, obs_dim, action_dim)."""
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint is not a dict: {type(ckpt)}")

    if "actor_state_dict" in ckpt or "critic_state_dict" in ckpt:
        actor_sd = ckpt.get("actor_state_dict", {})
        critic_sd = ckpt.get("critic_state_dict", {})
    elif "model_state_dict" in ckpt:
        msd = ckpt["model_state_dict"]
        actor_sd = {k: v for k, v in msd.items() if "actor" in k}
        critic_sd = {k: v for k, v in msd.items() if "critic" in k}
    else:
        raise KeyError(
            f"Checkpoint missing actor_state_dict/critic_state_dict or model_state_dict. "
            f"Available keys: {list(ckpt.keys())}"
        )

    if not actor_sd:
        raise ValueError(f"Checkpoint contains empty actor state dict: {ckpt_path}")

    actor_in_dim, actor_hidden_dims, actor_has_norm = _infer_mlp_layout(actor_sd, DEFAULT_OBS_DIM)
    critic_in_dim, critic_hidden_dims, critic_has_norm = _infer_mlp_layout(critic_sd, actor_in_dim)
    action_dim = _infer_action_dim(actor_sd, DEFAULT_ACTION_DIM)

    std_type = "log" if any("log_std" in k for k in actor_sd) else "scalar"

    class _DummyVecEnv(VecEnv):
        def __init__(self) -> None:
            self.num_envs = 2
            self.num_obs = actor_in_dim
            self.num_privileged_obs = critic_in_dim
            self.num_actions = action_dim
            self.max_episode_length = 10
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
            self.device = torch.device("cpu")
            self.cfg = {}
            self.obs_cache = TensorDict(
                {
                    "policy": torch.zeros(self.num_envs, actor_in_dim, dtype=torch.float32),
                    "critic": torch.zeros(self.num_envs, critic_in_dim, dtype=torch.float32),
                },
                batch_size=[self.num_envs],
            )

        def get_observations(self) -> TensorDict:
            return self.obs_cache

        def reset(self) -> tuple[TensorDict, dict[str, Any]]:
            return self.obs_cache, {}

        def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
            return self.obs_cache, torch.zeros(self.num_envs), torch.zeros(self.num_envs, dtype=torch.long), {}

    runner_cfg: dict[str, Any] = {
        "seed": 42,
        "num_steps_per_env": 4,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": actor_hidden_dims or [256, 128, 64],
            "activation": activation,
            "obs_normalization": actor_has_norm,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": std_type,
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": critic_hidden_dims or [256, 256, 128],
            "activation": activation,
            "obs_normalization": critic_has_norm,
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
        "device": "cpu",
    }

    runner = OnPolicyRunner(_DummyVecEnv(), runner_cfg, log_dir=None, device="cpu")
    runner.load(str(ckpt_path), map_location="cpu")
    onnx_actor = runner.alg.get_policy().as_onnx(verbose=False).cpu().eval()
    return onnx_actor, actor_in_dim, action_dim


def verify_onnx_model(
    export_model: nn.Module,
    onnx_path: Path,
    obs_dim: int,
    action_dim: int,
    expected_opset: int = 16,
    num_samples: int = 100,
    atol: float = 1e-5,
    seed: int = 42,
) -> float:
    """Validate ONNX schema, single-file self-containment, and PyTorch vs ONNXRuntime parity."""
    import onnx
    import onnxruntime as ort

    sidecars = sorted(
        set(onnx_path.parent.glob(f"{onnx_path.name}.data*"))
        | set(onnx_path.parent.glob(f"{onnx_path.stem}.onnx.data*"))
    )
    if sidecars:
        raise RuntimeError(f"External ONNX data sidecar(s) detected: {sidecars}")

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    opsets = [imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")]
    if expected_opset not in opsets:
        raise RuntimeError(f"Expected ONNX opset {expected_opset}, got {opsets}")

    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError(
            f"Expected 1 input and 1 output, got {len(model.graph.input)} inputs and {len(model.graph.output)} outputs"
        )

    in_t = model.graph.input[0].type.tensor_type
    out_t = model.graph.output[0].type.tensor_type
    if in_t.elem_type != onnx.TensorProto.FLOAT or out_t.elem_type != onnx.TensorProto.FLOAT:
        raise RuntimeError("ONNX input and output must be float32 (TensorProto.FLOAT).")
    if len(in_t.shape.dim) != 2 or in_t.shape.dim[1].dim_value != obs_dim:
        raise RuntimeError(f"Unexpected ONNX input shape: expected [batch, {obs_dim}]")
    if len(out_t.shape.dim) != 2 or out_t.shape.dim[1].dim_value != action_dim:
        raise RuntimeError(f"Unexpected ONNX output shape: expected [batch, {action_dim}]")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(seed)
    obs_np = rng.normal(0.0, 2.0, size=(num_samples, obs_dim)).astype(np.float32)

    with torch.no_grad():
        pt_out = export_model(torch.from_numpy(obs_np)).cpu().numpy()

    ort_out = np.asarray(sess.run([out_name], {in_name: obs_np})[0], dtype=np.float32)
    if ort_out.shape != (num_samples, action_dim):
        raise RuntimeError(f"Unexpected ONNXRuntime output shape: {ort_out.shape}")
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError("Non-finite values detected in ONNXRuntime output.")

    max_diff = float(np.max(np.abs(ort_out - pt_out)))
    if max_diff >= atol:
        raise RuntimeError(
            f"ONNXRuntime parity check failed: max abs diff {max_diff:.3e} >= tolerance {atol:.3e}"
        )

    # Dynamic batch=1 vs batch=N consistency check
    ort_single = np.asarray(sess.run([out_name], {in_name: obs_np[:1]})[0], dtype=np.float32)
    if ort_single.shape != (1, action_dim):
        raise RuntimeError(f"Dynamic batch=1 check failed: shape {ort_single.shape}")
    batch_diff = float(np.max(np.abs(ort_single[0] - ort_out[0])))
    if batch_diff >= 1e-5:
        raise RuntimeError(f"Dynamic batch=1 vs batch={num_samples} mismatch: {batch_diff:.3e}")

    return max_diff


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    output_path: Path,
    max_rate: float = DEFAULT_MAX_RATE,
    thrust_mapping: str = DEFAULT_THRUST_MAPPING,
    opset: int = 16,
    activation: str = "elu",
    verify: bool = True,
    num_verify_samples: int = 100,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Export an RSL-RL checkpoint to a standalone single-file ONNX graph."""
    onnx_actor, obs_dim, action_dim = load_rsl_rl_actor_from_checkpoint(
        checkpoint_path,
        activation=activation,
    )
    export_model = QuadrotorOnnxPolicy(
        actor_module=onnx_actor,
        max_rate=max_rate,
        thrust_mapping=thrust_mapping,
    ).cpu().eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove any stale sidecar from previous runs
    stale_sidecar = output_path.parent / f"{output_path.name}.data"
    if stale_sidecar.exists():
        stale_sidecar.unlink()

    dummy_obs = torch.zeros(1, obs_dim, dtype=torch.float32)
    torch.onnx.export(
        export_model,
        (dummy_obs,),
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )

    max_diff: float | None = None
    if verify:
        max_diff = verify_onnx_model(
            export_model=export_model,
            onnx_path=output_path,
            obs_dim=obs_dim,
            action_dim=action_dim,
            expected_opset=opset,
            num_samples=num_verify_samples,
            atol=atol,
        )

    return {
        "checkpoint": str(checkpoint_path),
        "output": str(output_path),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "opset": opset,
        "max_rate": max_rate,
        "thrust_mapping": thrust_mapping,
        "max_abs_diff": max_diff,
        "file_size_bytes": output_path.stat().st_size,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained Quadrotor RSL-RL 5.5.1 checkpoint to a single-file ONNX opset 16 policy."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the RSL-RL .pt checkpoint file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the single-file .onnx model.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional env YAML config to read max_rate and thrust_mapping.",
    )
    parser.add_argument(
        "--max_rate",
        type=float,
        default=None,
        help=f"Maximum FLU body rate (rad/s) for CTBR scaling (default: {DEFAULT_MAX_RATE}).",
    )
    parser.add_argument(
        "--thrust_mapping",
        type=str,
        choices=("cubic", "quadratic", "linear"),
        default=None,
        help=f"Normalized collective thrust mapping (default: {DEFAULT_THRUST_MAPPING}).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=16,
        help="ONNX opset version (default: 16).",
    )
    parser.add_argument(
        "--activation",
        type=str,
        default="elu",
        help="MLP activation name matching the checkpoint (default: elu).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Run ONNXRuntime CPU parity verification against PyTorch (enabled by default).",
    )
    parser.add_argument(
        "--no_verify",
        action="store_true",
        default=False,
        help="Skip ONNXRuntime parity verification.",
    )
    parser.add_argument(
        "--num_verify_samples",
        type=int,
        default=100,
        help="Number of random float32 samples for ONNXRuntime parity verification (default: 100).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Maximum allowed absolute difference between PyTorch and ONNXRuntime (default: 1e-5).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    max_rate = DEFAULT_MAX_RATE
    thrust_mapping = DEFAULT_THRUST_MAPPING
    if args.config is not None:
        if not args.config.is_file():
            print(f"[export_onnx] Error: config file not found: {args.config}", file=sys.stderr)
            return 1
        with args.config.open("r", encoding="utf-8") as f:
            cfg_data = yaml.safe_load(f) or {}
        if isinstance(cfg_data, dict):
            if "max_rate" in cfg_data:
                max_rate = float(cfg_data["max_rate"])
            if "thrust_mapping" in cfg_data:
                thrust_mapping = str(cfg_data["thrust_mapping"])

    if args.max_rate is not None:
        max_rate = float(args.max_rate)
    if args.thrust_mapping is not None:
        thrust_mapping = str(args.thrust_mapping)

    if max_rate <= 0.0:
        print(f"[export_onnx] Error: --max_rate must be > 0, got {max_rate}", file=sys.stderr)
        return 1

    try:
        info = export_checkpoint_to_onnx(
            checkpoint_path=args.checkpoint,
            output_path=args.output,
            max_rate=max_rate,
            thrust_mapping=thrust_mapping,
            opset=args.opset,
            activation=args.activation,
            verify=not args.no_verify,
            num_verify_samples=args.num_verify_samples,
            atol=args.atol,
        )
    except Exception as exc:
        print(f"[export_onnx] Export failed: {exc}", file=sys.stderr)
        return 1

    diff_str = f"{info['max_abs_diff']:.3e}" if info["max_abs_diff"] is not None else "skipped"
    print(
        f"[export_onnx] Exported {info['output']} "
        f"(opset={info['opset']}, shape=[batch,{info['obs_dim']}]->[batch,{info['action_dim']}], "
        f"size={info['file_size_bytes']} B, max_abs_diff={diff_str})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
