"""Export trained RSL-RL 5.5.1 Actor MLP to ONNX and verify numerical parity & CPU edge latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from haique27_rl.envs.config import ACTION_DIM, HierarchicalConfig


class StandaloneActorMLP(nn.Module):
    """Lightweight inference-only Actor MLP returning clipped 4D CTBR residual in [-1, 1]^4."""

    def __init__(self, obs_dim: int, hidden_dims: tuple[int, ...], activation: str = "elu"):
        super().__init__()
        act_cls = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}[activation.lower()]
        layers: list[nn.Module] = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(act_cls())
            in_d = h
        layers.append(nn.Linear(in_d, ACTION_DIM))
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.mlp(obs), -1.0, 1.0)


def export_and_verify_onnx(
    checkpoint_path: Path,
    h_cfg: HierarchicalConfig,
    onnx_out_path: Path,
    *,
    num_verify_samples: int = 256,
    num_latency_iters: int = 2000,
) -> dict[str, Any]:
    """Extract Actor weights from RSL-RL checkpoint, export to ONNX, and verify parity with ONNX Runtime."""
    import onnx
    import onnxruntime as ort

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    actor_sd = ckpt["actor_state_dict"]

    model = StandaloneActorMLP(
        obs_dim=h_cfg.actor_dim,
        hidden_dims=h_cfg.ppo.actor_hidden_dims,
        activation=h_cfg.ppo.activation,
    )
    # Map rsl_rl MLPModel keys ("mlp.0.weight" -> "mlp.0.weight") cleanly
    mapped = {k: v for k, v in actor_sd.items() if k.startswith("mlp.")}
    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
    model.eval()

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, h_cfg.actor_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    )

    onnx_model = onnx.load(str(onnx_out_path), load_external_data=True)
    # Inline all tensor weights so policy.onnx is a single self-contained file for edge deployment
    ext_data = onnx_out_path.with_name(onnx_out_path.name + ".data")
    if ext_data.exists():
        ext_data.unlink()
    onnx.save_model(onnx_model, str(onnx_out_path), save_as_external_data=False)
    onnx_model = onnx.load(str(onnx_out_path))
    onnx.checker.check_model(onnx_model)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Numerical parity check on random observations spanning [-2, 2]
    rng = np.random.default_rng(2026)
    test_np = rng.uniform(-2.0, 2.0, size=(num_verify_samples, h_cfg.actor_dim)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_np)).numpy()
    ort_out = sess.run(["action"], {"obs": test_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_out - ort_out)))

    # Single-sample CPU edge latency benchmark (simulating 100 Hz onboard node)
    single_obs = test_np[:1]
    for _ in range(100):
        sess.run(["action"], {"obs": single_obs})
    t0 = time.perf_counter()
    for _ in range(num_latency_iters):
        sess.run(["action"], {"obs": single_obs})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = elapsed_ms / num_latency_iters

    report = {
        "checkpoint": str(checkpoint_path),
        "onnx_path": str(onnx_out_path),
        "onnx_size_kb": round(onnx_out_path.stat().st_size / 1024.0, 2),
        "obs_dim": h_cfg.actor_dim,
        "action_dim": ACTION_DIM,
        "opset": 17,
        "verify_samples": num_verify_samples,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "parity_passed": max_abs_diff < 1.0e-5,
        "cpu_1thread_latency_ms": round(avg_latency_ms, 4),
        "realtime_100hz_budget_pct": round(avg_latency_ms / 10.0 * 100.0, 3),
    }
    meta_path = onnx_out_path.with_suffix(".verify.json")
    meta_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
