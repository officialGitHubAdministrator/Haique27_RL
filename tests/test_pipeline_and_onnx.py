"""Unit tests for YAML configs, single-file ONNX export parity, and step/recovery metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haique27_rl.envs.config import HierarchicalConfig, project_root
from haique27_rl.models.onnx_export import StandaloneActorMLP, export_and_verify_onnx
from haique27_rl.utils.metrics import compute_disturbance_recovery, compute_step_metrics


class TestPipelineAndOnnx(unittest.TestCase):
    def test_yaml_presets_load(self):
        cfg_dir = project_root() / "configs" / "env"
        for name in ("baseline.yaml", "dr.yaml", "full.yaml", "rtx5070_agile.yaml"):
            cfg = HierarchicalConfig.from_yaml(cfg_dir / name)
            self.assertEqual(cfg.actor_dim, 56)
            self.assertGreater(cfg.outer_loop.v_max_xy, 2.0)

    def test_onnx_export_and_parity(self):
        cfg = HierarchicalConfig.for_stage(3, action_history=2)
        actor = StandaloneActorMLP(cfg.actor_dim, cfg.ppo.actor_hidden_dims, cfg.ppo.activation)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "dummy.pt"
            onnx_p = Path(tmp) / "policy.onnx"
            torch.save({"actor_state_dict": actor.state_dict()}, ckpt_p)
            rep = export_and_verify_onnx(ckpt_p, cfg, onnx_p, num_verify_samples=64, num_latency_iters=200)
            self.assertTrue(rep["parity_passed"])
            self.assertLess(rep["max_abs_diff"], 1.0e-5)
            self.assertLess(rep["cpu_1thread_latency_ms"], 5.0)
            # Single-file ONNX must NOT emit external .data weights
            self.assertFalse(Path(str(onnx_p) + ".data").exists())

    def test_step_and_recovery_metrics(self):
        t = np.arange(0.0, 4.0, 0.01)
        w = np.zeros_like(t)
        w[t >= 2.0] = 20.0 * (1.0 - np.exp(-(t[t >= 2.0] - 2.0) / 0.08))
        m = compute_step_metrics(t, w, 20.0, step_start_s=2.0, step_end_s=3.0)
        self.assertTrue(m["settled"])
        self.assertLess(m["settling_time_s"], 0.30)
        self.assertAlmostEqual(m["overshoot_pct"], 0.0, places=2)

        w3 = np.zeros((len(t), 3))
        w3[(t >= 2.0) & (t < 2.1), 0] = 40.0
        w3[(t >= 2.1) & (t < 2.25), 0] = 40.0 * np.exp(-(t[(t >= 2.1) & (t < 2.25)] - 2.1) / 0.04)
        rec = compute_disturbance_recovery(t, w3)
        self.assertTrue(rec["recovered"])
        self.assertLess(rec["recovery_time_s"], 0.25)


if __name__ == "__main__":
    unittest.main()
