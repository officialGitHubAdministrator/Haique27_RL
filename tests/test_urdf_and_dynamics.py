"""Unit tests for URDF asset, Sqrt-P agile outer loop, Velocity DOB, and nonlinear powertrain."""

from __future__ import annotations

import unittest

import torch

from haique27_rl.dynamics.outer_loop import GeometricOuterLoop
from haique27_rl.dynamics.rate_controller import HierarchicalFlightController
from haique27_rl.envs.config import ACTION_DIM, HierarchicalConfig, urdf_path
from haique27_rl.utils.math_utils import quat_from_euler_xyz_wxyz


class TestUrdfAndDynamics(unittest.TestCase):
    def test_urdf_exists(self):
        p = urdf_path()
        self.assertTrue(p.exists(), f"URDF missing at {p}")
        self.assertGreater(p.stat().st_size, 500)

    def test_outer_loop_hover_and_so3_signs(self):
        cfg = HierarchicalConfig.for_stage(1)
        ol = GeometricOuterLoop(cfg, num_envs=4, device="cpu")
        q_level = quat_from_euler_xyz_wxyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
        pos = torch.tensor([[0.0, 0.0, 2.5]] * 4)
        pref = torch.tensor([[0.0, 0.0, 2.5], [2.0, 0.0, 2.5], [0.0, 2.0, 2.5], [0.0, 0.0, 3.5]])
        t_ref, w_ref = ol.compute(
            pos_local_meas=pos,
            vel_world_meas=torch.zeros(4, 3),
            q_wb_meas_wxyz=q_level,
            pos_ref=pref,
            vel_ref=torch.zeros(4, 3),
            acc_ref=torch.zeros(4, 3),
            yaw_ref=torch.zeros(4),
            active_mask=torch.ones(4, dtype=torch.bool),
        )
        self.assertAlmostEqual(float(t_ref[0]), cfg.powertrain.mass_nom * cfg.powertrain.gravity, places=3)
        self.assertTrue(torch.allclose(w_ref[0], torch.zeros(3), atol=1e-5))
        self.assertGreater(float(w_ref[1, 1]), 0.5)
        self.assertLess(float(w_ref[2, 0]), -0.5)
        self.assertGreater(float(t_ref[3]), float(t_ref[0]) + 2.0)

    def test_outer_loop_velocity_dob_and_agility_profiles(self):
        cfg = HierarchicalConfig.for_stage(3)
        ol = GeometricOuterLoop(cfg, num_envs=2, device="cpu")
        q_level = quat_from_euler_xyz_wxyz(torch.zeros(2), torch.zeros(2), torch.zeros(2))
        pos = torch.tensor([[0.0, 0.0, 2.5]] * 2)
        vel = torch.zeros(2, 3)
        for _ in range(150):
            ol.compute(
                pos_local_meas=pos,
                vel_world_meas=vel,
                q_wb_meas_wxyz=q_level,
                pos_ref=pos,
                vel_ref=torch.zeros(2, 3),
                acc_ref=torch.zeros(2, 3),
                yaw_ref=torch.zeros(2),
                active_mask=torch.ones(2, dtype=torch.bool),
            )
            vel[:, 0] += 2.5 * cfg.policy_dt
        self.assertGreater(float(ol.dob_d_hat[0, 0]), 2.2)
        self.assertLess(float(ol.dob_d_hat[0, 0]), 2.8)
        ol.set_agility_profile("sport")
        self.assertGreater(ol.v_max_xy, 7.0)
        ol.set_agility_profile("smooth")
        self.assertLess(ol.v_max_xy, 3.5)

    def test_fc_nonlinear_powertrain_and_delay(self):
        cfg = HierarchicalConfig.for_stage(3)
        fc = HierarchicalFlightController(cfg, num_envs=3, device="cpu")
        fc.reset_idx(torch.arange(3), delay_steps=torch.tensor([0, 1, 2]))
        first = [None, None, None]
        for st in range(4):
            ctbr_exec, _ = fc.push_ctbr_command(
                omega_ref=torch.full((3, 3), 0.5),
                thrust_ref=torch.full((3,), fc.t_nom),
                action_clipped=torch.zeros(3, ACTION_DIM),
                is_bench=torch.zeros(3, dtype=torch.bool),
            )
            for i in range(3):
                if first[i] is None and ctbr_exec[i, 0].item() > 0.25:
                    first[i] = st
        self.assertEqual(first, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
