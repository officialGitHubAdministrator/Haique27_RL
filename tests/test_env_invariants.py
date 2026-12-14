"""Unit tests for 56D/112D observation invariants, yaw-drift invariance, and multi-task trajectories."""

from __future__ import annotations

import math
import unittest

import torch

from haique27_rl.dynamics.trajectory import MODE_BENCH_RATE, MultiTaskReferenceGenerator
from haique27_rl.envs.config import ACTION_DIM, CRITIC_DIM, HierarchicalConfig
from haique27_rl.utils.math_utils import gravity_body_from_quat_wxyz, quat_from_euler_xyz_wxyz
from haique27_rl.utils.obs_adapter import HierarchicalObsAdapter


class TestEnvInvariants(unittest.TestCase):
    def test_obs_adapter_dims_non_aliasing_and_bench_masking(self):
        cfg = HierarchicalConfig.for_stage(3, action_history=2)
        ad = HierarchicalObsAdapter(cfg, num_envs=2, device="cpu", enable_sensor_noise=False)
        ad.reset_idx(torch.tensor([0, 1]))
        q = quat_from_euler_xyz_wxyz(torch.zeros(2), torch.zeros(2), torch.zeros(2))
        ad.sample_pose_and_vel_measurements(
            q_true_wxyz=q,
            pos_local_true=torch.tensor([[0.0, 0.0, 2.0]] * 2),
            vel_world_true=torch.tensor([[0.0, 0.0, 0.5]] * 2),
        )
        is_bench = torch.tensor([False, True])
        out0 = ad.build_observations(
            omega_true=torch.zeros(2, 3),
            v_body_true=torch.zeros(2, 3),
            pos_local_true=torch.tensor([[0.0, 0.0, 2.0]] * 2),
            pos_ref=torch.tensor([[0.0, 0.0, 3.0]] * 2),
            omega_ref=torch.zeros(2, 3),
            thrust_ref=torch.full((2,), 15.0),
            is_bench=is_bench,
            action_exec=torch.zeros(2, ACTION_DIM),
            ext_force_world=torch.zeros(2, 3),
            ext_torque_body=torch.zeros(2, 3),
            mass_scale=torch.ones(2),
            inertia_scale=torch.ones(2, 3),
            thrust_coeff=torch.ones(2),
            com_offset=torch.zeros(2, 3),
            motor_tau=torch.full((2,), 0.025),
            delay_steps=torch.zeros(2, dtype=torch.long),
        )
        self.assertEqual(tuple(out0["policy"].shape), (2, 56))
        self.assertEqual(tuple(out0["critic"].shape), (2, CRITIC_DIM))
        self.assertGreater(float(out0["policy"][0, 9:12].abs().sum()), 0.5)
        self.assertEqual(float(out0["policy"][1, 9:12].abs().sum()), 0.0)

        snap_p = out0["policy"].clone()
        ad.record_issued_action(torch.ones(2, ACTION_DIM))
        _ = ad.build_observations(
            omega_true=torch.ones(2, 3),
            v_body_true=torch.zeros(2, 3),
            pos_local_true=torch.zeros(2, 3),
            pos_ref=torch.zeros(2, 3),
            omega_ref=torch.zeros(2, 3),
            thrust_ref=torch.full((2,), 11.77),
            is_bench=is_bench,
            action_exec=torch.zeros(2, ACTION_DIM),
            ext_force_world=torch.ones(2, 3),
            ext_torque_body=torch.ones(2, 3),
            mass_scale=torch.ones(2),
            inertia_scale=torch.ones(2, 3),
            thrust_coeff=torch.ones(2),
            com_offset=torch.zeros(2, 3),
            motor_tau=torch.full((2,), 0.025),
            delay_steps=torch.zeros(2, dtype=torch.long),
        )
        self.assertTrue(torch.equal(out0["policy"], snap_p))

    def test_gravity_body_yaw_invariance(self):
        r = torch.tensor([0.2, 0.2])
        p = torch.tensor([-0.15, -0.15])
        y = torch.tensor([0.0, math.pi * 0.75])
        q = quat_from_euler_xyz_wxyz(r, p, y)
        g = gravity_body_from_quat_wxyz(q)
        self.assertTrue(torch.allclose(g[0], g[1], atol=1e-6))

    def test_trajectory_generator_mixed_modes(self):
        cfg = HierarchicalConfig.for_stage(3)
        rg = MultiTaskReferenceGenerator(cfg, num_envs=64, device="cpu", seed=7)
        p0 = torch.tensor([[0.0, 0.0, 2.5]] * 64)
        rg.reset_idx(torch.arange(64), init_pos=p0, init_yaw=torch.zeros(64))
        q = quat_from_euler_xyz_wxyz(torch.zeros(64), torch.zeros(64), torch.zeros(64))
        for _ in range(50):
            rg.step_update(torch.arange(64), current_pos=p0, q_wb_wxyz=q)
        self.assertTrue(torch.isfinite(rg.pos_ref).all())
        self.assertTrue(torch.isfinite(rg.vel_ref).all())
        self.assertTrue(bool((rg.mode == MODE_BENCH_RATE).any()))


    def test_flu_symmetry_masks_algebraic_invariants(self):
        from haique27_rl.envs.agents.rsl_rl_ppo_cfg import build_flu_symmetry_masks

        obs_lr, act_lr, obs_fb, act_fb = build_flu_symmetry_masks(action_history=2, device="cpu")
        self.assertEqual(tuple(obs_lr.shape), (56,))
        self.assertEqual(tuple(act_lr.shape), (4,))
        self.assertTrue(torch.equal(obs_lr * obs_lr, torch.ones(56)))
        self.assertTrue(torch.equal(obs_fb * obs_fb, torch.ones(56)))
        rot180_frame = torch.tensor([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertTrue(torch.equal((obs_lr * obs_fb)[:12], rot180_frame))
        self.assertTrue(torch.equal(act_lr * act_fb, torch.tensor([-1.0, -1.0, 1.0, 1.0])))


if __name__ == "__main__":
    unittest.main()
