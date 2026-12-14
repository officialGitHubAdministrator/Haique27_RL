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

    def test_actor_history_order_and_reset(self):
        """V3.3 packs newest-first states, then oldest-first issued actions."""
        cfg = HierarchicalConfig.for_stage(3, action_history=2)
        ad = HierarchicalObsAdapter(cfg, num_envs=1, device="cpu", enable_sensor_noise=False)
        env_ids = torch.tensor([0])
        zero = torch.zeros(1, 3)

        def observe(height_error):
            ad.sample_pose_and_vel_measurements(
                q_true_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                pos_local_true=zero,
                vel_world_true=zero,
            )
            return ad.build_observations(
                omega_true=zero,
                v_body_true=zero,
                pos_local_true=zero,
                pos_ref=torch.tensor([[0.0, 0.0, height_error]]),
                omega_ref=zero,
                thrust_ref=torch.tensor([ad.t_nom]),
                is_bench=torch.tensor([False]),
                action_exec=torch.zeros(1, ACTION_DIM),
                ext_force_world=zero,
                ext_torque_body=zero,
                mass_scale=torch.ones(1),
                inertia_scale=torch.ones(1, 3),
                thrust_coeff=torch.ones(1),
                com_offset=zero,
                motor_tau=torch.tensor([cfg.powertrain.motor_tau_nom]),
                delay_steps=torch.zeros(1, dtype=torch.long),
            )["policy"][0]

        ad.reset_idx(env_ids)
        actions = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, -0.6, 0.7, -0.8], [-1.2, 0.9, 0.0, 1.2]])
        first = observe(0.25)
        torch.testing.assert_close(first[:48].view(4, 12), first[:12].expand(4, -1))
        torch.testing.assert_close(first[48:], torch.zeros(8))

        ad.record_issued_action(actions[0:1])
        second = observe(0.50)
        torch.testing.assert_close(second[10:48:12], torch.tensor([0.50, 0.25, 0.25, 0.25]))
        torch.testing.assert_close(second[48:], torch.cat([torch.zeros(4), actions[0]]))
        ad.record_issued_action(actions[1:2])
        observe(0.75)
        ad.record_issued_action(actions[2:3])
        fourth = observe(1.00)
        torch.testing.assert_close(fourth[10:48:12], torch.tensor([1.00, 0.75, 0.50, 0.25]))
        torch.testing.assert_close(fourth[48:].view(2, 4), actions[1:].clamp(-1.0, 1.0))

        ad.reset_idx(env_ids)
        reset = observe(-0.50)
        torch.testing.assert_close(reset[10:48:12], torch.full((4,), -0.50))
        torch.testing.assert_close(reset[48:], torch.zeros(8))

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
