"""Multi-task reference generator: hover, point-to-point random waypoints, smooth trajectories with dwell, and bench rate."""

from __future__ import annotations

import math

import torch

from haique27_rl.utils.math_utils import gravity_body_from_quat_wxyz

from haique27_rl.envs.config import DEG2RAD, HierarchicalConfig

MODE_HOVER_DIST: int = 0
MODE_P2P_WAYPOINTS: int = 1
MODE_SMOOTH_TRAJ: int = 2
MODE_BENCH_RATE: int = 3


class MultiTaskReferenceGenerator:
    """Vectorized per-env reference generator supporting mixed training tasks and deterministic eval overrides."""

    def __init__(self, cfg: HierarchicalConfig, num_envs: int, device: torch.device | str, seed: int = 11):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dt = cfg.policy_dt
        self._gen = torch.Generator(device=self.device).manual_seed(seed * 1009 + 73)

        self.mode = torch.full((num_envs,), MODE_P2P_WAYPOINTS, dtype=torch.long, device=self.device)
        self.pos_ref = torch.zeros(num_envs, 3, device=self.device)
        self.pos_ref[:, 2] = cfg.timing.init_z_m
        self.vel_ref = torch.zeros(num_envs, 3, device=self.device)
        self.acc_ref = torch.zeros(num_envs, 3, device=self.device)
        self.yaw_ref = torch.zeros(num_envs, device=self.device)
        self.bench_omega_ref = torch.zeros(num_envs, 3, device=self.device)

        # Waypoint & bench timers
        self.wp_timer = torch.zeros(num_envs, device=self.device)
        self.bench_timer = torch.zeros(num_envs, device=self.device)
        self.switched_this_step = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        # Smooth trajectory parameters (0=circle, 1=figure-8, 2=Lissajous 3D)
        self.traj_type = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.traj_center = torch.zeros(num_envs, 3, device=self.device)
        self.traj_radius = torch.full((num_envs,), 1.8, device=self.device)
        self.traj_z_amp = torch.zeros(num_envs, device=self.device)
        self.traj_omega = torch.ones(num_envs, device=self.device)
        self.traj_phase = torch.zeros(num_envs, device=self.device)
        self.traj_t_active = torch.zeros(num_envs, device=self.device)
        self.traj_cycle_t = torch.zeros(num_envs, device=self.device)

    @property
    def is_bench(self) -> torch.Tensor:
        return self.mode == MODE_BENCH_RATE

    def _rand_u(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(shape, device=self.device, generator=self._gen)

    def reset_idx(self, env_ids: torch.Tensor, init_pos: torch.Tensor, init_yaw: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        n = int(env_ids.numel())
        tm = self.cfg.task_mix

        probs = torch.tensor(
            [tm.prob_hover_dist, tm.prob_p2p_waypoints, tm.prob_smooth_traj, tm.prob_bench_rate],
            dtype=torch.float32,
            device=self.device,
        )
        probs = probs / probs.sum().clamp(min=1e-6)
        cdf = torch.cumsum(probs, dim=0)
        u = torch.rand((n,), device=self.device, generator=self._gen)
        modes = torch.searchsorted(cdf, u).clamp(0, 3)
        self.mode[env_ids] = modes

        self.pos_ref[env_ids] = init_pos
        self.vel_ref[env_ids] = 0.0
        self.acc_ref[env_ids] = 0.0
        self.yaw_ref[env_ids] = init_yaw
        self.bench_omega_ref[env_ids] = 0.0
        self.switched_this_step[env_ids] = False

        # Mode 1: P2P random waypoints — sample first target immediately (with occasional initial hover)
        m_p2p = env_ids[modes == MODE_P2P_WAYPOINTS]
        if m_p2p.numel() > 0:
            self._sample_new_waypoints(m_p2p, current_pos=init_pos[modes == MODE_P2P_WAYPOINTS])

        # Mode 2: Smooth trajectory with move-then-dwell
        m_trj = env_ids[modes == MODE_SMOOTH_TRAJ]
        if m_trj.numel() > 0:
            nt = int(m_trj.numel())
            self.traj_type[m_trj] = torch.randint(0, 3, (nt,), device=self.device, generator=self._gen)
            rad = self._rand_u((nt,), *tm.traj_radius_range_m)
            spd = self._rand_u((nt,), *tm.traj_speed_range_m_s)
            omega = (spd / rad.clamp(min=0.5)).clamp(0.3, 2.5)
            phase = self._rand_u((nt,), 0.0, 2.0 * math.pi)
            z_amp = self._rand_u((nt,), 0.0, 0.45)

            self.traj_radius[m_trj] = rad
            self.traj_omega[m_trj] = omega
            self.traj_phase[m_trj] = phase
            self.traj_z_amp[m_trj] = z_amp
            self.traj_t_active[m_trj] = 0.0
            self.traj_cycle_t[m_trj] = 0.0
            # Center trajectory so t=0 starts right at init_pos (zero initial step discontinuity!)
            p0, _, _ = self._eval_smooth_offset(
                self.traj_type[m_trj], rad, z_amp, omega, phase, torch.zeros(nt, device=self.device)
            )
            self.traj_center[m_trj] = init_pos[modes == MODE_SMOOTH_TRAJ] - p0
            self.pos_ref[m_trj] = init_pos[modes == MODE_SMOOTH_TRAJ]

        # Mode 3: Bench rate tracking
        m_bench = env_ids[modes == MODE_BENCH_RATE]
        if m_bench.numel() > 0:
            self.bench_timer[m_bench] = 0.0

    def _sample_new_waypoints(self, env_ids: torch.Tensor, current_pos: torch.Tensor) -> None:
        n = int(env_ids.numel())
        tm = self.cfg.task_mix
        rad = tm.wp_xy_radius_m
        xy = self._rand_u((n, 2), -rad, rad)
        z = self._rand_u((n, 1), *tm.wp_z_range_m)
        target = torch.cat([xy, z], dim=-1)
        # Keep single-hop step bounded to <= 6.0 m for agile point-to-point legs
        delta = target - current_pos
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True)
        scale = torch.clamp(6.0 / dist.clamp(min=1.0e-5), max=1.0)
        target = current_pos + delta * scale
        target[:, 2] = target[:, 2].clamp(*tm.wp_z_range_m)

        self.pos_ref[env_ids] = target
        self.vel_ref[env_ids] = 0.0
        self.acc_ref[env_ids] = 0.0
        self.yaw_ref[env_ids] = self._rand_u((n,), -math.pi, math.pi)
        self.wp_timer[env_ids] = self._rand_u((n,), *tm.wp_dwell_range_s)

    @staticmethod
    def _eval_smooth_offset(
        traj_type: torch.Tensor,
        radius: torch.Tensor,
        z_amp: torch.Tensor,
        omega: torch.Tensor,
        phase: torch.Tensor,
        t_act: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Analytic offset (p, v, a) for 0=circle, 1=figure-8, 2=3D Lissajous."""
        th = omega * t_act + phase
        ct, st = torch.cos(th), torch.sin(th)
        c2, s2 = torch.cos(2.0 * th), torch.sin(2.0 * th)

        # Circle
        p_c = torch.stack([radius * ct, radius * st, torch.zeros_like(ct)], dim=-1)
        v_c = torch.stack([-radius * omega * st, radius * omega * ct, torch.zeros_like(ct)], dim=-1)
        a_c = torch.stack([-radius * omega**2 * ct, -radius * omega**2 * st, torch.zeros_like(ct)], dim=-1)

        # Figure-8: x = R sin(th), y = 0.5*R sin(2*th)
        p_8 = torch.stack([radius * st, 0.5 * radius * s2, z_amp * st], dim=-1)
        v_8 = torch.stack([radius * omega * ct, radius * omega * c2, z_amp * omega * ct], dim=-1)
        a_8 = torch.stack([-radius * omega**2 * st, -2.0 * radius * omega**2 * s2, -z_amp * omega**2 * st], dim=-1)

        # 3D Lissajous: x = R sin(th), y = R cos(1.5*th), z = z_amp sin(2*th)
        th15 = 1.5 * th
        p_l = torch.stack([radius * st, radius * torch.cos(th15), z_amp * s2], dim=-1)
        v_l = torch.stack(
            [radius * omega * ct, -1.5 * radius * omega * torch.sin(th15), 2.0 * z_amp * omega * c2], dim=-1
        )
        a_l = torch.stack(
            [-radius * omega**2 * st, -2.25 * radius * omega**2 * torch.cos(th15), -4.0 * z_amp * omega**2 * s2],
            dim=-1,
        )

        is_0 = (traj_type == 0).unsqueeze(-1)
        is_1 = (traj_type == 1).unsqueeze(-1)
        p = torch.where(is_0, p_c, torch.where(is_1, p_8, p_l))
        v = torch.where(is_0, v_c, torch.where(is_1, v_8, v_l))
        a = torch.where(is_0, a_c, torch.where(is_1, a_8, a_l))
        return p, v, a

    def step_update(
        self,
        env_ids: torch.Tensor,
        *,
        current_pos: torch.Tensor,
        q_wb_wxyz: torch.Tensor,
    ) -> None:
        """Advance references by 1 policy step for continuing envs."""
        self.switched_this_step.zero_()
        if env_ids.numel() == 0:
            return

        modes = self.mode[env_ids]
        tm = self.cfg.task_mix

        # 1. Waypoint dwell countdown & switch
        p2p_ids = env_ids[modes == MODE_P2P_WAYPOINTS]
        if p2p_ids.numel() > 0:
            self.wp_timer[p2p_ids] -= self.dt
            expired = self.wp_timer[p2p_ids] <= 1.0e-6
            if bool(expired.any()):
                sw_ids = p2p_ids[expired]
                self._sample_new_waypoints(sw_ids, current_pos=current_pos[sw_ids])
                self.switched_this_step[sw_ids] = True

        # 2. Smooth trajectory with smooth ramp-down into move-then-dwell hover
        trj_ids = env_ids[modes == MODE_SMOOTH_TRAJ]
        if trj_ids.numel() > 0:
            cycle_len = tm.traj_move_s + tm.traj_dwell_s
            ct = torch.remainder(self.traj_cycle_t[trj_ids] + self.dt, cycle_len)
            self.traj_cycle_t[trj_ids] = ct
            # Smooth cosine speed envelope over [0, traj_move_s] (0 -> 1 -> 0 at start & stop!)
            in_move = ct < tm.traj_move_s
            ramp_s = 0.5
            s_up = torch.clamp(ct / ramp_s, 0.0, 1.0)
            s_dn = torch.clamp((tm.traj_move_s - ct) / ramp_s, 0.0, 1.0)
            speed_gain = torch.where(
                in_move,
                0.5 - 0.5 * torch.cos(math.pi * torch.minimum(s_up, s_dn)),
                torch.zeros_like(ct),
            )
            self.traj_t_active[trj_ids] += self.dt * speed_gain
            p_off, v_off, a_off = self._eval_smooth_offset(
                self.traj_type[trj_ids],
                self.traj_radius[trj_ids],
                self.traj_z_amp[trj_ids],
                self.traj_omega[trj_ids],
                self.traj_phase[trj_ids],
                self.traj_t_active[trj_ids],
            )
            p_world = self.traj_center[trj_ids] + p_off
            p_world[:, 2] = p_world[:, 2].clamp(*tm.wp_z_range_m)
            self.pos_ref[trj_ids] = p_world
            self.vel_ref[trj_ids] = v_off * speed_gain.unsqueeze(-1)
            self.acc_ref[trj_ids] = a_off * (speed_gain * speed_gain).unsqueeze(-1)

        # 3. Bench pure-rate command generator (flight-envelope safe within +/-50 deg)
        bench_ids = env_ids[modes == MODE_BENCH_RATE]
        if bench_ids.numel() > 0:
            self.bench_timer[bench_ids] -= self.dt
            expired = self.bench_timer[bench_ids] <= 1.0e-6
            if bool(expired.any()):
                b_ids = bench_ids[expired]
                nb = int(b_ids.numel())
                hold_s = self._rand_u((nb,), 0.30, 1.00)
                self.bench_timer[b_ids] = hold_s
                max_rad = tm.bench_max_rate_deg_s * DEG2RAD
                max_tilt = tm.bench_max_tilt_deg * DEG2RAD

                u = torch.rand((nb,), device=self.device, generator=self._gen)
                raw = self._rand_u((nb, 3), -max_rad, max_rad)
                cmd = torch.zeros(nb, 3, device=self.device)
                is_s = (u >= 0.25) & (u < 0.70)
                is_m = u >= 0.70
                if bool(is_s.any()):
                    si = is_s.nonzero(as_tuple=False).flatten()
                    ax = torch.randint(0, 3, (si.numel(),), device=self.device, generator=self._gen)
                    cmd[si, ax] = raw[si, ax]
                if bool(is_m.any()):
                    cmd[is_m] = raw[is_m]

                g_b = gravity_body_from_quat_wxyz(q_wb_wxyz[b_ids])
                cur_r = torch.atan2(-g_b[:, 1], (-g_b[:, 2]).clamp(min=0.1))
                cur_p = torch.atan2(g_b[:, 0], (-g_b[:, 2]).clamp(min=0.1))
                lo_p = (-max_tilt - cur_r) / hold_s.clamp(min=0.1)
                hi_p = (max_tilt - cur_r) / hold_s.clamp(min=0.1)
                lo_q = (-max_tilt - cur_p) / hold_s.clamp(min=0.1)
                hi_q = (max_tilt - cur_p) / hold_s.clamp(min=0.1)
                cmd[:, 0] = torch.clamp(cmd[:, 0], min=lo_p, max=hi_p).clamp(-max_rad, max_rad)
                cmd[:, 1] = torch.clamp(cmd[:, 1], min=lo_q, max=hi_q).clamp(-max_rad, max_rad)
                self.bench_omega_ref[b_ids] = cmd
