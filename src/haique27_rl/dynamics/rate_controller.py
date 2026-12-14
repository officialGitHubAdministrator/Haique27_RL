"""500 Hz Flight Controller layer: 4D CTBR delay queue, body-rate PID, FLU 4-motor X-mixer, nonlinear powertrain & disturbances."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from haique27_rl.utils.math_utils import rot_matrix_from_quat_wxyz

from haique27_rl.envs.config import ACTION_DIM, DEG2RAD, HierarchicalConfig


@dataclass
class FCSubstepWrench:
    force_world: torch.Tensor
    torque_world: torch.Tensor
    torque_body: torch.Tensor
    motor_thrusts: torch.Tensor
    motor_saturated: torch.Tensor


class HierarchicalFlightController:
    """Bottom execution & safety layer (500 Hz): CTBR delay -> Rate PID -> FLU 4-motor mixer -> Nonlinear lag."""

    def __init__(self, cfg: HierarchicalConfig, num_envs: int, device: torch.device | str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)

        pt = cfg.powertrain
        fc = cfg.fc
        self.dt_phys = cfg.timing.physics_dt
        self.t_nom = pt.mass_nom * pt.gravity
        self.t_max_nom = 4.0 * pt.motor_f_max
        self.f_min = pt.motor_f_min
        self.f_max = pt.motor_f_max
        self.f_span = self.f_max - self.f_min
        self.exp_nom = pt.thrust_exponent_nom

        self.res_rate_scale = torch.tensor(fc.residual_rate_deg_s, dtype=torch.float32, device=self.device) * DEG2RAD
        self.res_thrust_scale = fc.residual_thrust_frac * self.t_nom
        self.rate_clip = fc.rate_cmd_clip_deg_s * DEG2RAD
        self.t_min_gate = fc.thrust_min_frac * self.t_nom
        self.t_max_gate = fc.thrust_max_frac * self.t_max_nom
        self.d_alpha = min(1.0, self.dt_phys / max(fc.rate_d_tau, 1.0e-5))
        fc_hz = float(fc.action_lpf_cutoff_hz)
        self.action_lpf_alpha = 1.0 - math.exp(-2.0 * math.pi * fc_hz * cfg.policy_dt) if fc_hz > 0.0 else 1.0
        self.action_filt = torch.zeros(num_envs, ACTION_DIM, device=self.device)

        lx, ly, kt = pt.motor_lx, pt.motor_ly, pt.yaw_torque_coeff
        self.B = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0],
                [ly, -ly, ly, -ly],
                [-lx, -lx, lx, lx],
                [kt, -kt, -kt, kt],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.B_inv = torch.linalg.inv(self.B)

        self.rate_kp = torch.tensor(fc.rate_kp, dtype=torch.float32, device=self.device)
        self.rate_ki = torch.tensor(fc.rate_ki, dtype=torch.float32, device=self.device)
        self.rate_kd = torch.tensor(fc.rate_kd, dtype=torch.float32, device=self.device)
        self.rate_i_limit = torch.tensor(fc.rate_i_limit, dtype=torch.float32, device=self.device)

        # 4D CTBR delay queues: [p_cmd, q_cmd, r_cmd, T_cmd] and normalized action a_t
        q_len = fc.max_delay_steps + 1
        self.ctbr_queue = torch.zeros(num_envs, q_len, 4, device=self.device)
        self.ctbr_queue[:, :, 3] = self.t_nom
        self.act_queue = torch.zeros(num_envs, q_len, ACTION_DIM, device=self.device)
        self.delay_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)

        self.ctbr_issued = torch.zeros(num_envs, 4, device=self.device)
        self.ctbr_exec = torch.zeros(num_envs, 4, device=self.device)
        self.ctbr_exec[:, 3] = self.t_nom
        self.action_issued = torch.zeros(num_envs, ACTION_DIM, device=self.device)
        self.action_exec = torch.zeros(num_envs, ACTION_DIM, device=self.device)

        # 500 Hz PID & nonlinear motor throttle state u_act in [0, 1]
        self.rate_integral = torch.zeros(num_envs, 3, device=self.device)
        self.prev_omega_meas = torch.zeros(num_envs, 3, device=self.device)
        self.rate_d_filt = torch.zeros(num_envs, 3, device=self.device)
        self.pid_has_prev = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        hover_u = ((self.t_nom / 4.0 - self.f_min) / self.f_span) ** (1.0 / self.exp_nom)
        self._hover_u = float(hover_u)
        self.motor_u = torch.full((num_envs, 4), self._hover_u, dtype=torch.float32, device=self.device)

        # Per-episode DR powertrain & aerodynamic parameters
        self.thrust_coeff = torch.ones(num_envs, device=self.device)
        self.motor_asym = torch.ones(num_envs, 4, device=self.device)
        self.battery_sag_rate = torch.zeros(num_envs, device=self.device)
        self.battery_scale = torch.ones(num_envs, device=self.device)
        self.thrust_exp = torch.full((num_envs,), self.exp_nom, device=self.device)
        self.motor_tau = torch.full((num_envs,), pt.motor_tau_nom, device=self.device)
        self.motor_alpha = torch.full(
            (num_envs,), 1.0 - float(torch.exp(torch.tensor(-self.dt_phys / pt.motor_tau_nom))), device=self.device
        )
        self.com_offset = torch.zeros(num_envs, 3, device=self.device)
        self.aero_scale = torch.ones(num_envs, device=self.device)

        self._env_arange = torch.arange(num_envs, device=self.device)

    def reset_idx(
        self,
        env_ids: torch.Tensor,
        *,
        thrust_coeff: torch.Tensor | None = None,
        motor_asym: torch.Tensor | None = None,
        battery_sag_rate: torch.Tensor | None = None,
        thrust_exp: torch.Tensor | None = None,
        motor_tau: torch.Tensor | None = None,
        com_offset: torch.Tensor | None = None,
        aero_scale: torch.Tensor | None = None,
        delay_steps: torch.Tensor | None = None,
    ) -> None:
        if env_ids.numel() == 0:
            return
        self.ctbr_queue[env_ids] = 0.0
        self.ctbr_queue[env_ids, :, 3] = self.t_nom
        self.act_queue[env_ids] = 0.0
        self.action_filt[env_ids] = 0.0
        self.ctbr_issued[env_ids] = 0.0
        self.ctbr_issued[env_ids, 3] = self.t_nom
        self.ctbr_exec[env_ids] = 0.0
        self.ctbr_exec[env_ids, 3] = self.t_nom
        self.action_issued[env_ids] = 0.0
        self.action_exec[env_ids] = 0.0

        self.rate_integral[env_ids] = 0.0
        self.prev_omega_meas[env_ids] = 0.0
        self.rate_d_filt[env_ids] = 0.0
        self.pid_has_prev[env_ids] = False
        self.motor_u[env_ids] = self._hover_u

        self.thrust_coeff[env_ids] = 1.0 if thrust_coeff is None else thrust_coeff
        self.motor_asym[env_ids] = 1.0 if motor_asym is None else motor_asym
        self.battery_sag_rate[env_ids] = 0.0 if battery_sag_rate is None else battery_sag_rate
        self.battery_scale[env_ids] = 1.0
        self.thrust_exp[env_ids] = self.exp_nom if thrust_exp is None else thrust_exp
        tau_val = (
            torch.full((env_ids.numel(),), self.cfg.powertrain.motor_tau_nom, device=self.device)
            if motor_tau is None
            else motor_tau.clamp(min=1.0e-3)
        )
        self.motor_tau[env_ids] = tau_val
        self.motor_alpha[env_ids] = 1.0 - torch.exp(-self.dt_phys / tau_val)
        self.com_offset[env_ids] = 0.0 if com_offset is None else com_offset
        self.aero_scale[env_ids] = 1.0 if aero_scale is None else aero_scale
        self.delay_steps[env_ids] = (
            0
            if delay_steps is None
            else delay_steps.to(dtype=torch.long).clamp(0, self.cfg.fc.max_delay_steps)
        )

    def push_ctbr_command(
        self,
        *,
        omega_ref: torch.Tensor,
        thrust_ref: torch.Tensor,
        action_clipped: torch.Tensor,
        is_bench: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose bounded CTBR setpoint from outer loop + in-loop LPF RL residual, advance delay queue."""
        a_raw = torch.clamp(action_clipped, -1.0, 1.0)
        if self.action_lpf_alpha < 1.0:
            self.action_filt.copy_(self.action_filt + self.action_lpf_alpha * (a_raw - self.action_filt))
            a = self.action_filt
        else:
            a = a_raw
        omega_cmd = torch.clamp(omega_ref + self.res_rate_scale * a[:, 0:3], -self.rate_clip, self.rate_clip)
        # In bench mode, keep thrust channel governed by thrust_ref (shared altitude hold); in flight mode RL adds a[:,3]
        t_delta = torch.where(is_bench, torch.zeros_like(thrust_ref), self.res_thrust_scale * a[:, 3])
        t_cmd = torch.clamp(thrust_ref + t_delta, self.t_min_gate, self.t_max_gate)
        ctbr = torch.cat([omega_cmd, t_cmd.unsqueeze(-1)], dim=-1)

        self.action_issued.copy_(a)
        self.ctbr_issued.copy_(ctbr)

        self.ctbr_queue.copy_(torch.roll(self.ctbr_queue, shifts=1, dims=1))
        self.ctbr_queue[:, 0, :].copy_(ctbr)
        self.act_queue.copy_(torch.roll(self.act_queue, shifts=1, dims=1))
        self.act_queue[:, 0, :].copy_(a)

        self.ctbr_exec.copy_(self.ctbr_queue[self._env_arange, self.delay_steps])
        self.action_exec.copy_(self.act_queue[self._env_arange, self.delay_steps])
        return self.ctbr_exec, self.action_exec

    def step_substep(
        self,
        *,
        q_wb_wxyz: torch.Tensor,
        vel_body_true: torch.Tensor,
        omega_true: torch.Tensor,
        omega_meas: torch.Tensor,
        ext_force_world: torch.Tensor,
        ext_torque_body: torch.Tensor,
        bench_thrust_override: torch.Tensor | None = None,
        is_bench: torch.Tensor | None = None,
    ) -> FCSubstepWrench:
        """Run one 500 Hz flight-controller + nonlinear motor + aerodynamic physics substep."""
        pt = self.cfg.powertrain
        R_wb = rot_matrix_from_quat_wxyz(q_wb_wxyz)

        omega_cmd = self.ctbr_exec[:, 0:3]
        thrust_cmd = self.ctbr_exec[:, 3]
        if bench_thrust_override is not None and is_bench is not None and bool(is_bench.any()):
            thrust_cmd = torch.where(is_bench, bench_thrust_override, thrust_cmd)

        # 1. 500 Hz body-rate PID on current gyro measurement
        err = omega_cmd - omega_meas
        raw_deriv = torch.where(
            self.pid_has_prev.unsqueeze(-1),
            -(omega_meas - self.prev_omega_meas) / self.dt_phys,
            torch.zeros_like(omega_meas),
        )
        self.prev_omega_meas.copy_(omega_meas)
        self.pid_has_prev.fill_(True)
        self.rate_d_filt.copy_(self.rate_d_filt + self.d_alpha * (raw_deriv - self.rate_d_filt))

        i_cand = torch.clamp(
            self.rate_integral + self.rate_ki * err * self.dt_phys,
            -self.rate_i_limit,
            self.rate_i_limit,
        )
        torque_cmd = self.rate_kp * err + i_cand + self.rate_kd * self.rate_d_filt

        # 2. FLU 4-motor X-mixer + single-motor saturation
        wrench_cmd = torch.cat([thrust_cmd.unsqueeze(-1), torque_cmd], dim=-1)
        f_cmd_raw = torch.matmul(wrench_cmd, self.B_inv.T)
        f_cmd_sat = torch.clamp(f_cmd_raw, min=self.f_min, max=self.f_max)
        saturated = ((f_cmd_raw < self.f_min) | (f_cmd_raw > self.f_max)).any(dim=-1)
        self.rate_integral.copy_(torch.where(saturated.unsqueeze(-1), self.rate_integral, i_cand))

        # 3. Nonlinear inverse nominal throttle mapping -> 1st-order ESC/motor lag -> actual nonlinear thrust
        #    Includes slow in-flight battery voltage sag + per-motor individual efficiency asymmetry
        self.battery_scale.copy_((self.battery_scale - self.battery_sag_rate * self.dt_phys).clamp(min=0.75))
        u_cmd = torch.clamp((f_cmd_sat - self.f_min) / self.f_span, 0.0, 1.0).pow(1.0 / self.exp_nom)
        self.motor_u.copy_(self.motor_u + self.motor_alpha.unsqueeze(-1) * (u_cmd - self.motor_u))
        f_eff = (
            (self.f_min + self.f_span * self.motor_u.clamp(0.0, 1.0).pow(self.thrust_exp.unsqueeze(-1)))
            * (self.thrust_coeff * self.battery_scale).unsqueeze(-1)
            * self.motor_asym
        )
        wrench_act = torch.matmul(f_eff, self.B.T)
        thrust_act = wrench_act[:, 0]
        torque_motors = wrench_act[:, 1:4]

        # 4. Aerodynamic drag + blade-flapping + rotational damping (scaled by DR aero_scale)
        a_sc = self.aero_scale.unsqueeze(-1)
        speed = torch.linalg.norm(vel_body_true, dim=-1, keepdim=True)
        drag_body = -a_sc * (pt.drag_linear + pt.drag_quadratic * speed) * vel_body_true
        force_body = drag_body.clone()
        force_body[:, 2] = force_body[:, 2] + thrust_act

        t_ratio = thrust_act / max(self.t_nom, 1.0e-5)
        tau_aero = a_sc * torch.stack(
            [
                pt.flap_torque_coeff * vel_body_true[:, 1] * t_ratio - pt.rot_damping_xy * omega_true[:, 0],
                -pt.flap_torque_coeff * vel_body_true[:, 0] * t_ratio - pt.rot_damping_xy * omega_true[:, 1],
                -pt.rot_damping_z * omega_true[:, 2]
                + pt.cross_aero_coeff * (vel_body_true[:, 0] * omega_true[:, 1] - vel_body_true[:, 1] * omega_true[:, 0]),
            ],
            dim=-1,
        )

        # 5. CoM offset torque: (-r_cg) x [0, 0, T_act]
        tau_com = torch.stack(
            [
                -self.com_offset[:, 1] * thrust_act,
                self.com_offset[:, 0] * thrust_act,
                torch.zeros_like(thrust_act),
            ],
            dim=-1,
        )

        torque_body = torque_motors + tau_aero + tau_com + ext_torque_body
        force_world = torch.einsum("nij,nj->ni", R_wb, force_body) + ext_force_world
        torque_world = torch.einsum("nij,nj->ni", R_wb, torque_body)

        return FCSubstepWrench(
            force_world=force_world,
            torque_world=torque_world,
            torque_body=torque_body,
            motor_thrusts=f_eff,
            motor_saturated=saturated,
        )
