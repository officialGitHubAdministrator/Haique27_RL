"""Quadrotor 4-DoF CTBR Quadrotor DirectRLEnv for Isaac Lab 3.0.0.

Implements a 50 Hz RL / 200 Hz inner-loop physics environment with:
- Strictly SE(2) world-yaw-invariant 72D (4 x 18D) FLU policy observation stack
- 96D noise-free FLU privileged critic observation
- 200 Hz action delay queue (20-45 ms in DR/full; 0 ms in baseline)
- 200 Hz PX4-representative inner rate PID, 4-motor X-frame mixer with [0, 23.16 * gain]
  saturation, first-order motor lag, ground effect, body drag, and OU turbulent wind
- Full Sim2Real domain randomization with linear curriculum ramp (dr_ramp_steps)
- Zero privileged mass leaks into thrust and zero hidden 1/cos(tilt) compensation
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import torch

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn

from quadrotor_rl.dynamics import (
    AerodynamicsCfg,
    AerodynamicsModel,
    PropulsionCfg,
    PropulsionModel,
    QuadrotorMixer,
    QuadrotorMixerCfg,
    RateController,
    RateControllerCfg,
    TAU_HOVER_NOMINAL,
    action_to_ctbr,
    ctbr_to_raw_action,
)
from quadrotor_rl.envs.quadrotor_env_cfg import (
    CRITIC_OBS_DIM,
    QuadrotorEnvCfg,
    MAX_ACTION_DELAY_STEPS,
    OBS_FRAME_DIM,
    OBS_HISTORY_LEN,
    POLICY_OBS_DIM,
)
from quadrotor_rl.utils.math_utils import (
    projected_gravity_from_quat_xyzw,
    quat_apply_inverse_xyzw,
    quat_apply_xyzw,
    quat_from_euler_xyz_xyzw,
    wrap_angle_pi,
    yaw_error_cos_sin,
    yaw_from_quat_xyzw,
)


class QuadrotorEnv(DirectRLEnv):
    """Isaac Lab 3.0 DirectRLEnv for Quadrotor 7-inch quadrotor 4-DoF CTBR tracking."""

    cfg: QuadrotorEnvCfg

    def __init__(self, cfg: QuadrotorEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        super().__init__(cfg, render_mode, **kwargs)

        self.drone: Articulation = self.scene["drone"]
        body_ids, body_names = self.drone.find_bodies("base_link")
        if len(body_ids) != 1:
            raise RuntimeError(f"Expected single 'base_link' body in URDF, found {body_names} ({body_ids}).")
        self._body_ids: list[int] = list(body_ids)
        self._body_id: int = int(body_ids[0])

        # Read nominal inertial properties dynamically from the spawned URDF (supports URDF swaps)
        body_mass_0 = self.drone.data.body_mass.torch[0].clone()
        self._nominal_total_mass_kg: float = float(body_mass_0.sum().item())
        self._base_mass_kg: float = float(self._nominal_total_mass_kg - float(body_mass_0[self._body_id].item()))
        self._nominal_base_link_inertia: torch.Tensor = (
            self.drone.data.body_inertia.torch[0, self._body_id].clone().to(device=self.device, dtype=torch.float32)
        )
        self._nominal_com_b: torch.Tensor = (
            self.drone.data.body_com_pose_b.torch[0, self._body_id, :3]
            .clone()
            .to(device=self.device, dtype=torch.float32)
        )

        # M1 pure-PyTorch dynamics stack
        self.propulsion = PropulsionModel(
            PropulsionCfg(thrust_mapping=self.cfg.thrust_mapping),
            num_envs=self.num_envs,
            device=self.device,
        )
        self.mixer = QuadrotorMixer(QuadrotorMixerCfg(), device=self.device)
        self.rate_controller = RateController(
            RateControllerCfg(
                kp=self.cfg.rate_kp,
                ki=self.cfg.rate_ki,
                kd=self.cfg.rate_kd,
                cmd_tau=self.cfg.rate_cmd_tau,
            ),
            num_envs=self.num_envs,
            device=self.device,
        )
        self.aero = AerodynamicsModel(
            AerodynamicsCfg(
                enable_ground_effect=self.cfg.enable_ground_effect,
                enable_wind=self.cfg.enable_wind,
                wind_theta=self.cfg.wind_theta,
                wind_sigma=self.cfg.wind_sigma_range[1],
            ),
            num_envs=self.num_envs,
            device=self.device,
        )

        # Public per-environment DR parameter buffers
        self._env_arange = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.mass_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.inertia_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.thrust_gain = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.com_offset = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.motor_tau = torch.full((self.num_envs,), 0.030, dtype=torch.float32, device=self.device)
        self.rate_gain_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.drag_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.wind_sigma = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.action_delay_steps = torch.full(
            (self.num_envs,),
            int(self.cfg.baseline_action_delay_steps),
            dtype=torch.long,
            device=self.device,
        )

        # 200 Hz action delay ring buffer: (num_envs, 10, 4) storing physical FLU CTBR commands
        self._nominal_hover_ctbr = torch.tensor(
            [0.0, 0.0, 0.0, TAU_HOVER_NOMINAL], dtype=torch.float32, device=self.device
        )
        self._nominal_hover_raw = self.ctbr_to_raw_action(self._nominal_hover_ctbr)
        self._action_delay_buffer = (
            self._nominal_hover_ctbr.view(1, 1, 4)
            .expand(self.num_envs, MAX_ACTION_DELAY_STEPS + 1, 4)
            .clone()
        )
        self._raw_action = self._nominal_hover_raw.unsqueeze(0).expand(self.num_envs, 4).clone()
        self._prev_raw_action = self._raw_action.clone()
        self._prev2_raw_action = self._raw_action.clone()
        self._cmd_ctbr = self._nominal_hover_ctbr.unsqueeze(0).expand(self.num_envs, 4).clone()
        self._last_ctbr = self._cmd_ctbr.clone()

        # 4-frame observation history stacks: oldest-to-newest [t-3, t-2, t-1, t]
        self._obs_history_policy = torch.zeros(
            (self.num_envs, OBS_HISTORY_LEN, OBS_FRAME_DIM), dtype=torch.float32, device=self.device
        )
        self._obs_history_clean = torch.zeros(
            (self.num_envs, OBS_HISTORY_LEN, OBS_FRAME_DIM), dtype=torch.float32, device=self.device
        )
        self._just_reset = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._pending_history_shift: bool = False
        self._final_obs_just_captured: bool = False

        # Public 4-DoF target state buffers (world ENU)
        self.target_pos_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.target_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.target_vel_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._is_moving_target = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._manual_target_override = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._next_switch_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Analytical 3D Lissajous / helical moving-target parameters (local ENU)
        self._traj_center = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._traj_amp = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._traj_omega = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._traj_phase = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._traj_yaw_tangent = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._traj_yaw0 = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._traj_omega_psi = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Termination diagnostics & episode metric accumulators
        self._term_ground = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._term_arena = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._term_flip = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._term_nonfinite = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_pos_err = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._last_yaw_err_deg = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self._episode_sums: dict[str, torch.Tensor] = {
            key: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            for key in (
                "alive",
                "pos_coarse",
                "pos_fine",
                "yaw",
                "vel_track",
                "attitude_level",
                "tilt_soft",
                "action_smooth",
                "action_jerk",
                "action_mag",
                "action_rail",
                "thrust_dev",
                "rate_reg",
                "crash",
                "pos_error_m",
                "yaw_error_deg",
            )
        }

        # Precompute angular thresholds in radians
        self._max_tilt_rad: float = math.radians(self.cfg.max_tilt_deg)
        self._soft_tilt_rad: float = math.radians(self.cfg.soft_tilt_deg)

    # ------------------------------------------------------------------
    # Gym Space Override
    # ------------------------------------------------------------------

    def _configure_gym_env_spaces(self) -> None:
        super()._configure_gym_env_spaces()
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)

    # ------------------------------------------------------------------
    # Public Properties & Control Helpers
    # ------------------------------------------------------------------

    @property
    def dr_scale(self) -> float:
        """Current domain randomization curriculum scale in [0.0, 1.0]."""
        if not self.cfg.enable_domain_randomization:
            return 0.0
        if self.cfg.dr_ramp_steps <= 0:
            return 1.0
        frac = min(1.0, float(self.common_step_counter) / float(self.cfg.dr_ramp_steps))
        val = self.cfg.dr_scale_min + (1.0 - self.cfg.dr_scale_min) * frac
        return float(max(0.0, min(1.0, val)))

    @property
    def motor_thrusts(self) -> torch.Tensor:
        """Current actual per-motor thrusts of shape (num_envs, 4) in Newtons."""
        return self.propulsion.motor_thrusts

    @property
    def term_ground_contact(self) -> torch.Tensor:
        """Boolean mask (num_envs,) of ground-contact terminations from the most recent step."""
        return self._term_ground

    @property
    def term_arena_exit(self) -> torch.Tensor:
        """Boolean mask (num_envs,) of arena-exit terminations from the most recent step."""
        return self._term_arena

    @property
    def term_flip(self) -> torch.Tensor:
        """Boolean mask (num_envs,) of flip (> max_tilt_deg) terminations from the most recent step."""
        return self._term_flip

    @property
    def term_nonfinite(self) -> torch.Tensor:
        """Boolean mask (num_envs,) of non-finite state terminations from the most recent step."""
        return self._term_nonfinite

    def get_motor_thrusts(self) -> torch.Tensor:
        """Return a cloned (num_envs, 4) tensor of actual per-motor thrusts in Newtons."""
        return self.propulsion.motor_thrusts.clone()

    def raw_action_to_ctbr(self, raw_action: torch.Tensor) -> torch.Tensor:
        """Convert raw policy action in [-1, 1]^4 to physical FLU CTBR [wx, wy, wz, thrust_0_1]."""
        return action_to_ctbr(
            raw_action,
            max_rate=self.cfg.max_rate,
            thrust_mapping=self.cfg.thrust_mapping,
        )

    def ctbr_to_raw_action(self, ctbr: torch.Tensor) -> torch.Tensor:
        """Convert physical FLU CTBR [wx, wy, wz, thrust_0_1] to raw [-1, 1]^4 action."""
        return ctbr_to_raw_action(
            ctbr,
            max_rate=self.cfg.max_rate,
            thrust_mapping=self.cfg.thrust_mapping,
        )

    def step_ctbr(self, ctbr: torch.Tensor) -> VecEnvStepReturn:
        """Step the environment using physical FLU CTBR commands [wx, wy, wz, thrust_0_1]."""
        raw = self.ctbr_to_raw_action(ctbr.to(device=self.device, dtype=torch.float32))
        return self.step(raw)

    def _resolve_env_ids(self, env_ids: Sequence[int] | torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return self._env_arange
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        return torch.tensor(list(env_ids), dtype=torch.long, device=self.device)

    def set_target_poses(
        self,
        pos_w: torch.Tensor,
        yaw: torch.Tensor,
        vel_w: torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Programmatically override 4-DoF world-ENU targets for selected environments."""
        ids = self._resolve_env_ids(env_ids)
        self.target_pos_w[ids] = pos_w.to(device=self.device, dtype=torch.float32)
        self.target_yaw[ids] = wrap_angle_pi(yaw.to(device=self.device, dtype=torch.float32).reshape(-1))
        if vel_w is not None:
            self.target_vel_w[ids] = vel_w.to(device=self.device, dtype=torch.float32)
        else:
            self.target_vel_w[ids] = 0.0
        self._manual_target_override[ids] = True

    def set_domain_params(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        mass_scale: torch.Tensor | None = None,
        inertia_scale: torch.Tensor | None = None,
        thrust_gain: torch.Tensor | None = None,
        com_offset: torch.Tensor | None = None,
        motor_tau: torch.Tensor | None = None,
        rate_gain_scale: torch.Tensor | None = None,
        drag_scale: torch.Tensor | None = None,
        wind_sigma: torch.Tensor | None = None,
        action_delay_steps: torch.Tensor | None = None,
    ) -> None:
        """Update per-environment domain parameters and sync PhysX & dynamics modules."""
        ids = self._resolve_env_ids(env_ids)
        n = len(ids)
        if n == 0:
            return

        physx_dirty = False

        if mass_scale is not None:
            ms = mass_scale.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.mass_scale[ids] = ms
            target_total = self._nominal_total_mass_kg * ms
            base_link_mass = torch.clamp(target_total - self._base_mass_kg, min=0.01).unsqueeze(-1)
            self.drone.set_masses_index(masses=base_link_mass, body_ids=self._body_ids, env_ids=ids)
            physx_dirty = True

        if inertia_scale is not None:
            isc = inertia_scale.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.inertia_scale[ids] = isc
            scaled_inertia = (self._nominal_base_link_inertia.unsqueeze(0) * isc.unsqueeze(-1)).unsqueeze(1)
            self.drone.set_inertias_index(inertias=scaled_inertia, body_ids=self._body_ids, env_ids=ids)
            physx_dirty = True

        if com_offset is not None:
            co = com_offset.to(device=self.device, dtype=torch.float32)
            if co.ndim == 1:
                co = co.unsqueeze(0).expand(n, -1)
            if co.shape[-1] == 2:
                co = torch.cat([co, torch.zeros((n, 1), dtype=torch.float32, device=self.device)], dim=-1)
            self.com_offset[ids] = co
            coms = torch.zeros((n, 1, 7), dtype=torch.float32, device=self.device)
            coms[:, 0, :3] = self._nominal_com_b.unsqueeze(0) + co
            coms[:, 0, 6] = 1.0  # XYZW identity orientation
            self.drone.set_coms_index(coms=coms, body_ids=self._body_ids, env_ids=ids)
            physx_dirty = True

        if physx_dirty:
            self._flush_physx_inertial_properties()

        if thrust_gain is not None:
            tg = thrust_gain.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.thrust_gain[ids] = tg
            self.propulsion.set_domain_params(env_ids=ids, thrust_gain=tg)

        if motor_tau is not None:
            mt = motor_tau.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.motor_tau[ids] = mt
            self.propulsion.set_domain_params(env_ids=ids, motor_tau=mt)

        if rate_gain_scale is not None:
            rg = rate_gain_scale.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.rate_gain_scale[ids] = rg
            self.rate_controller.set_domain_params(env_ids=ids, rate_gain_scale=rg)

        if drag_scale is not None:
            ds = drag_scale.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.drag_scale[ids] = ds
            self.aero.set_domain_params(env_ids=ids, drag_scale=ds)

        if wind_sigma is not None:
            ws = wind_sigma.to(device=self.device, dtype=torch.float32).reshape(-1)
            self.wind_sigma[ids] = ws
            self.aero.set_domain_params(env_ids=ids, wind_sigma=ws)
            # Clear stale stochastic wind when explicitly overridden via set_domain_params
            self.aero.reset(env_ids=ids, sample_stationary=False)

        if action_delay_steps is not None:
            ad = torch.clamp(
                action_delay_steps.to(device=self.device, dtype=torch.long).reshape(-1),
                min=0,
                max=MAX_ACTION_DELAY_STEPS,
            )
            self.action_delay_steps[ids] = ad

    def _flush_physx_inertial_properties(self) -> None:
        """Commit dirty mass/inertia/CoM writes to the PhysX GPU articulation cache without advancing state."""
        self.scene.write_data_to_sim()
        try:
            import omni.physx

            saved_pose = self.drone.data.root_link_pose_w.torch.clone()
            saved_vel = self.drone.data.root_link_vel_w.torch.clone()
            physx_sim = omni.physx.get_physx_simulation_interface()
            physx_sim.simulate(1e-6, 0.0)
            physx_sim.fetch_results()
            self.drone.write_root_link_pose_to_sim_index(root_pose=saved_pose, env_ids=self._env_arange)
            self.drone.write_root_velocity_to_sim_index(root_velocity=saved_vel, env_ids=self._env_arange)
            self.scene.write_data_to_sim()
            self.sim.forward()
        except Exception:
            pass

    def compute_observations(self) -> VecEnvObs:
        """Publicly recompute observations (current frame + critic) without shifting history."""
        self.obs_buf = self._compute_observations()
        return self.obs_buf

    def get_observations(self) -> VecEnvObs:
        """Public alias to recompute and return the current observation dictionary."""
        return self.compute_observations()

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        """Public partial reset of a subset of environments without disturbing unreset histories."""
        ids = self._resolve_env_ids(env_ids)
        if len(ids) == 0:
            return
        self._reset_idx(ids)
        # Immediately refresh only reset env_ids in history and obs_buf
        frame_clean, frame_policy, critic_obs = self._build_current_frames_and_critic(env_ids=ids)
        self._obs_history_clean[ids] = frame_clean.unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
        self._obs_history_policy[ids] = frame_policy.unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
        self._just_reset[ids] = False
        if isinstance(getattr(self, "obs_buf", None), dict):
            self.obs_buf["policy"][ids] = self._obs_history_policy[ids].reshape(len(ids), POLICY_OBS_DIM)
            self.obs_buf["critic"][ids] = critic_obs

    # ------------------------------------------------------------------
    # DirectRLEnv Core Hooks
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        clipped = torch.clamp(actions.to(device=self.device, dtype=torch.float32), min=-1.0, max=1.0)
        self._prev2_raw_action.copy_(self._prev_raw_action)
        self._prev_raw_action.copy_(self._raw_action)
        self._raw_action.copy_(clipped)
        # Map raw action -> physical FLU CTBR (strictly independent of mass and tilt)
        self._cmd_ctbr = self.raw_action_to_ctbr(clipped)
        self._last_ctbr.copy_(self._cmd_ctbr)
        self._pending_history_shift = True

    def _apply_action(self) -> None:
        # 1. Shift 200 Hz CTBR delay queue and read per-env delayed command
        self._action_delay_buffer[:, 1:, :] = self._action_delay_buffer[:, :-1, :].clone()
        self._action_delay_buffer[:, 0, :] = self._cmd_ctbr
        delayed_ctbr = self._action_delay_buffer[self._env_arange, self.action_delay_steps]

        omega_cmd_flu = delayed_ctbr[:, :3]
        thrust_cmd = delayed_ctbr[:, 3]

        # 2. Read body-frame FLU state from Isaac Lab 3.0 ProxyArray (.torch)
        pos_w = self.drone.data.root_link_pos_w.torch
        quat_xyzw = self.drone.data.root_link_quat_w.torch
        lin_vel_b = self.drone.data.root_link_lin_vel_b.torch
        ang_vel_b = self.drone.data.root_link_ang_vel_b.torch

        # 3. Inner 200 Hz PX4 rate PID -> 4-motor X-frame mixer -> saturation & first-order motor lag
        f_collective_n = self.propulsion.collective_thrust_to_newtons(thrust_cmd)
        tau_req = self.rate_controller.step(omega_cmd_flu, ang_vel_b, dt=self.physics_dt)

        f_motors_raw = self.mixer.allocate(f_collective_n, tau_req)
        f_motors_clamped = self.propulsion.clamp_motor_thrusts(f_motors_raw)
        _, tau_achieved_clamped = self.mixer.forces_to_wrench(f_motors_clamped)
        self.rate_controller.apply_anti_windup(tau_achieved_clamped)

        f_motors_actual = self.propulsion.compute_motor_dynamics(f_motors_raw, dt=self.physics_dt)
        f_thrust_actual, tau_actual = self.mixer.forces_to_wrench(f_motors_actual)

        # 4. Aerodynamics: Cheeseman-Bennett ground effect, FLU body drag, and OU turbulent wind
        local_z = pos_w[:, 2] - self.scene.env_origins[:, 2]
        ge_factor = self.aero.compute_ground_effect_factor(local_z)
        f_thrust_ge = f_thrust_actual * ge_factor
        drag_b = self.aero.compute_body_drag(lin_vel_b)
        wind_w = self.aero.step_wind(dt=self.physics_dt)
        wind_b = quat_apply_inverse_xyzw(quat_xyzw, wind_w)

        # 5. Apply combined FLU wrench on base_link at airframe origin (-com_offset relative to CoM).
        #    Thrust & body drag induce physical CoM-offset torque; wind acts purely at CoM, so we
        #    cancel the (-com_offset) x wind_b lever torque.
        forces_b = torch.stack(
            [
                drag_b[:, 0] + wind_b[:, 0],
                drag_b[:, 1] + wind_b[:, 1],
                f_thrust_ge + drag_b[:, 2] + wind_b[:, 2],
            ],
            dim=-1,
        )
        torques_b = tau_actual - torch.cross(-self.com_offset, wind_b, dim=-1)

        self.drone.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces_b.unsqueeze(1),
            torques=torques_b.unsqueeze(1),
            positions=-self.com_offset.unsqueeze(1),
            body_ids=self._body_ids,
            is_global=False,
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Advance procedural moving targets and static mid-episode waypoint switches once per RL step
        self._update_targets()

        pos_w = self.drone.data.root_link_pos_w.torch
        quat_xyzw = self.drone.data.root_link_quat_w.torch
        local_pos = pos_w - self.scene.env_origins

        # Non-finite safety guard
        nonfinite = ~(torch.isfinite(local_pos).all(dim=-1) & torch.isfinite(quat_xyzw).all(dim=-1))

        # Ground contact: local z < min_height (0.15 m)
        ground_contact = local_pos[:, 2] < self.cfg.min_height

        # Arena exit: horizontal radius > arena_radius (12 m) or ceiling > arena_z_max (8 m)
        horiz_dist = torch.linalg.norm(local_pos[:, :2], dim=-1)
        arena_exit = (horiz_dist > self.cfg.arena_radius) | (local_pos[:, 2] > self.cfg.arena_z_max)

        # Flip termination: tilt > max_tilt_deg (85 deg)
        # For unit XYZW quat, body +Z dot world +Z = 1 - 2*(qx^2 + qy^2) = -projected_gravity_b[:, 2]
        g_b = projected_gravity_from_quat_xyzw(quat_xyzw)
        cos_tilt = torch.clamp(-g_b[:, 2], min=-1.0, max=1.0)
        tilt_rad = torch.acos(cos_tilt)
        flipped = tilt_rad > self._max_tilt_rad

        self._term_ground = ground_contact
        self._term_arena = arena_exit
        self._term_flip = flipped
        self._term_nonfinite = nonfinite
        self.extras["termination_causes"] = {
            "ground_contact": ground_contact,
            "arena_exit": arena_exit,
            "flip": flipped,
            "nonfinite": nonfinite,
        }

        terminated = nonfinite | ground_contact | arena_exit | flipped
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    def _get_rewards(self) -> torch.Tensor:
        pos_w = self.drone.data.root_link_pos_w.torch
        quat_xyzw = self.drone.data.root_link_quat_w.torch
        lin_vel_w = self.drone.data.root_link_lin_vel_w.torch
        ang_vel_b = self.drone.data.root_link_ang_vel_b.torch

        # Position error (m): L1 coarse pull at far range + C^2 smooth Gaussian near origin (no L1 cusp chattering)
        pos_err = torch.linalg.norm(self.target_pos_w - pos_w, dim=-1)
        pos_coarse = torch.exp(-pos_err / self.cfg.rew_pos_coarse_sigma)
        pos_fine = torch.exp(-(pos_err * pos_err) / (self.cfg.rew_pos_fine_sigma * self.cfg.rew_pos_fine_sigma))

        # C^inf smooth dual-regime yaw error shaping (vanishing slope at 0 deg, zero chattering)
        drone_yaw = yaw_from_quat_xyzw(quat_xyzw)
        dpsi = wrap_angle_pi(self.target_yaw - drone_yaw)
        abs_dpsi = torch.abs(dpsi)
        yaw_term = 0.5 * (0.5 * (1.0 + torch.cos(dpsi))) + 0.5 * torch.exp(-(dpsi * dpsi) / 0.25)

        # C^2 smooth proximity-gated velocity tracking (matches moving target vel & damps static hover cleanly)
        vel_err = torch.linalg.norm(lin_vel_w - self.target_vel_w, dim=-1)
        vel_track = torch.exp(-(pos_err * pos_err) / 1.0) * torch.exp(-(vel_err * vel_err) / 0.64)

        # Soft tilt penalty above soft_tilt_deg (45 deg)
        g_b = projected_gravity_from_quat_xyzw(quat_xyzw)
        cos_tilt = torch.clamp(-g_b[:, 2], min=-1.0, max=1.0)
        tilt_rad = torch.acos(cos_tilt)
        tilt_excess = torch.clamp(tilt_rad - self._soft_tilt_rad, min=0.0)
        tilt_soft = tilt_excess + 2.0 * tilt_excess * tilt_excess

        # Proximity-gated level attitude reward (kills 2 Hz +-15 deg steady-state wobble without blocking far tilt)
        attitude_level = torch.exp(-pos_err / 1.5) * torch.exp(-(tilt_rad * tilt_rad) / 0.08)

        # CAPS-style action smoothness, 2nd-order jerk, rate-command magnitude, uncapped rail hinge,
        # unbiased lower-thrust floor hinge (< 0.05), and decoupled Roll/Pitch vs Yaw body-rate damping
        action_delta = self._raw_action - self._prev_raw_action
        action_delta_weighted = (
            torch.sum(action_delta[:, :3] ** 2, dim=-1)
            + self.cfg.rew_thrust_smooth_mult * (action_delta[:, 3] ** 2)
        )
        action_jerk = self._raw_action - 2.0 * self._prev_raw_action + self._prev2_raw_action
        action_jerk_sq = torch.sum(action_jerk ** 2, dim=-1)
        action_mag_sq = torch.sum(self._raw_action[:, :3] ** 2, dim=-1)
        rail_excess = torch.clamp(torch.abs(self._raw_action[:, :3]) - 0.80, min=0.0)
        action_rail_sq = torch.sum(rail_excess ** 2, dim=-1)
        thrust_low = torch.clamp(1.0 - self._cmd_ctbr[:, 3] / 0.05, min=0.0)
        thrust_floor_sq = thrust_low * thrust_low
        rate_reg = ang_vel_b[:, 0] ** 2 + ang_vel_b[:, 1] ** 2 + self.cfg.rew_yaw_rate_ratio * (ang_vel_b[:, 2] ** 2)

        dt_rl = float(self.step_dt)
        r_alive = torch.full((self.num_envs,), self.cfg.rew_alive * dt_rl, dtype=torch.float32, device=self.device)
        r_pos_coarse = (self.cfg.rew_pos_coarse * dt_rl) * pos_coarse
        r_pos_fine = (self.cfg.rew_pos_fine * dt_rl) * pos_fine
        r_yaw = (self.cfg.rew_yaw * dt_rl) * yaw_term
        r_vel_track = (self.cfg.rew_vel_track * dt_rl) * vel_track
        r_attitude_level = (self.cfg.rew_attitude_level * dt_rl) * attitude_level
        r_tilt_soft = (self.cfg.rew_tilt_soft * dt_rl) * tilt_soft
        r_action_smooth = (self.cfg.rew_action_smooth * dt_rl) * action_delta_weighted
        r_action_jerk = (self.cfg.rew_action_jerk * dt_rl) * action_jerk_sq
        r_action_mag = (self.cfg.rew_action_mag * dt_rl) * action_mag_sq
        r_action_rail = (self.cfg.rew_rail_hinge * dt_rl) * action_rail_sq
        r_thrust_dev = (self.cfg.rew_thrust_dev * dt_rl) * thrust_floor_sq
        r_rate_reg = (self.cfg.rew_rate_reg * dt_rl) * rate_reg
        r_crash = self.cfg.rew_crash * self.reset_terminated.float()

        total_reward = (
            r_alive
            + r_pos_coarse
            + r_pos_fine
            + r_yaw
            + r_vel_track
            + r_attitude_level
            + r_tilt_soft
            + r_action_smooth
            + r_action_jerk
            + r_action_mag
            + r_action_rail
            + r_thrust_dev
            + r_rate_reg
            + r_crash
        )
        total_reward = torch.nan_to_num(total_reward, nan=self.cfg.rew_crash, posinf=1.0, neginf=self.cfg.rew_crash)

        # Accumulate diagnostics
        yaw_err_deg = torch.rad2deg(abs_dpsi)
        self._last_pos_err = pos_err.detach()
        self._last_yaw_err_deg = yaw_err_deg.detach()

        self._episode_sums["alive"] += r_alive
        self._episode_sums["pos_coarse"] += r_pos_coarse
        self._episode_sums["pos_fine"] += r_pos_fine
        self._episode_sums["yaw"] += r_yaw
        self._episode_sums["vel_track"] += r_vel_track
        self._episode_sums["attitude_level"] += r_attitude_level
        self._episode_sums["tilt_soft"] += r_tilt_soft
        self._episode_sums["action_smooth"] += r_action_smooth
        self._episode_sums["action_jerk"] += r_action_jerk
        self._episode_sums["action_mag"] += r_action_mag
        self._episode_sums["action_rail"] += r_action_rail
        self._episode_sums["thrust_dev"] += r_thrust_dev
        self._episode_sums["rate_reg"] += r_rate_reg
        self._episode_sums["crash"] += r_crash
        self._episode_sums["pos_error_m"] += pos_err
        self._episode_sums["yaw_error_deg"] += yaw_err_deg

        return total_reward

    def _reset_envs_from_buffer(self) -> torch.Tensor | None:
        reset_env_ids = super()._reset_envs_from_buffer()
        if self.cfg.compute_final_obs and reset_env_ids is not None and len(reset_env_ids) > 0:
            self._final_obs_just_captured = True
        return reset_env_ids

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        ids = self._resolve_env_ids(env_ids)
        n = len(ids)
        if n == 0:
            return

        # 1. Log completed episode metrics before zeroing buffers
        if self.common_step_counter > 0:
            ep_lens = torch.clamp(self.episode_length_buf[ids].float(), min=1.0)
            log_dict: dict[str, float] = {}
            for key in (
                "alive",
                "pos_coarse",
                "pos_fine",
                "yaw",
                "vel_track",
                "attitude_level",
                "tilt_soft",
                "action_smooth",
                "action_jerk",
                "action_mag",
                "action_rail",
                "thrust_dev",
                "rate_reg",
                "crash",
            ):
                log_dict[f"Episode_Reward/{key}"] = float(self._episode_sums[key][ids].mean().item())
            log_dict["Episode_Termination/timeout"] = float(self.reset_time_outs[ids].float().mean().item())
            log_dict["Episode_Termination/ground_contact"] = float(self._term_ground[ids].float().mean().item())
            log_dict["Episode_Termination/arena_exit"] = float(self._term_arena[ids].float().mean().item())
            log_dict["Episode_Termination/flip"] = float(self._term_flip[ids].float().mean().item())
            log_dict["Metrics/pos_error_m"] = float((self._episode_sums["pos_error_m"][ids] / ep_lens).mean().item())
            log_dict["Metrics/final_pos_error_m"] = float(self._last_pos_err[ids].mean().item())
            log_dict["Metrics/yaw_error_deg"] = float(
                (self._episode_sums["yaw_error_deg"][ids] / ep_lens).mean().item()
            )
            log_dict["Metrics/dr_scale"] = self.dr_scale
            self.extras["log"] = log_dict

        for buf in self._episode_sums.values():
            buf[ids] = 0.0

        # 2. Base DirectRLEnv reset (scene reset + zero episode_length_buf)
        super()._reset_idx(ids)
        self.drone.permanent_wrench_composer.reset(ids)

        # 3. Sample & apply domain randomization parameters (blended by dr_scale)
        self._randomize_domain_params(ids)

        # 4. Sample new 4-DoF target (static waypoint or 3D smooth moving trajectory)
        self._sample_targets(ids)

        # 5. Sample initial drone pose & velocity perturbations relative to initial target
        target_local_0 = self.target_pos_w[ids] - self.scene.env_origins[ids]
        xy_span = torch.where(
            self._is_moving_target[ids],
            torch.full((n,), min(self.cfg.init_xy_range, 0.6), device=self.device),
            torch.full((n,), self.cfg.init_xy_range, device=self.device),
        ).unsqueeze(-1)
        dxy = (torch.rand((n, 2), device=self.device) * 2.0 - 1.0) * xy_span
        dz = (torch.rand((n, 1), device=self.device) * 2.0 - 1.0) * self.cfg.init_z_range

        init_local_pos = target_local_0 + torch.cat([dxy, dz], dim=-1)
        init_local_pos[:, 2] = torch.clamp(init_local_pos[:, 2], min=0.85, max=self.cfg.arena_z_max - 1.0)
        init_pos_w = init_local_pos + self.scene.env_origins[ids]

        tilt_rad = math.radians(self.cfg.init_tilt_deg)
        roll = (torch.rand(n, device=self.device) * 2.0 - 1.0) * tilt_rad
        pitch = (torch.rand(n, device=self.device) * 2.0 - 1.0) * tilt_rad
        yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
        init_quat_xyzw = quat_from_euler_xyz_xyzw(roll, pitch, yaw)

        v_xy_max = self.cfg.init_lin_vel_max
        v_z_max = 0.67 * self.cfg.init_lin_vel_max
        init_lin_vel_w = torch.stack(
            [
                (torch.rand(n, device=self.device) * 2.0 - 1.0) * v_xy_max,
                (torch.rand(n, device=self.device) * 2.0 - 1.0) * v_xy_max,
                (torch.rand(n, device=self.device) * 2.0 - 1.0) * v_z_max,
            ],
            dim=-1,
        )
        w_max = self.cfg.init_ang_vel_max
        init_omega_b = (torch.rand((n, 3), device=self.device) * 2.0 - 1.0) * w_max
        init_ang_vel_w = quat_apply_xyzw(init_quat_xyzw, init_omega_b)

        root_pose = torch.cat([init_pos_w, init_quat_xyzw], dim=-1)
        root_vel = torch.cat([init_lin_vel_w, init_ang_vel_w], dim=-1)
        self.drone.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
        self.drone.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)

        # 6. Reset internal dynamics states (fixed nominal motor hover, zero D-kick, clean delay buffer)
        self.propulsion.reset(env_ids=ids)
        self.rate_controller.reset(env_ids=ids, init_omega_b=init_omega_b)
        self.aero.reset(env_ids=ids, sample_stationary=self.cfg.enable_wind)

        self._action_delay_buffer[ids] = self._nominal_hover_ctbr.view(1, 1, 4)
        self._cmd_ctbr[ids] = self._nominal_hover_ctbr
        self._last_ctbr[ids] = self._nominal_hover_ctbr
        self._raw_action[ids] = self._nominal_hover_raw
        self._prev_raw_action[ids] = self._nominal_hover_raw
        self._prev2_raw_action[ids] = self._nominal_hover_raw
        self._just_reset[ids] = True

        # 7. Flush PhysX kinematics so base_link (body_id=1) orientation is synced before next step/obs
        self.scene.write_data_to_sim()
        self.sim.forward()

    def _get_observations(self) -> VecEnvObs:
        # Handle Call 2 inside step() when compute_final_obs=True already shifted & captured Call 1
        if self._final_obs_just_captured:
            self._final_obs_just_captured = False
            reset_ids = self._just_reset.nonzero(as_tuple=False).squeeze(-1)
            if len(reset_ids) > 0:
                frame_clean, frame_policy, critic_reset = self._build_current_frames_and_critic(env_ids=reset_ids)
                self._obs_history_clean[reset_ids] = frame_clean.unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
                self._obs_history_policy[reset_ids] = frame_policy.unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
                self._just_reset[reset_ids] = False
                if isinstance(getattr(self, "obs_buf", None), dict):
                    pol = self._obs_history_policy.reshape(self.num_envs, POLICY_OBS_DIM).clone()
                    crit = self.obs_buf["critic"].clone()
                    crit[reset_ids] = critic_reset
                    return {"policy": pol, "critic": crit}
            return {
                "policy": self._obs_history_policy.reshape(self.num_envs, POLICY_OBS_DIM).clone(),
                "critic": self._assemble_critic_obs(),
            }

        # Shift 4-frame history stack at most once per RL step
        if self._pending_history_shift:
            self._obs_history_policy[:, :-1, :] = self._obs_history_policy[:, 1:, :].clone()
            self._obs_history_clean[:, :-1, :] = self._obs_history_clean[:, 1:, :].clone()
            self._pending_history_shift = False

        frame_clean, frame_policy = self._compute_current_18d_frames()

        # Envs that were just reset (or at step 0 before first step) fill all 4 history slots with o_0
        fill_all = self._just_reset | (self.episode_length_buf == 0)
        if torch.any(fill_all):
            fill_ids = fill_all.nonzero(as_tuple=False).squeeze(-1)
            self._obs_history_clean[fill_ids] = frame_clean[fill_ids].unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
            self._obs_history_policy[fill_ids] = frame_policy[fill_ids].unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
            keep_ids = (~fill_all).nonzero(as_tuple=False).squeeze(-1)
            if len(keep_ids) > 0:
                self._obs_history_clean[keep_ids, -1, :] = frame_clean[keep_ids]
                self._obs_history_policy[keep_ids, -1, :] = frame_policy[keep_ids]
        else:
            self._obs_history_clean[:, -1, :] = frame_clean
            self._obs_history_policy[:, -1, :] = frame_policy

        self._just_reset.zero_()

        policy_obs = self._obs_history_policy.reshape(self.num_envs, POLICY_OBS_DIM).clone()
        critic_obs = self._assemble_critic_obs()
        return {"policy": policy_obs, "critic": critic_obs}

    # ------------------------------------------------------------------
    # Observation & Privileged State Construction Helpers
    # ------------------------------------------------------------------

    def _compute_current_18d_frames(
        self, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute clean and (optionally) sensor-noised 18D SE(2)-invariant FLU frames."""
        if env_ids is None:
            pos_w = self.drone.data.root_link_pos_w.torch
            quat_xyzw = self.drone.data.root_link_quat_w.torch
            lin_vel_b = self.drone.data.root_link_lin_vel_b.torch
            ang_vel_b = self.drone.data.root_link_ang_vel_b.torch
            target_pos_w = self.target_pos_w
            target_yaw = self.target_yaw
            last_ctbr = self._last_ctbr
        else:
            pos_w = self.drone.data.root_link_pos_w.torch[env_ids]
            quat_xyzw = self.drone.data.root_link_quat_w.torch[env_ids]
            lin_vel_b = self.drone.data.root_link_lin_vel_b.torch[env_ids]
            ang_vel_b = self.drone.data.root_link_ang_vel_b.torch[env_ids]
            target_pos_w = self.target_pos_w[env_ids]
            target_yaw = self.target_yaw[env_ids]
            last_ctbr = self._last_ctbr[env_ids]

        # [0..3) projected_gravity_b
        proj_grav_b = projected_gravity_from_quat_xyzw(quat_xyzw)

        # [9..12) carrot-clipped rel_pos_err_b (R_max = 5.0 m), zero-norm safe
        dp_w = target_pos_w - pos_w
        dp_b = quat_apply_inverse_xyzw(quat_xyzw, dp_w)
        dp_norm = torch.linalg.norm(dp_b, dim=-1, keepdim=True)
        r_max = self.cfg.carrot_radius_m
        scale = torch.where(
            dp_norm > r_max,
            r_max / torch.clamp(dp_norm, min=1e-8),
            torch.ones_like(dp_norm),
        )
        rel_pos_err_b = dp_b * scale

        # [12..14) [cos(dpsi), sin(dpsi)]
        drone_yaw = yaw_from_quat_xyzw(quat_xyzw)
        yaw_cs = yaw_error_cos_sin(target_yaw, drone_yaw)

        frame_clean = torch.cat(
            [proj_grav_b, lin_vel_b, ang_vel_b, rel_pos_err_b, yaw_cs, last_ctbr],
            dim=-1,
        )
        frame_clean = torch.nan_to_num(frame_clean, nan=0.0, posinf=100.0, neginf=-100.0)

        if not self.cfg.enable_obs_noise:
            return frame_clean, frame_clean.clone()

        # Sensor noise ONLY on new frame indices [0..14); last_action [14..18) stays exact; critic stays noise-free.
        # Active immediately at step 0 (floor 0.25 if dr_scale_min==0) so full mode always exercises noisy actor.
        noise_scale = max(self.dr_scale, 0.25)
        ns = self.cfg.obs_noise_std

        g_noisy = proj_grav_b + torch.randn_like(proj_grav_b) * (ns.projected_gravity * noise_scale)
        v_noisy = lin_vel_b + torch.randn_like(lin_vel_b) * (ns.lin_vel * noise_scale)
        w_noisy = ang_vel_b + torch.randn_like(ang_vel_b) * (ns.ang_vel * noise_scale)
        p_noisy = rel_pos_err_b + torch.randn_like(rel_pos_err_b) * (ns.rel_pos_err * noise_scale)

        dpsi_clean = wrap_angle_pi(target_yaw - drone_yaw)
        dpsi_noisy = dpsi_clean + torch.randn_like(dpsi_clean) * (ns.yaw_rad * noise_scale)
        yaw_cs_noisy = torch.stack([torch.cos(dpsi_noisy), torch.sin(dpsi_noisy)], dim=-1)

        frame_policy = torch.cat(
            [g_noisy, v_noisy, w_noisy, p_noisy, yaw_cs_noisy, last_ctbr],
            dim=-1,
        )
        frame_policy = torch.nan_to_num(frame_policy, nan=0.0, posinf=100.0, neginf=-100.0)
        return frame_clean, frame_policy

    def _assemble_critic_obs(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Assemble 96D noise-free, SE(2) world-yaw-invariant privileged critic observation."""
        if env_ids is None:
            clean_hist = self._obs_history_clean.reshape(self.num_envs, POLICY_OBS_DIM)
            pos_w = self.drone.data.root_link_pos_w.torch
            quat_xyzw = self.drone.data.root_link_quat_w.torch
            env_origins = self.scene.env_origins
            target_pos_w = self.target_pos_w
            target_vel_w = self.target_vel_w
            mass_scale = self.mass_scale
            inertia_scale = self.inertia_scale
            thrust_gain = self.thrust_gain
            com_offset = self.com_offset
            motor_tau = self.motor_tau
            action_delay_steps = self.action_delay_steps
            wind_force_w = self.aero.wind_force_w
            motor_thrusts = self.propulsion.motor_thrusts
        else:
            clean_hist = self._obs_history_clean[env_ids].reshape(len(env_ids), POLICY_OBS_DIM)
            pos_w = self.drone.data.root_link_pos_w.torch[env_ids]
            quat_xyzw = self.drone.data.root_link_quat_w.torch[env_ids]
            env_origins = self.scene.env_origins[env_ids]
            target_pos_w = self.target_pos_w[env_ids]
            target_vel_w = self.target_vel_w[env_ids]
            mass_scale = self.mass_scale[env_ids]
            inertia_scale = self.inertia_scale[env_ids]
            thrust_gain = self.thrust_gain[env_ids]
            com_offset = self.com_offset[env_ids]
            motor_tau = self.motor_tau[env_ids]
            action_delay_steps = self.action_delay_steps[env_ids]
            wind_force_w = self.aero.wind_force_w[env_ids]
            motor_thrusts = self.propulsion.motor_thrusts[env_ids]

        target_vel_b = quat_apply_inverse_xyzw(quat_xyzw, target_vel_w)
        wind_force_b = quat_apply_inverse_xyzw(quat_xyzw, wind_force_w)
        rel_pos_unclipped_b = quat_apply_inverse_xyzw(quat_xyzw, target_pos_w - pos_w)
        local_z = (pos_w[:, 2] - env_origins[:, 2]).unsqueeze(-1)
        g_b = projected_gravity_from_quat_xyzw(quat_xyzw)
        cos_tilt = torch.clamp(-g_b[:, 2], min=-1.0, max=1.0)
        sin_tilt = torch.sqrt(torch.clamp(1.0 - cos_tilt * cos_tilt, min=0.0))
        tilt_cs = torch.stack([cos_tilt, sin_tilt], dim=-1)

        # 72 + 3 + 1 + 1 + 1 + 3 + 1 + 1 + 3 + 4 + 3 + 1 + 2 = 96D
        critic = torch.cat(
            [
                clean_hist,
                target_vel_b,
                mass_scale.unsqueeze(-1),
                inertia_scale.unsqueeze(-1),
                thrust_gain.unsqueeze(-1),
                com_offset,
                motor_tau.unsqueeze(-1),
                (action_delay_steps.float() / float(MAX_ACTION_DELAY_STEPS)).unsqueeze(-1),
                wind_force_b,
                motor_thrusts,
                rel_pos_unclipped_b,
                local_z,
                tilt_cs,
            ],
            dim=-1,
        )
        assert critic.shape[-1] == CRITIC_OBS_DIM
        return torch.nan_to_num(critic, nan=0.0, posinf=100.0, neginf=-100.0)

    def _build_current_frames_and_critic(
        self, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frame_clean, frame_policy = self._compute_current_18d_frames(env_ids=env_ids)
        # Temporarily populate clean history for env_ids so _assemble_critic_obs sees initial stack
        self._obs_history_clean[env_ids] = frame_clean.unsqueeze(1).expand(-1, OBS_HISTORY_LEN, -1)
        critic_obs = self._assemble_critic_obs(env_ids=env_ids)
        return frame_clean, frame_policy, critic_obs

    # ------------------------------------------------------------------
    # Domain Randomization & Hybrid 4-DoF Target Generation Helpers
    # ------------------------------------------------------------------

    def _uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        if hi <= lo:
            return torch.full((n,), lo, dtype=torch.float32, device=self.device)
        return lo + (hi - lo) * torch.rand(n, dtype=torch.float32, device=self.device)

    def _randomize_domain_params(self, ids: torch.Tensor) -> None:
        n = len(ids)
        s = self.dr_scale

        # Action delay is controlled independently of enable_domain_randomization so
        # baseline mode can cleanly A/B test delay ON vs OFF.
        if self.cfg.enable_action_delay:
            d_lo, d_hi = self.cfg.action_delay_steps_range
            if self.cfg.enable_domain_randomization:
                d_hi_eff = max(d_lo, int(round(d_lo + s * (d_hi - d_lo))))
            else:
                d_hi_eff = d_hi
            action_delay = torch.randint(d_lo, d_hi_eff + 1, (n,), dtype=torch.long, device=self.device)
        else:
            action_delay = torch.full(
                (n,), int(self.cfg.baseline_action_delay_steps), dtype=torch.long, device=self.device
            )

        if not self.cfg.enable_domain_randomization:
            self.set_domain_params(
                env_ids=ids,
                mass_scale=torch.ones(n, dtype=torch.float32, device=self.device),
                inertia_scale=torch.ones(n, dtype=torch.float32, device=self.device),
                thrust_gain=torch.ones(n, dtype=torch.float32, device=self.device),
                com_offset=torch.zeros((n, 3), dtype=torch.float32, device=self.device),
                motor_tau=torch.full((n,), 0.030, dtype=torch.float32, device=self.device),
                rate_gain_scale=torch.ones(n, dtype=torch.float32, device=self.device),
                drag_scale=torch.ones(n, dtype=torch.float32, device=self.device),
                wind_sigma=torch.zeros(n, dtype=torch.float32, device=self.device),
                action_delay_steps=action_delay,
            )
            return

        # Blend each physical DR sample from nominal toward full sample by curriculum factor s
        m_sample = self._uniform(n, *self.cfg.mass_range)
        m_eff = self._nominal_total_mass_kg + s * (m_sample - self._nominal_total_mass_kg)
        mass_scale = m_eff / self._nominal_total_mass_kg

        inertia_sample = self._uniform(n, *self.cfg.inertia_scale_range)
        inertia_scale = 1.0 + s * (inertia_sample - 1.0)

        thrust_sample = self._uniform(n, *self.cfg.thrust_gain_range)
        thrust_gain = 1.0 + s * (thrust_sample - 1.0)

        com_x = s * self._uniform(n, *self.cfg.com_offset_xy_range)
        com_y = s * self._uniform(n, *self.cfg.com_offset_xy_range)
        com_offset = torch.stack([com_x, com_y, torch.zeros(n, device=self.device)], dim=-1)

        tau_sample = self._uniform(n, *self.cfg.motor_tau_range)
        motor_tau = 0.030 + s * (tau_sample - 0.030)

        rg_sample = self._uniform(n, *self.cfg.rate_gain_scale_range)
        rate_gain_scale = 1.0 + s * (rg_sample - 1.0)

        drag_sample = self._uniform(n, *self.cfg.drag_scale_range)
        drag_scale = 1.0 + s * (drag_sample - 1.0)

        if self.cfg.enable_wind:
            wind_sigma = s * self._uniform(n, *self.cfg.wind_sigma_range)
        else:
            wind_sigma = torch.zeros(n, dtype=torch.float32, device=self.device)

        self.set_domain_params(
            env_ids=ids,
            mass_scale=mass_scale,
            inertia_scale=inertia_scale,
            thrust_gain=thrust_gain,
            com_offset=com_offset,
            motor_tau=motor_tau,
            rate_gain_scale=rate_gain_scale,
            drag_scale=drag_scale,
            wind_sigma=wind_sigma,
            action_delay_steps=action_delay,
        )

    def _sample_static_waypoint_local(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        r = torch.sqrt(torch.rand(n, device=self.device)) * self.cfg.wp_xy_radius
        theta = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
        z = self._uniform(n, *self.cfg.wp_z_range)
        pos_local = torch.stack([r * torch.cos(theta), r * torch.sin(theta), z], dim=-1)
        yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
        return pos_local, yaw

    def _sample_targets(self, ids: torch.Tensor) -> None:
        n = len(ids)
        self._manual_target_override[ids] = False

        if self.cfg.task_mode == "static":
            is_moving = torch.zeros(n, dtype=torch.bool, device=self.device)
        elif self.cfg.task_mode == "moving":
            is_moving = torch.ones(n, dtype=torch.bool, device=self.device)
        else:
            is_moving = torch.rand(n, device=self.device) < self.cfg.moving_target_prob
        self._is_moving_target[ids] = is_moving

        # Static waypoint initialization
        static_mask = ~is_moving
        if torch.any(static_mask):
            s_ids = ids[static_mask]
            m = len(s_ids)
            pos_local, yaw = self._sample_static_waypoint_local(m)
            self.target_pos_w[s_ids] = pos_local + self.scene.env_origins[s_ids]
            self.target_yaw[s_ids] = yaw
            self.target_vel_w[s_ids] = 0.0

            sw_min = max(1, int(round(self.cfg.switch_interval_s[0] / self.step_dt)))
            sw_max = max(sw_min + 1, int(round(self.cfg.switch_interval_s[1] / self.step_dt)))
            self._next_switch_step[s_ids] = torch.randint(sw_min, sw_max + 1, (m,), dtype=torch.long, device=self.device)

        # Moving 3D smooth Lissajous / helical trajectory initialization
        if torch.any(is_moving):
            m_ids = ids[is_moving]
            m = len(m_ids)
            cx = self._uniform(m, -1.0, 1.0)
            cy = self._uniform(m, -1.0, 1.0)
            cz = self._uniform(m, 1.5, 2.5)
            ax = self._uniform(m, 0.45, 1.25)
            ay = self._uniform(m, 0.45, 1.25)
            az = self._uniform(m, 0.15, 0.45)
            wx = self._uniform(m, 0.35, 0.70)
            wy_mult = torch.where(torch.rand(m, device=self.device) < 0.5, torch.ones_like(wx), torch.full_like(wx, 1.5))
            wy = wx * wy_mult
            wz = self._uniform(m, 0.25, 0.60)
            px = self._uniform(m, -math.pi, math.pi)
            py = self._uniform(m, -math.pi, math.pi)
            pz = self._uniform(m, -math.pi, math.pi)

            self._traj_center[m_ids] = torch.stack([cx, cy, cz], dim=-1)
            self._traj_amp[m_ids] = torch.stack([ax, ay, az], dim=-1)
            self._traj_omega[m_ids] = torch.stack([wx, wy, wz], dim=-1)
            self._traj_phase[m_ids] = torch.stack([px, py, pz], dim=-1)
            self._traj_yaw_tangent[m_ids] = torch.rand(m, device=self.device) < 0.5
            self._traj_yaw0[m_ids] = self._uniform(m, -math.pi, math.pi)
            self._traj_omega_psi[m_ids] = self._uniform(m, -0.6, 0.6)

            self._eval_moving_targets(m_ids, torch.zeros(m, dtype=torch.float32, device=self.device))

    def _eval_moving_targets(self, ids: torch.Tensor, t_sec: torch.Tensor) -> None:
        t = t_sec.unsqueeze(-1)
        angle = self._traj_omega[ids] * t + self._traj_phase[ids]
        pos_local = self._traj_center[ids] + self._traj_amp[ids] * torch.sin(angle)
        vel_w = self._traj_amp[ids] * self._traj_omega[ids] * torch.cos(angle)

        self.target_pos_w[ids] = pos_local + self.scene.env_origins[ids]
        self.target_vel_w[ids] = vel_w

        yaw_tan = torch.atan2(vel_w[:, 1], vel_w[:, 0])
        yaw_sweep = wrap_angle_pi(self._traj_yaw0[ids] + self._traj_omega_psi[ids] * t_sec)
        self.target_yaw[ids] = torch.where(self._traj_yaw_tangent[ids], yaw_tan, yaw_sweep)

    def _update_targets(self) -> None:
        active = ~self._manual_target_override

        # 1. Advance smooth moving targets
        moving_active = active & self._is_moving_target
        if torch.any(moving_active):
            m_ids = moving_active.nonzero(as_tuple=False).squeeze(-1)
            t_sec = self.episode_length_buf[m_ids].float() * float(self.step_dt)
            self._eval_moving_targets(m_ids, t_sec)

        # 2. Mid-episode static waypoint switches
        static_due = active & (~self._is_moving_target) & (self.episode_length_buf >= self._next_switch_step)
        if torch.any(static_due):
            s_ids = static_due.nonzero(as_tuple=False).squeeze(-1)
            m = len(s_ids)
            cur_local = self.target_pos_w[s_ids] - self.scene.env_origins[s_ids]
            # Sample new waypoint with jump distance in [0.8, 2.0] m inside wp_xy_radius
            jump_r = self._uniform(m, 0.8, 2.0)
            jump_ang = self._uniform(m, -math.pi, math.pi)
            new_x = cur_local[:, 0] + jump_r * torch.cos(jump_ang)
            new_y = cur_local[:, 1] + jump_r * torch.sin(jump_ang)
            xy_norm = torch.hypot(new_x, new_y)
            max_r = self.cfg.wp_xy_radius
            # If stepping outside radius, reflect direction back toward origin
            outside = xy_norm > max_r
            new_x = torch.where(outside, cur_local[:, 0] - jump_r * torch.cos(jump_ang), new_x)
            new_y = torch.where(outside, cur_local[:, 1] - jump_r * torch.sin(jump_ang), new_y)
            xy_norm2 = torch.hypot(new_x, new_y).clamp(min=1e-6)
            clamp_scale = torch.clamp(max_r / xy_norm2, max=1.0)
            new_x = new_x * clamp_scale
            new_y = new_y * clamp_scale
            new_z = self._uniform(m, *self.cfg.wp_z_range)

            self.target_pos_w[s_ids] = (
                torch.stack([new_x, new_y, new_z], dim=-1) + self.scene.env_origins[s_ids]
            )
            self.target_yaw[s_ids] = self._uniform(m, -math.pi, math.pi)
            self.target_vel_w[s_ids] = 0.0

            sw_min = max(1, int(round(self.cfg.switch_interval_s[0] / self.step_dt)))
            sw_max = max(sw_min + 1, int(round(self.cfg.switch_interval_s[1] / self.step_dt)))
            self._next_switch_step[s_ids] = self.episode_length_buf[s_ids] + torch.randint(
                sw_min, sw_max + 1, (m,), dtype=torch.long, device=self.device
            )
