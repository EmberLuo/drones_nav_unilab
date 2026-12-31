import torch
from tensordict import TensorDict

from envs.geom import quat_to_xyz, transform_quat_by_quat
from envs.velocity import track_velocity


class StepPipelineMixin:
    def _prepare_action(self, raw):
        if raw.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"Expected actions of shape {self.actions.shape}, got {raw.shape}")
        limit = self.action_cfg["clip_actions"]
        self.actions = (raw.nan_to_num(nan=0.5).clamp(0, 1) * 2 - 1).clamp(-limit, limit)
        cmd = track_velocity(self.actions, self.base_lin_vel, self.base_quat, self.local_to_world)
        self.throttle_cmd = cmd[:, 0].clamp(0, 1).sqrt()
        self.roll_rate_cmd = cmd[:, 1].clamp(-5, 5)
        self.pitch_rate_cmd = cmd[:, 2].clamp(-5, 5)
        self.yaw_rate_cmd = cmd[:, 3]
        return ~torch.isfinite(raw).all(1)

    def _physics_step(self, active, invalid):
        roll, pitch, yaw = self.quad_mixer.pid_attitude_command_for_mix(
            *self.base_ang_vel.unbind(1),
            self.roll_rate_cmd,
            self.pitch_rate_cmd,
            self.yaw_rate_cmd,
            self.dt,
        )
        pid = torch.stack((roll, pitch, yaw), 1)
        rpm = self.quad_mixer.mix(self.throttle_cmd, roll, pitch, yaw) * self.motor_rpm_factor
        invalid |= active & ~(torch.isfinite(pid).all(1) & torch.isfinite(rpm).all(1))
        self.drone.set_propellers_rpm(rpm.masked_fill((invalid | ~active)[:, None], 0))
        self.drone.step()
        self.global_step_counter += 1
        self.episode_length_buf += active
        # The backend advances all rows. Keep the first terminal state until reset.
        live = active[:, None]
        self.base_pos = torch.where(live, self.drone.get_pos(), self.base_pos)
        self.base_quat = torch.where(live, self.drone.get_quat(), self.base_quat)
        self.base_lin_vel = torch.where(live, self.drone.get_vel(), self.base_lin_vel)
        rates = (
            self.drone.get_body_rates()
            if self.action_cfg["body_rate_feedback"]
            else self.drone.get_ang()
        )
        self.base_ang_vel = torch.where(live, rates, self.base_ang_vel)
        self.rel_pos = self.commands - self.base_pos
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(
                self.inv_base_init_quat.expand_as(self.base_quat), self.base_quat
            ),
            rpy=True,
            degrees=True,
        )

    def _compute_rewards(self, elapsed):
        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            reward = reward_func() * self.reward_scales[name]
            if name not in self.discrete_terms:
                reward = reward * elapsed
            self.rew_buf += reward
            self.episode_sums[name] += reward
        # Returned transitions must survive the next in-place buffer update.
        return self.rew_buf.clone()

    def _step_pipeline(self, action_td: TensorDict) -> TensorDict:
        invalid = self._prepare_action(action_td["action"])
        done = torch.zeros_like(invalid)
        ticks = torch.zeros_like(self.episode_length_buf)
        self.last_base_pos.copy_(self.base_pos)
        self.last_rel_pos = self.commands - self.last_base_pos
        initial_distances = self._static_distances()
        self._invalidate_lidar_scan_cache()
        for _ in range(self.hold_steps):
            active = ~done
            self._physics_step(active, invalid)
            ticks += active
            distances = self._static_distances()
            collisions = distances.amin(1) <= self.static_collision_drone_radius
            _, terminated, truncated = self._compute_done(collisions)
            terminated = terminated | invalid
            reached = ~terminated & (
                self.rel_pos.norm(dim=1) < self.episode_cfg["at_target_threshold"]
            )
            terminated |= reached
            truncated &= ~terminated
            done = terminated | truncated

        self.crash_condition |= invalid
        self.termination_reasons.update(
            nonfinite_control=invalid,
            crash=self.crash_condition,
            target_reached=reached,
            timeout=truncated,
        )
        self.done, self.terminated, self.truncated = done, terminated, truncated
        self.nonfinite_control_count += invalid
        self.nonfinite_control_total += invalid.sum()
        elapsed = ticks * self.dt
        self._step_distances = distances
        self._closing_speed = (initial_distances - distances) / elapsed[:, None]
        reward = self._compute_rewards(elapsed)
        self._accumulate_metrics(elapsed)
        self.last_actions.copy_(self.actions)

        # Save only the timed-out rows. The runner values them before the next step.
        self.timeout_observation = None
        reset_ids = done.nonzero().flatten()
        if len(reset_ids):
            timeout_ids = truncated.nonzero().flatten()
            if len(timeout_ids):
                self.timeout_observation = (timeout_ids, self._build_obs_tensordict()[timeout_ids])
            self.reset_idx(reset_ids, success_mask=reached)
        next_obs = self._build_obs_tensordict()
        next_obs.set("reward", reward[:, None])
        next_obs.set("done", done[:, None])
        next_obs.set("terminated", terminated[:, None])
        next_obs.set("truncated", truncated[:, None])
        return TensorDict({"next": next_obs}, batch_size=self.num_envs)
