import torch


class TerminationMixin:
    def _compute_done(self, static_obs_collision: torch.Tensor):
        """Compute step termination masks.

        Crash terminations:
          - XY out-of-bounds
          - too low relative to goal / close to ground
          - optionally too high relative to goal (configurable)
          - static obstacle collision

        Unpenalized terminations:
          - too high relative to goal (default: reset without crash penalty)
          - optional attitude-over-limit (configurable)
          - optional angular-velocity-over-limit
        """
        term = self.termination_cfg

        # Compatibility defaults: keep behavior for legacy configs.
        roll_deg = float(term.get("roll_deg", 70.0))
        pitch_deg = float(term.get("pitch_deg", 70.0))
        max_rel_x = float(term.get("max_rel_x", 8.0))
        max_rel_y = float(term.get("max_rel_y", 8.0))
        max_rel_z = float(term.get("max_rel_z", 2.0))

        attitude_as_crash = bool(term.get("attitude_as_crash", True))
        rel_z_high_as_crash = bool(term.get("rel_z_high_as_crash", False))
        ang_vel_term_enable = bool(term.get("ang_vel_term_enable", False))
        max_roll_rate_term = float(term.get("max_roll_rate_term", 4.0))
        max_pitch_rate_term = float(term.get("max_pitch_rate_term", 4.0))
        max_yaw_rate_term = float(term.get("max_yaw_rate_term", 4.0))

        # Atomic state checks. `self.base_euler` is in degrees.
        pitch_over = self.base_euler[:, 1].abs() > pitch_deg
        roll_over = self.base_euler[:, 0].abs() > roll_deg
        rel_x_over = self.rel_pos[:, 0].abs() > max_rel_x
        rel_y_over = self.rel_pos[:, 1].abs() > max_rel_y

        # rel_pos = goal - pos:
        #   rel_z < -max_rel_z => drone too high
        #   rel_z > +max_rel_z => drone too low
        rel_z_too_high = self.rel_pos[:, 2] < -max_rel_z
        rel_z_too_low = self.rel_pos[:, 2] > max_rel_z
        close_to_ground = self.base_pos[:, 2] < self.floor_z

        # 绝对世界坐标边界检查
        world_boundary_cfg = term.get("world_boundary", {})
        if world_boundary_cfg.get("enable", False):
            x_min = float(world_boundary_cfg.get("x_min", -float("inf")))
            x_max = float(world_boundary_cfg.get("x_max", float("inf")))
            y_min = float(world_boundary_cfg.get("y_min", -float("inf")))
            y_max = float(world_boundary_cfg.get("y_max", float("inf")))
            world_x_violation = (self.base_pos[:, 0] < x_min) | (self.base_pos[:, 0] > x_max)
            world_y_violation = (self.base_pos[:, 1] < y_min) | (self.base_pos[:, 1] > y_max)
            above_ceiling = self.base_pos[:, 2] > self.ceiling_z
            world_boundary_violation = world_x_violation | world_y_violation | above_ceiling
        else:
            world_boundary_violation = torch.zeros_like(pitch_over)

        if world_boundary_cfg.get("enable", False) and getattr(self, "report_boundary_axes", False):
            self.boundary_axes = dict(
                x_low=self.base_pos[:, 0] < x_min,
                x_high=self.base_pos[:, 0] > x_max,
                y_low=self.base_pos[:, 1] < y_min,
                y_high=self.base_pos[:, 1] > y_max,
                ceiling=above_ceiling,
            )

        # Combined checks.
        attitude_violation = pitch_over | roll_over
        xy_violation = rel_x_over | rel_y_over | world_boundary_violation
        zeros = torch.zeros_like(attitude_violation)

        if ang_vel_term_enable:
            ang_vel_roll_over = self.base_ang_vel[:, 0].abs() > max_roll_rate_term
            ang_vel_pitch_over = self.base_ang_vel[:, 1].abs() > max_pitch_rate_term
            ang_vel_yaw_over = self.base_ang_vel[:, 2].abs() > max_yaw_rate_term
            ang_vel_violation = ang_vel_roll_over | ang_vel_pitch_over | ang_vel_yaw_over
        else:
            ang_vel_roll_over = zeros
            ang_vel_pitch_over = zeros
            ang_vel_yaw_over = zeros
            ang_vel_violation = zeros

        attitude_penalized_termination = attitude_violation if attitude_as_crash else zeros
        attitude_unpenalized_termination = attitude_violation if not attitude_as_crash else zeros
        rel_z_too_high_penalized_termination = rel_z_too_high if rel_z_high_as_crash else zeros
        rel_z_too_high_unpenalized_termination = (
            rel_z_too_high if not rel_z_high_as_crash else zeros
        )

        ang_vel_unpenalized_termination = ang_vel_violation

        # Penalized vs unpenalized terminal partitions.
        crash_mask = (
            xy_violation
            | rel_z_too_low
            | rel_z_too_high_penalized_termination
            | close_to_ground
            | static_obs_collision
            | attitude_penalized_termination
        )
        unpenalized_termination_mask = (
            rel_z_too_high_unpenalized_termination
            | attitude_unpenalized_termination
            | ang_vel_unpenalized_termination
        )

        self.termination_reasons = {
            "pitch_over": pitch_over,
            "roll_over": roll_over,
            "rel_x_over": rel_x_over,
            "rel_y_over": rel_y_over,
            "rel_z_too_high": rel_z_too_high,
            "rel_z_too_low": rel_z_too_low,
            "close_to_ground": close_to_ground,
            "static_collision": static_obs_collision,
            "attitude_violation": attitude_violation,
            "xy_violation": xy_violation,
            "world_boundary_violation": world_boundary_violation,
            "ang_vel_roll_over": ang_vel_roll_over,
            "ang_vel_pitch_over": ang_vel_pitch_over,
            "ang_vel_yaw_over": ang_vel_yaw_over,
            "ang_vel_violation": ang_vel_violation,
            "rel_z_too_high_penalized_termination": rel_z_too_high_penalized_termination,
            "rel_z_too_high_unpenalized_termination": rel_z_too_high_unpenalized_termination,
            "attitude_unpenalized_termination": attitude_unpenalized_termination,
            "ang_vel_unpenalized_termination": ang_vel_unpenalized_termination,
            "crash": crash_mask,
            "unpenalized_termination": unpenalized_termination_mask,
        }

        self.termination_reasons.update(getattr(self, "boundary_axes", {}))
        self.crash_condition = crash_mask

        # Too-high reset is terminal but excluded from crash penalty.
        self.unpenalized_termination_mask = unpenalized_termination_mask
        self.terminated = self.crash_condition | self.unpenalized_termination_mask
        self.truncated = (self.episode_length_buf >= self.max_episode_length) & ~self.terminated
        self.done = self.terminated | self.truncated
        return self.done, self.terminated, self.truncated
