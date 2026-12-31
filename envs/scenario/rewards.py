import torch


class RewardMixin:
    def _reward_target_progress(self):
        last_dist = torch.norm(self.last_rel_pos, dim=1)
        curr_dist = torch.norm(self.rel_pos, dim=1)
        return last_dist - curr_dist

    def _reward_smooth(self):
        return (self.actions - self.last_actions).norm(dim=1)

    def _reward_angular(self):
        return torch.norm(self.base_ang_vel / 3.14159, dim=1)

    def _reward_crash(self):
        return self.crash_condition.float()

    def _reward_target_reached(self):
        return self.termination_reasons["target_reached"].float()

    def _reward_safety(self):
        """Cost of proximity and insufficient braking room for an approaching surface."""
        gap = (self._step_distances - self.static_collision_drone_radius).relu()
        speed = self._closing_speed.relu()
        cfg = self.reward_cfg
        stopping = speed * cfg["response_s"] + speed.square() / (2 * cfg["braking_accel"])
        margin = cfg["clearance_m"]
        proximity = torch.exp(-((gap / margin) ** 2))
        urgency = (1 - gap / (stopping + margin)).relu()
        # The most threatening object may differ from the closest one.
        return -(proximity + speed * urgency * cfg["closing_cost"]).amax(dim=1)

    def _reward_vel(self):
        return -(self.base_lin_vel.norm(dim=1) - self.reward_cfg["v_max"]).relu().square()

    def _reward_thrust(self):
        # Paper-aligned normalized thrust penalty:
        # |T - g| / g == |T/g - 1|, where T/g is approximated by collective*twr_max.
        twr_max = float(self.action_cfg.get("twr_max", 3.5))
        collective = self.throttle_cmd.square()
        t_over_g = collective * twr_max
        return torch.abs(t_over_g - 1.0)

    def _reward_height_penalty(self):
        height_range = self.reward_cfg.get("height_range", [0.2, 4.0])
        min_height = float(height_range[0])
        max_height = float(height_range[1])
        # Penalty is computed in world frame with no extra dead-zone.
        height = self.base_pos[:, 2]
        return (min_height - height).relu().square() + (height - max_height).relu().square()
