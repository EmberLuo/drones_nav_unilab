from .terrain import Terrain


class ObstacleMixin:
    def _setup_obstacles(self):
        self.static_collision_drone_radius = float(self.static_obs_cfg["collision"]["drone_radius"])
        self.terrain = Terrain(self)

    def _static_distances(self):
        return self.terrain.distance(self.base_pos[:, None])[:, 0]

    def _check_static_obs_collision(self):
        return (self._static_distances() <= self.static_collision_drone_radius).any(dim=1)
