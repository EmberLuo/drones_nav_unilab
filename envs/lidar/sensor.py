"""Distance-only scans for parallel vehicles sharing a triangle mesh."""

import math
from dataclasses import dataclass

import torch
import warp as wp

from .raycast import cast_all_rays, cast_selected_rays, generate_uniform_r2_rays

# Older v3 checkpoints use the second name. Both use the procedural sampler.
SUPPORTED_LIDAR_TYPES = frozenset({"procedural_360", "mid360"})


@dataclass(frozen=True)
class LidarConfig:
    sensor_type: str = "procedural_360"
    num_rays: int = 20_000
    horizontal_fov_deg: float = 360.0
    vertical_fov_deg_min: float = -7.0
    vertical_fov_deg_max: float = 52.0
    update_frequency_hz: float = 10.0
    max_range: float = 45.0
    no_hit_value: float = 1000.0

    def __post_init__(self):
        if self.sensor_type not in SUPPORTED_LIDAR_TYPES:
            raise ValueError(f"Unsupported lidar type {self.sensor_type!r}")
        if type(self.num_rays) is not int or self.num_rays <= 0:
            raise ValueError("num_rays must be a positive integer")
        if not 0 < self.horizontal_fov_deg <= 360:
            raise ValueError("Horizontal field of view must be in (0, 360] degrees")
        if not -90 <= self.vertical_fov_deg_min < self.vertical_fov_deg_max <= 90:
            raise ValueError("Elevation limits must be increasing within [-90, 90] degrees")
        if not 0 < self.update_frequency_hz < math.inf:
            raise ValueError("Scan frequency must be finite and positive")
        if not 0 < self.max_range < self.no_hit_value < math.inf:
            raise ValueError("Ranges must satisfy 0 < max_range < no_hit_value < infinity")


class LidarSensor:
    """The scene owns the mesh and writes poses in place before each update."""

    lidar_tensor = None  # Only distances are stored, one row per environment.

    def __init__(self, num_envs, mesh_ids, sensor_pos_tensor, sensor_quat_tensor, config, device):
        self.config = config
        self.num_envs = num_envs
        self.num_rays = config.num_rays
        self.device = torch.device(device)
        self.wp_device = wp.get_device(str(self.device))
        self.update_dt = 1.0 / config.update_frequency_hz
        self.env_dt = 0.0
        self._elapsed = 0.0
        self._frame = 0
        self.graph = None
        self.lidar_positions_tensor = sensor_pos_tensor
        self.lidar_quat_tensor = sensor_quat_tensor
        self.lidar_dist_tensor = torch.full(
            (num_envs, self.num_rays), config.no_hit_value, dtype=torch.float32, device=self.device
        )
        self.directions = torch.empty((self.num_rays, 3), dtype=torch.float32, device=self.device)
        self.ray_vectors = wp.from_torch(self.directions, dtype=wp.vec3)
        self._geometry = [
            mesh_ids,
            wp.from_torch(sensor_pos_tensor, dtype=wp.vec3),
            wp.from_torch(sensor_quat_tensor, dtype=wp.quat),
            self.ray_vectors,
        ]
        self._output = [
            config.max_range,
            config.no_hit_value,
            wp.from_torch(self.lidar_dist_tensor),
        ]
        self._sample(self._stream())

    def _stream(self):
        if self.device.type == "cuda":
            return wp.stream_from_torch(torch.cuda.current_stream(self.device))
        return None

    def _sample(self, stream):
        cfg = self.config
        width = math.radians(cfg.horizontal_fov_deg)
        low = math.radians(cfg.vertical_fov_deg_min)
        height = math.radians(cfg.vertical_fov_deg_max) - low
        base = wp.uint32((self._frame * self.num_rays) & 0xFFFFFFFF)
        wp.launch(
            generate_uniform_r2_rays,
            dim=self.num_rays,
            inputs=[base, -0.5 * width, width, low, height, self.ray_vectors],
            device=self.wp_device,
            stream=stream,
        )

    def _full_scan(self, stream):
        wp.launch(
            cast_all_rays,
            dim=(self.num_envs, self.num_rays),
            inputs=self._geometry + self._output,
            device=self.wp_device,
            stream=stream,
        )

    def capture(self):
        """Capture only the fixed-size query. The pattern advances outside the graph."""
        if self.device.type == "cuda" and self.graph is None:
            stream = wp.Stream(self.wp_device)
            with wp.ScopedCapture(stream=stream) as capture:
                self._full_scan(stream)
            self.graph = capture.graph

    def update(self, env_ids=None):
        self._elapsed += max(0.0, float(self.env_dt))
        stream = self._stream()
        if env_ids is not None:
            # A reset observes the current sweep without advancing the shared frame.
            if env_ids.numel():
                rows = env_ids.to(device=self.device, dtype=torch.int32).contiguous()
                wp.launch(
                    cast_selected_rays,
                    dim=(rows.numel(), self.num_rays),
                    inputs=self._geometry + [wp.from_torch(rows)] + self._output,
                    device=self.wp_device,
                    stream=stream,
                )
            return None, self.lidar_dist_tensor

        steps = int((self._elapsed + 1e-9) / self.update_dt)
        if steps:
            self._frame += steps
            self._elapsed = max(0.0, self._elapsed - steps * self.update_dt)
            self._sample(stream)
        if self.graph is None:
            self._full_scan(stream)
        else:
            wp.capture_launch(self.graph, stream=stream)
        return None, self.lidar_dist_tensor
