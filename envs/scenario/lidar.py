import numpy as np
import torch
import warp as wp

from envs.geom import quat_to_R
from envs.lidar import LidarConfig, LidarSensor, project_history


class LidarMixin:
    def _init_lidar_state(self):
        self.lidar_sensor = None
        self.lidar_wp_mesh = None
        self._lidar_vertices_cache = None
        self._lidar_faces_cache = None
        self._lidar_vertex_tensor = None
        self._lidar_distances_cache = None
        self._lidar_cache_valid = False
        self._ray_dirs_sensor_frame = None

    @staticmethod
    def _quat_wxyz_to_xyzw(quat: torch.Tensor) -> torch.Tensor:
        if len(quat.shape) == 1:
            return torch.stack([quat[1], quat[2], quat[3], quat[0]])
        return torch.stack(
            [
                quat[:, 1],
                quat[:, 2],
                quat[:, 3],
                quat[:, 0],
            ],
            dim=1,
        )

    @staticmethod
    def _build_ground_mesh(half_extent):
        extent = float(half_extent)
        vertices = np.array(
            [
                [-extent, -extent, 0.0],
                [extent, -extent, 0.0],
                [extent, extent, 0.0],
                [-extent, extent, 0.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        return vertices, faces

    @staticmethod
    def _build_box_mesh(center_xyz, size_xyz):
        cx, cy, cz = center_xyz
        sx, sy, sz = size_xyz
        hx = 0.5 * float(sx)
        hy = 0.5 * float(sy)
        hz = 0.5 * float(sz)

        vertices = np.array(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float32,
        )

        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [1, 5, 6],
                [1, 6, 2],
                [2, 6, 7],
                [2, 7, 3],
                [3, 7, 4],
                [3, 4, 0],
            ],
            dtype=np.int32,
        )
        return vertices, faces

    def _create_warp_mesh_from_vertices_faces(self, vertices, faces):
        vertex_tensor = torch.tensor(
            vertices, device=self.device, requires_grad=False, dtype=torch.float32
        )
        self._lidar_vertex_tensor = vertex_tensor

        vertex_vec3_array = wp.from_torch(vertex_tensor, dtype=wp.vec3)
        face_indices = wp.from_numpy(faces.flatten(), dtype=wp.int32, device=self.wp_device)
        mesh = wp.Mesh(points=vertex_vec3_array, indices=face_indices)
        return mesh, wp.array([mesh.id], dtype=wp.uint64, device=self.wp_device)

    def _create_lidar_env_data(self):
        vertices, faces, mesh_ids = self.terrain.build(self)
        sensor_pos_tensor = self.base_init_pos.view(1, 3).repeat(
            self.num_envs, 1
        ) + self.lidar_sensor_translation.view(1, 3)
        sensor_quat_tensor = self._quat_wxyz_to_xyzw(self.base_init_quat.view(1, 4)).repeat(
            self.num_envs, 1
        )

        return {
            "num_envs": self.num_envs,
            "sensor_pos_tensor": sensor_pos_tensor,
            "sensor_quat_tensor": sensor_quat_tensor,
            "vertices": vertices,
            "faces": faces,
            "mesh_ids": mesh_ids,
        }

    def _setup_lidar_sensor(self):
        try:
            wp.init()
            env_data = self._create_lidar_env_data()

            config = LidarConfig(
                sensor_type=self.lidar_cfg["type"],
                num_rays=self.lidar_cfg.get("num_rays", 20_000),
                horizontal_fov_deg=float(self.lidar_cfg.get("horizontal_fov_deg", 360.0)),
                vertical_fov_deg_min=self.lidar_vertical_fov_deg_min,
                vertical_fov_deg_max=self.lidar_vertical_fov_deg_max,
                update_frequency_hz=self.lidar_update_frequency_hz,
                max_range=self.lidar_sensor_max_range_m,
                no_hit_value=max(
                    1000.0, self.no_hit_threshold, self.lidar_sensor_max_range_m + 1.0
                ),
            )
            self.lidar_sensor = LidarSensor(
                num_envs=self.num_envs,
                mesh_ids=env_data["mesh_ids"],
                sensor_pos_tensor=env_data["sensor_pos_tensor"],
                sensor_quat_tensor=env_data["sensor_quat_tensor"],
                config=config,
                device=self.device,
            )
        except Exception as exc:
            raise RuntimeError(f"[HoverEnv] failed to initialize lidar sensor: {exc}") from exc

    def _compute_lidar_sensor_pose(self):
        base_rot = quat_to_R(self.base_quat)
        sensor_offset = self.lidar_sensor_translation.view(1, 3, 1).expand(self.num_envs, -1, -1)
        sensor_pos = self.base_pos + torch.bmm(base_rot, sensor_offset).squeeze(-1)
        sensor_quat = self._quat_wxyz_to_xyzw(self.base_quat)
        return sensor_pos, sensor_quat

    def _invalidate_lidar_scan_cache(self):
        self._lidar_cache_valid = False
        self._lidar_distances_cache = None

    def _has_lidar_scan_cache(self):
        return bool(getattr(self, "_lidar_cache_valid", False))

    def _refresh_lidar_scan(self, env_ids=None):
        if self.lidar_sensor is None:
            return None, None

        sensor_pos, sensor_quat = self._compute_lidar_sensor_pose()
        self.lidar_sensor.lidar_positions_tensor[:] = sensor_pos
        self.lidar_sensor.lidar_quat_tensor[:] = sensor_quat

        # Reset scans consume zero simulated time. Early termination may
        # shorten a control period, so use the actual physics clock.
        previous = getattr(self, "_scan_step", self.global_step_counter)
        self.lidar_sensor.env_dt = (self.global_step_counter - previous) * self.dt
        self._scan_step = self.global_step_counter
        point_cloud, distances = self.lidar_sensor.update(env_ids)

        dist_tensor = distances
        if dist_tensor.dim() == 4:
            dist_tensor = dist_tensor[:, 0, :, :]
        elif dist_tensor.dim() == 3 and dist_tensor.shape[1] == 1:
            dist_tensor = dist_tensor[:, 0, :]
        elif dist_tensor.dim() == 1:
            dist_tensor = dist_tensor.reshape(self.num_envs, -1)
        elif dist_tensor.dim() > 3:
            dist_tensor = dist_tensor.reshape(self.num_envs, -1)

        self._lidar_distances_cache = dist_tensor
        self._lidar_cache_valid = env_ids is None
        return point_cloud, dist_tensor

    def _reshape_lidar_distances_to_flat(self, dist: torch.Tensor) -> torch.Tensor:
        if dist.dim() == 4:
            dist = dist[:, 0, :, :]
        if dist.dim() == 3:
            dist = dist.reshape(self.num_envs, -1)
        elif dist.dim() != 2:
            dist = dist.reshape(self.num_envs, -1)
        return dist

    def _get_ray_dirs_sensor_frame_from_sensor(self) -> torch.Tensor:
        if self.lidar_sensor is None or not hasattr(self.lidar_sensor, "ray_vectors"):
            raise RuntimeError("Lidar sensor ray vectors are unavailable.")
        ray_vectors = wp.to_torch(self.lidar_sensor.ray_vectors)
        if ray_vectors.dim() < 2:
            raise RuntimeError(f"Invalid lidar ray_vectors shape: {tuple(ray_vectors.shape)}.")
        dirs = ray_vectors.reshape(-1, 3).to(device=self.device, dtype=torch.float32)
        norms = torch.norm(dirs, dim=1, keepdim=True).clamp(min=1e-6)
        return dirs / norms

    def _allocate_lidar_history_buffers(self, num_rays: int):
        self.lidar_num_rays = max(1, int(num_rays))
        self._lidar_hist_ranges = torch.zeros(
            self.num_envs,
            self.history_k,
            self.lidar_num_rays,
            device=self.device,
            dtype=torch.float32,
        )
        self._lidar_hist_sensor_pos = torch.zeros(
            self.num_envs,
            self.history_k,
            3,
            device=self.device,
            dtype=torch.float32,
        )
        self._lidar_hist_sensor_quat = torch.zeros(
            self.num_envs,
            self.history_k,
            4,
            device=self.device,
            dtype=torch.float32,
        )
        self._lidar_hist_valid = torch.zeros(
            self.num_envs,
            self.history_k,
            device=self.device,
            dtype=torch.bool,
        )
        self._lidar_hist_head = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        if abs(self.lidar_sensor.update_dt - self.history_sample_interval * self.dt) > 1e-8:
            raise ValueError("History frequency must match the lidar scan frequency")
        if self.history_sample_interval % self.hold_steps:
            raise ValueError("Lidar period must be a multiple of the policy step")
        self._ray_capacity = self.history_k + 1
        self._saved_phase = None
        self._last_history_step = None
        self._lidar_hist_ray_dirs = torch.zeros(
            self._ray_capacity,
            self.lidar_num_rays,
            3,
            device=self.device,
            dtype=torch.float32,
        )
        self._lidar_hist_ray_valid = torch.zeros(
            self._ray_capacity, device=self.device, dtype=torch.bool
        )
        self._lidar_hist_ray_ref = torch.zeros(
            self.num_envs,
            self.history_k,
            device=self.device,
            dtype=torch.int32,
        )

    def _initialize_lidar_runtime_buffers(self):
        if self.lidar_sensor is None:
            return
        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan()
            if self.base_pos.is_cuda:
                self.lidar_sensor.capture()

        dist_flat = self._reshape_lidar_distances_to_flat(self._lidar_distances_cache)
        ray_dirs = self._get_ray_dirs_sensor_frame_from_sensor()
        num_rays = int(dist_flat.shape[1])
        if int(ray_dirs.shape[0]) != num_rays:
            raise RuntimeError(
                f"Lidar ray count mismatch: distances={num_rays}, ray_dirs={int(ray_dirs.shape[0])}."
            )
        self._ray_dirs_sensor_frame = ray_dirs
        self._allocate_lidar_history_buffers(num_rays)

    def _ensure_lidar_runtime_buffers(self):
        if (
            getattr(self, "_lidar_hist_ranges", None) is None
            or int(getattr(self, "lidar_num_rays", 0)) <= 0
        ):
            self._initialize_lidar_runtime_buffers()

    def _get_lidar_distances(self) -> torch.Tensor:
        if self.lidar_sensor is None:
            raise RuntimeError(
                "Lidar sensor is required but not initialized. "
                "Training requires simulated lidar ranges."
            )

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan()

        dist = self._lidar_distances_cache
        # Task-level near-field range used by legacy flat-distance consumers.
        dist = torch.nan_to_num(
            dist,
            nan=self.lidar_task_range_m,
            posinf=self.lidar_task_range_m,
            neginf=0.0,
        )
        dist = dist.clamp(0.0, self.lidar_task_range_m)
        return self._reshape_lidar_distances_to_flat(dist)

    def _get_lidar_min_distance_m(self) -> torch.Tensor:
        if self.lidar_sensor is None:
            return torch.full(
                (self.num_envs,), float("inf"), device=self.device, dtype=torch.float32
            )
        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan()
        dist = self._reshape_lidar_distances_to_flat(self._lidar_distances_cache)
        dist = torch.nan_to_num(
            dist,
            nan=self.lidar_sensor_max_range_m,
            posinf=self.lidar_sensor_max_range_m,
            neginf=0.0,
        )
        dist = dist.clamp(0.0, self.lidar_sensor_max_range_m)
        return dist.amin(dim=1)

    @staticmethod
    def _quat_xyzw_to_rotmat(quat_xyzw: torch.Tensor) -> torch.Tensor:
        quat_xyzw = quat_xyzw / torch.norm(quat_xyzw, dim=-1, keepdim=True).clamp(min=1e-6)
        x, y, z, w = quat_xyzw.unbind(dim=-1)
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        rot = torch.stack(
            (
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy - wz),
                2.0 * (xz + wy),
                2.0 * (xy + wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz - wx),
                2.0 * (xz - wy),
                2.0 * (yz + wx),
                1.0 - 2.0 * (xx + yy),
            ),
            dim=-1,
        )
        return rot.reshape(*quat_xyzw.shape[:-1], 3, 3)

    def _vectors_to_sector_idx_body(self, vectors_body: torch.Tensor) -> torch.Tensor:
        x = vectors_body[:, 0]
        y = vectors_body[:, 1]
        z = vectors_body[:, 2]
        az = torch.atan2(y, x)
        el = torch.atan2(z, torch.sqrt(x * x + y * y).clamp(min=1e-6))

        az_idx = torch.floor((az + torch.pi) / (2.0 * torch.pi) * self.sector_az_bins).long()
        az_idx = torch.remainder(az_idx, self.sector_az_bins)
        el_idx = torch.floor((el + torch.pi * 0.5) / torch.pi * self.sector_el_bins).long()
        el_idx = torch.clamp(el_idx, 0, self.sector_el_bins - 1)
        return az_idx * self.sector_el_bins + el_idx

    def _reduce_sector_distances(
        self,
        flat_idx_all: torch.Tensor,
        endpoint_dist_flat: torch.Tensor,
        hit_flat: torch.Tensor,
        batch_size: int,
        num_sectors: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce per-ray distances into per-sector unknown/max and nearest/min tensors."""
        d_unknown = torch.zeros((batch_size, num_sectors), device=self.device, dtype=torch.float32)
        d_near = torch.full(
            (batch_size, num_sectors),
            float("inf"),
            device=self.device,
            dtype=torch.float32,
        )

        flat_idx_all = flat_idx_all.to(torch.long)
        endpoint_dist_flat = endpoint_dist_flat.to(torch.float32)
        hit_flat = hit_flat.to(torch.bool)

        d_unknown.view(-1).scatter_reduce_(
            0,
            flat_idx_all,
            endpoint_dist_flat,
            reduce="amax",
            include_self=True,
        )

        if bool(hit_flat.any().item()):
            d_near.view(-1).scatter_reduce_(
                0,
                flat_idx_all[hit_flat],
                endpoint_dist_flat[hit_flat],
                reduce="amin",
                include_self=True,
            )
        return d_unknown, d_near

    def _compute_history_endpoints_body(
        self,
        hist_ranges: torch.Tensor,
        hist_pos: torch.Tensor,
        hist_quat_xyzw: torch.Tensor,
        hist_ray_dirs: torch.Tensor,
        curr_pos: torch.Tensor,
        curr_rot_t: torch.Tensor,
        *,
        no_hit_threshold: float | None = None,
        distance_cap_m: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert history lidar hits into episode-frame endpoints.

        Inputs are batched by history-slot pairs:
          hist_ranges    [S, R]
          hist_pos       [S, 3]
          hist_quat_xyzw [S, 4]
          hist_ray_dirs  [S, R, 3]
          curr_pos       [S, 3]
          curr_rot_t     [S, 3, 3] (world->episode)
        """
        if no_hit_threshold is None:
            no_hit_threshold = float(self.no_hit_threshold)
        else:
            no_hit_threshold = float(no_hit_threshold)
        if distance_cap_m is None:
            distance_cap_m = float(self.distance_cap_m)
        else:
            distance_cap_m = float(distance_cap_m)

        hist_ranges = torch.nan_to_num(
            hist_ranges.to(torch.float32),
            nan=no_hit_threshold,
            posinf=no_hit_threshold,
            neginf=0.0,
        ).clamp(0.0, no_hit_threshold)
        hist_pos = hist_pos.to(torch.float32)
        hist_quat_xyzw = hist_quat_xyzw.to(torch.float32)
        hist_ray_dirs = hist_ray_dirs.to(torch.float32)
        curr_pos = curr_pos.to(torch.float32)
        curr_rot_t = curr_rot_t.to(torch.float32)

        hist_rot = self._quat_xyzw_to_rotmat(hist_quat_xyzw)
        ray_world = torch.einsum("sij,srj->sri", hist_rot, hist_ray_dirs)
        ray_body = torch.einsum("sij,srj->sri", curr_rot_t, ray_world)
        offset_body = torch.einsum("sij,sj->si", curr_rot_t, hist_pos - curr_pos)

        hit_mask = hist_ranges < no_hit_threshold
        obs_depth = torch.where(
            hit_mask,
            hist_ranges,  # Reproject actual hits before clipping the feature.
            torch.full_like(hist_ranges, distance_cap_m),
        )
        endpoint_body = offset_body.unsqueeze(1) + ray_body * obs_depth.unsqueeze(2)
        endpoint_dist = torch.norm(endpoint_body, dim=2).clamp(0.0, distance_cap_m)
        return endpoint_body, endpoint_dist, hit_mask

    def _gather_single_env_history_batch(self, env_id: int):
        """Gather valid history tensors for one env, ready for shared geometry path."""
        if env_id < 0 or env_id >= int(getattr(self, "num_envs", 0)):
            return None
        if getattr(self, "_lidar_hist_valid", None) is None:
            return None
        if getattr(self, "_lidar_hist_ray_ref", None) is None:
            return None
        if getattr(self, "_lidar_hist_ray_valid", None) is None:
            return None
        if getattr(self, "_lidar_hist_ranges", None) is None:
            return None
        if getattr(self, "_lidar_hist_sensor_pos", None) is None:
            return None
        if getattr(self, "_lidar_hist_sensor_quat", None) is None:
            return None
        if getattr(self, "_lidar_hist_ray_dirs", None) is None:
            return None

        total_rays = int(getattr(self, "lidar_num_rays", 0))
        if total_rays <= 0:
            return None

        hist_valid = self._lidar_hist_valid[env_id]
        hist_slots = torch.nonzero(hist_valid, as_tuple=False).flatten()
        if hist_slots.numel() == 0:
            return None

        ray_ref = self._lidar_hist_ray_ref[env_id, hist_slots].to(torch.long)
        slot_valid = self._lidar_hist_ray_valid[ray_ref]
        if not bool(slot_valid.any().item()):
            return None

        hist_slots = hist_slots[slot_valid]
        ray_ref = ray_ref[slot_valid]
        if hist_slots.numel() == 0:
            return None

        count = int(hist_slots.numel())
        curr_pos = self.base_pos[env_id].to(torch.float32).view(1, 3).expand(count, 3)
        curr_rot_t = self.local_to_world[env_id].T.expand(count, 3, 3)

        return {
            "hist_ranges": self._lidar_hist_ranges[env_id, hist_slots, :total_rays],
            "hist_pos": self._lidar_hist_sensor_pos[env_id, hist_slots],
            "hist_quat_xyzw": self._lidar_hist_sensor_quat[env_id, hist_slots],
            "hist_ray_dirs": self._lidar_hist_ray_dirs[ray_ref, :total_rays],
            "curr_pos": curr_pos,
            "curr_rot_t": curr_rot_t,
            "hist_slots": hist_slots,
        }

    def _compute_single_env_history_sector_debug(
        self,
        env_id: int = 0,
        include_world_points: bool = True,
    ):
        """Compute single-env history + sector-nearest debug bundle from the same reduction path."""
        if env_id < 0 or env_id >= int(getattr(self, "num_envs", 0)):
            return None
        if not hasattr(self, "_gather_single_env_history_batch"):
            return None
        if not hasattr(self, "_compute_history_endpoints_body"):
            return None

        batch = self._gather_single_env_history_batch(env_id)
        if batch is None:
            return None

        endpoint_body, endpoint_dist, hit_mask = self._compute_history_endpoints_body(
            hist_ranges=batch["hist_ranges"],
            hist_pos=batch["hist_pos"],
            hist_quat_xyzw=batch["hist_quat_xyzw"],
            hist_ray_dirs=batch["hist_ray_dirs"],
            curr_pos=batch["curr_pos"],
            curr_rot_t=batch["curr_rot_t"],
        )
        if endpoint_body.numel() == 0:
            return None

        num_sectors = int(self.sector_az_bins) * int(self.sector_el_bins)
        sector_idx = self._vectors_to_sector_idx_body(endpoint_body.reshape(-1, 3)).reshape_as(
            endpoint_dist
        )

        flat_idx_all = sector_idx.reshape(-1)
        endpoint_dist_flat = endpoint_dist.reshape(-1)
        hit_flat = hit_mask.reshape(-1)

        d_unknown_2d, d_near_2d = self._reduce_sector_distances(
            flat_idx_all=flat_idx_all,
            endpoint_dist_flat=endpoint_dist_flat,
            hit_flat=hit_flat,
            batch_size=1,
            num_sectors=num_sectors,
        )
        d_unknown = d_unknown_2d.squeeze(0)
        d_near = d_near_2d.squeeze(0)
        has_hit = torch.isfinite(d_near)

        values = torch.where(
            has_hit,
            d_near.clamp(0.0, float(self.distance_cap_m)),
            float(self.unknown_base) - d_unknown.clamp(0.0, float(self.distance_cap_m)),
        ).clamp(0.0, float(self.unknown_base))

        idx_hit = flat_idx_all[hit_flat]
        dist_hit = endpoint_dist_flat[hit_flat]
        pts_hit = endpoint_body.reshape(-1, 3)[hit_flat]

        if idx_hit.numel() > 0:
            order = torch.argsort(dist_hit, stable=True)
            idx_sorted = idx_hit[order].to(torch.long)
            pts_sorted = pts_hit[order]
            sorted_len = int(idx_sorted.numel())
            rank = torch.arange(sorted_len, device=self.device, dtype=torch.long)
            first_rank = torch.full(
                (num_sectors,), sorted_len, device=self.device, dtype=torch.long
            )
            first_rank.scatter_reduce_(
                0,
                idx_sorted,
                rank,
                reduce="amin",
                include_self=True,
            )
            has_nearest = first_rank < sorted_len
            nearest_sector_idx = torch.nonzero(has_nearest, as_tuple=False).flatten()
            nearest_points_body = pts_sorted[first_rank[has_nearest]]
        else:
            nearest_sector_idx = torch.zeros((0,), device=self.device, dtype=torch.long)
            nearest_points_body = torch.zeros((0, 3), device=self.device, dtype=torch.float32)

        nearest_points_world = None
        if include_world_points:
            curr_pos = self.base_pos[env_id].to(torch.float32)
            curr_rot = self.local_to_world[env_id]
            nearest_points_world = torch.matmul(
                nearest_points_body, curr_rot.transpose(0, 1)
            ) + curr_pos.view(1, 3)

        return {
            "endpoint_body": endpoint_body,
            "endpoint_dist": endpoint_dist,
            "hit_mask": hit_mask,
            "sector_idx": sector_idx,
            "d_near": d_near,
            "has_hit": has_hit,
            "sector_values": values,
            "nearest_points_body": nearest_points_body,
            "nearest_sector_idx": nearest_sector_idx,
            "nearest_points_world": nearest_points_world,
        }

    def _push_lidar_history_if_sample_tick(self):
        if self.lidar_sensor is None:
            return
        last = self._last_history_step
        regular = last is None or self.global_step_counter - last >= self.history_sample_interval
        if regular:
            env_ids = torch.arange(self.num_envs, device=self.device)
            self._last_history_step = self.global_step_counter
        else:
            env_ids = (~self._lidar_hist_valid.any(dim=1)).nonzero().flatten()
            if not len(env_ids):
                return
        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan(None if regular else env_ids)
        dist = self._reshape_lidar_distances_to_flat(self._lidar_distances_cache)
        if not regular:
            dist = dist.index_select(0, env_ids)
        dist = torch.nan_to_num(
            dist, nan=self.no_hit_threshold, posinf=self.no_hit_threshold, neginf=0.0
        ).clamp_(0, self.no_hit_threshold)
        head = self._lidar_hist_head[env_ids].long()
        # At most one distinct scan pattern per sensor interval. Reset scans
        # within that interval use the same immutable snapshot of the rays.
        phase = self.global_step_counter // self.history_sample_interval
        ray_slot = phase % self._ray_capacity
        if phase != getattr(self, "_saved_phase", None):
            self._saved_phase = phase
            self._ray_dirs_sensor_frame = self._get_ray_dirs_sensor_frame_from_sensor()
            self._lidar_hist_ray_dirs[ray_slot] = self._ray_dirs_sensor_frame
            self._lidar_hist_ray_valid[ray_slot] = True
        self._lidar_hist_ranges[env_ids, head] = dist
        self._lidar_hist_sensor_pos[env_ids, head] = self.lidar_sensor.lidar_positions_tensor[
            env_ids
        ]
        self._lidar_hist_sensor_quat[env_ids, head] = self.lidar_sensor.lidar_quat_tensor[env_ids]
        self._lidar_hist_ray_ref[env_ids, head] = ray_slot
        self._lidar_hist_valid[env_ids, head] = True
        self._lidar_hist_head[env_ids] = ((head + 1) % self.history_k).int()

    def _project_cuda(self, curr_rot_t, curr_pos):
        # Compose the rigid transform once per scan instead of twice per ray.
        rot = curr_rot_t[:, None]
        rotations = rot @ self._quat_xyzw_to_rotmat(self._lidar_hist_sensor_quat)
        offsets = (rot @ (self._lidar_hist_sensor_pos - curr_pos[:, None]).unsqueeze(-1)).squeeze(
            -1
        )
        refs = self._lidar_hist_ray_ref
        valid = self._lidar_hist_valid & self._lidar_hist_ray_valid[refs.long()]
        refs = refs.masked_fill(~valid, -1)
        far = curr_pos.new_zeros((self.num_envs, self.sector_az_bins * self.sector_el_bins))
        near = torch.full_like(far, float("inf"))
        wp.launch(
            project_history,
            dim=tuple(self._lidar_hist_ranges.shape),
            inputs=[
                wp.from_torch(self._lidar_hist_ranges),
                wp.from_torch(self._lidar_hist_ray_dirs, dtype=wp.vec3),
                wp.from_torch(refs),
                wp.from_torch(rotations, dtype=wp.mat33),
                wp.from_torch(offsets, dtype=wp.vec3),
                float(self.no_hit_threshold),
                float(self.distance_cap_m),
                wp.from_torch(near),
                wp.from_torch(far),
            ],
            device=str(curr_pos.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream(curr_pos.device)),
        )
        return torch.where(torch.isfinite(near), near, self.unknown_base - far).clamp_(
            0, self.unknown_base
        )

    def _get_lidar_sector_features(self) -> torch.Tensor:
        if self.lidar_sensor is None:
            raise RuntimeError("Lidar sensor is required for sector representation.")
        self._ensure_lidar_runtime_buffers()
        self._push_lidar_history_if_sample_tick()

        num_sectors = self.sector_az_bins * self.sector_el_bins
        sector_obs = torch.full(
            (self.num_envs, num_sectors),
            fill_value=float(self.unknown_base),
            device=self.device,
            dtype=torch.float32,
        )
        total_rays = int(getattr(self, "lidar_num_rays", 0))
        if total_rays <= 0:
            return sector_obs

        distance_cap_m = float(self.distance_cap_m)
        no_hit_threshold = float(self.no_hit_threshold)
        # Chunk envs to keep memory bounded while vectorizing env x history work.
        env_chunk_size = max(1, int(getattr(self, "lidar_env_chunk_size", 256)))
        curr_pos = self.base_pos.to(torch.float32)
        curr_rot_t = self.local_to_world.mT

        if curr_pos.is_cuda:
            return self._project_cuda(curr_rot_t, curr_pos)
        for env_start in range(0, self.num_envs, env_chunk_size):
            env_end = min(self.num_envs, env_start + env_chunk_size)
            env_slice = slice(env_start, env_end)
            chunk_envs = env_end - env_start

            hist_valid = self._lidar_hist_valid[env_slice]
            ray_ref = self._lidar_hist_ray_ref[env_slice].to(torch.long)
            # A history slot is usable only when both the slot and referenced ray pattern are valid.
            slot_valid = hist_valid & self._lidar_hist_ray_valid[ray_ref]

            slot_pairs = torch.nonzero(slot_valid, as_tuple=False)
            if slot_pairs.numel() == 0:
                continue

            e_local = slot_pairs[:, 0]
            hist_idx = slot_pairs[:, 1]
            e_global = e_local + env_start

            ray_slot = ray_ref[e_local, hist_idx]
            endpoint_body, endpoint_dist, hit_mask = self._compute_history_endpoints_body(
                hist_ranges=self._lidar_hist_ranges[e_global, hist_idx, :total_rays],
                hist_pos=self._lidar_hist_sensor_pos[e_global, hist_idx],
                hist_quat_xyzw=self._lidar_hist_sensor_quat[e_global, hist_idx],
                hist_ray_dirs=self._lidar_hist_ray_dirs[ray_slot, :total_rays],
                curr_pos=curr_pos[e_global],
                curr_rot_t=curr_rot_t[e_global],
                no_hit_threshold=no_hit_threshold,
                distance_cap_m=distance_cap_m,
            )
            idx_all = self._vectors_to_sector_idx_body(endpoint_body.reshape(-1, 3)).reshape_as(
                endpoint_dist
            )
            # Flattened index for 2D scatter: env_local * num_sectors + sector_idx.
            flat_idx_all = (e_local.unsqueeze(1) * num_sectors + idx_all).reshape(-1)
            endpoint_dist_flat = endpoint_dist.reshape(-1)
            hit_sel = hit_mask.reshape(-1)
            d_unknown, d_near = self._reduce_sector_distances(
                flat_idx_all=flat_idx_all,
                endpoint_dist_flat=endpoint_dist_flat,
                hit_flat=hit_sel,
                batch_size=chunk_envs,
                num_sectors=num_sectors,
            )

            has_hit = torch.isfinite(d_near)
            values = torch.where(
                has_hit,
                d_near.clamp(0.0, distance_cap_m),
                self.unknown_base - d_unknown.clamp(0.0, distance_cap_m),
            )
            sector_obs[env_slice] = values.clamp(0.0, self.unknown_base)

        return sector_obs

    def _update_and_visualize_lidar(self):
        if self.lidar_sensor is None:
            return

        if not self._has_lidar_scan_cache():
            self._refresh_lidar_scan()
