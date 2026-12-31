import torch
from tensordict import TensorDict

from envs.geom import inv_quat, transform_quat_by_quat
from point_rl.spec import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, LIDAR_DIM, STATE_DIM


class ObsSpec:
    """Observation spec with a `.zero()` API compatible with point_rl."""

    def __init__(
        self,
        num_envs: int,
        lidar_sector_dim: int = LIDAR_DIM,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.lidar_sector_dim = lidar_sector_dim
        self.device = device

    def zero(self, device: str = None) -> TensorDict:
        target_device = device if device is not None else self.device
        lidar_zeros = torch.zeros(
            self.num_envs,
            self.lidar_sector_dim,
            dtype=torch.float32,
            device=target_device,
        )
        return TensorDict(
            {
                ("observation", "state"): torch.zeros(
                    self.num_envs, STATE_DIM, dtype=torch.float32, device=target_device
                ),
                ("observation", "lidar"): lidar_zeros,
                ("observation", "history"): torch.zeros(
                    self.num_envs,
                    HISTORY_LEN,
                    self.lidar_sector_dim + STATE_DIM + 1,
                    device=target_device,
                ),
            },
            batch_size=self.num_envs,
        )


class ActionSpec:
    """Action spec with minimal indexing API needed by point_rl."""

    def __init__(self, num_envs: int, action_dim: int = ACTION_DIM):
        self.num_envs = num_envs
        self.action_dim = action_dim

    def __getitem__(self, key):
        if key == "action" or key == "action_normalized":

            class _Spec:
                shape = (self.action_dim,)

            return _Spec()
        raise KeyError(key)

    @property
    def shape(self):
        return (self.num_envs, self.action_dim)


class ObservationMixin:
    def _boundary_ranges(self):
        """Distance to the flight limits along local +X, +Y, -X and -Y."""
        if not self.termination_cfg["world_boundary"]["enable"]:
            return self.base_pos.new_ones((self.num_envs, 4))
        axes = self.local_to_world[:, :2, :2]
        directions = torch.cat((axes, -axes), dim=2)
        xy = self.base_pos[:, :2]
        to_max = (self.xy_max - xy).unsqueeze(-1)
        to_min = (xy - self.xy_min).unsqueeze(-1)
        gaps = torch.where(directions >= 0, to_max, to_min)
        ranges = (gaps / directions.abs().clamp_min(1e-7)).amin(1)
        return (ranges / self.distance_cap_m).clamp(0, 1)

    def _build_state_obs(self) -> torch.Tensor:
        world_to_local = self.local_to_world.mT
        rel = (world_to_local @ self.rel_pos.unsqueeze(-1)).squeeze(-1)
        velocity = (world_to_local @ self.base_lin_vel.unsqueeze(-1)).squeeze(-1)
        attitude = transform_quat_by_quat(self.base_quat, inv_quat(self.frame_quat))
        attitude = torch.where(attitude[:, :1] < 0, -attitude, attitude)
        previous = torch.nn.functional.pad(self.last_actions, (0, 4 - self.num_actions))
        scaled = torch.cat((rel[:, :2] / self.state_xy_norm, rel[:, 2:] / self.state_z_norm), 1)
        return torch.cat(
            (
                torch.nn.functional.normalize(rel[:, :2], dim=1, eps=1e-6),
                velocity * self.state_vel_scale,
                attitude,
                self.base_pos[:, 2:3] / self.state_z_norm,
                previous,
                self._boundary_ranges(),
                scaled.clamp(-1, 1),
            ),
            dim=1,
        )

    def _policy_history(self, state, lidar):
        # Five strictly previous observations, separated by 100 ms. Keep all
        # 50 Hz ticks so offsets stay exact even between sensor updates.
        bank = self._policy_frames
        tick = self.global_step_counter // self.hold_steps
        slot = tick % bank.size(1)
        bank[:, slot, :STATE_DIM] = state
        bank[:, slot, STATE_DIM:-1] = lidar
        bank[:, slot, -1] = 1
        indices = (slot - self._policy_lags) % bank.size(1)
        return bank.index_select(1, indices)

    def _build_obs_tensordict(self) -> TensorDict:
        lidar_obs = self._get_lidar_sector_features()
        if self.obs_cfg.get("scale_lidar", False):
            lidar_obs = lidar_obs / self.unknown_base
        state_obs = self._build_state_obs()
        history = self._policy_history(state_obs, lidar_obs)

        return TensorDict(
            {
                ("observation", "state"): state_obs,
                ("observation", "lidar"): lidar_obs,
                ("observation", "history"): history,
            },
            batch_size=self.num_envs,
        )

    def _validate_step_tensordict(self, td: TensorDict, n_envs: int):
        lidar_shape = (n_envs, self.lidar_sector_dim)
        required_keys = {
            ("next", "observation", "state"): (n_envs, STATE_DIM),
            ("next", "observation", "lidar"): lidar_shape,
            ("next", "observation", "history"): (n_envs, HISTORY_LEN, HISTORY_DIM),
            ("next", "reward"): (n_envs, 1),
            ("next", "done"): (n_envs, 1),
            ("next", "terminated"): (n_envs, 1),
            ("next", "truncated"): (n_envs, 1),
        }

        for key, expected_shape in required_keys.items():
            try:
                actual = td.get(key)
            except Exception as exc:
                raise RuntimeError(f"[step] Missing required key: {'.'.join(key)}") from exc

            if actual.shape != expected_shape:
                raise RuntimeError(
                    f"[step] Shape mismatch for {'.'.join(key)}: expected {expected_shape}, got {actual.shape}"
                )
