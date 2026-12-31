"""Selected-row raycasts, frame invariance and per-policy-step accounting."""

import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp
import yaml
from tensordict import TensorDict

from envs.geom import quat_to_R, transform_quat_by_quat
from envs.hover_env import HoverEnv
from envs.lidar import cast_selected_rays
from envs.velocity import track_velocity

device = os.getenv("LIDAR_TEST_DEVICE", "cpu")
torch.manual_seed(36)
cfg = yaml.safe_load(Path("config/envs/navigation.yaml").read_text())["env_cfg"]
env = HoverEnv(4, cfg, cfg["observation"], cfg["reward"], cfg["command"], device=device)
env.reset()
sensor = env.lidar_sensor
assert sensor.lidar_tensor is None
assert (sensor.graph is not None) == env.base_pos.is_cuda
neutral = torch.full((4, 3), 0.5, device=device)


def step(actions):
    return env.step(TensorDict({"action": actions}, batch_size=[4]))["next"]


# At 20 ms reacquire only two non-contiguous reset rows, without changing
# the ray pattern, distances or history of the other environments.
ids = torch.tensor([1, 3], device=device)
address = sensor.ray_vectors.ptr
old_dist = sensor.lidar_dist_tensor.clone()
old_rays = env._lidar_hist_ray_dirs.clone()
old_ranges = env._lidar_hist_ranges.clone()
env.commands[ids] = env.base_pos[ids]
with patch.object(wp, "launch", wraps=wp.launch) as launches:
    result = step(neutral)
    dims = [
        c.kwargs["dim"]
        for c in launches.call_args_list
        if c.args and c.args[0] is cast_selected_rays
    ]
assert len(dims) == 1 and dims[0][0] == 2 and math.prod(dims[0]) == 2 * env.lidar_num_rays
assert torch.equal(old_dist[::2], sensor.lidar_dist_tensor[::2])
assert not torch.equal(old_dist[ids], sensor.lidar_dist_tensor[ids])
assert torch.equal(old_rays, env._lidar_hist_ray_dirs)
assert torch.equal(old_ranges[::2], env._lidar_hist_ranges[::2])
assert result["terminated"].flatten().tolist() == [False, True, False, True]
metrics = env.extras["episode"]
torch.testing.assert_close(metrics["duration_s"], torch.full_like(metrics["duration_s"], env.dt))
torch.testing.assert_close(
    metrics["rew_target_reached"] * metrics["duration_s"], torch.full((2,), 20.0, device=device)
)
assert (env.episode_length_buf[::2] == env.hold_steps).all()
assert (env.episode_length_buf[ids] == 0).all()
for _ in range(4):
    step(neutral)
assert address == sensor.ray_vectors.ptr
assert env._lidar_hist_valid.sum() == 8
assert not torch.equal(old_rays, env._lidar_hist_ray_dirs)
# The 100 ms graph replay must match a direct cast with the current rays.
full = sensor.lidar_dist_tensor.clone()
env._refresh_lidar_scan(torch.arange(4, device=device))
torch.testing.assert_close(sensor.lidar_dist_tensor, full)
# Independent PyTorch reprojection can differ at floating-point bin boundaries.
sectors = env._get_lidar_sector_features()
for i, row in enumerate(sectors):
    reference = env._compute_single_env_history_sector_debug(i)["sector_values"]
    assert ((row - reference).abs() > 1e-4).sum() <= 4

# Turning the whole experiment 90 degrees preserves all inputs, the local
# command and the reconstructed return despite a nonzero roll angle.
s = math.sqrt(0.5)
env.frame_quat[:] = neutral.new_tensor([[1, 0, 0, 0], [s, 0, 0, s]]).repeat(2, 1)
env.local_to_world = quat_to_R(env.frame_quat)
roll = neutral.new_tensor([[math.cos(0.1), math.sin(0.1), 0.0, 0.0]]).expand(4, -1)
env.base_quat = transform_quat_by_quat(roll, env.frame_quat)


def rotate(vector):
    return env.local_to_world @ neutral.new_tensor(vector)


env.base_pos = rotate([17.0, -12.0, 2.0])
env.rel_pos = rotate([-8.0, 4.0, -0.5])
env.base_lin_vel = rotate([0.5, -0.8, 0.1])
state = env._build_state_obs()
servo = track_velocity(neutral, env.base_lin_vel, env.base_quat, env.local_to_world)
ends, distances, _ = env._compute_history_endpoints_body(
    neutral.new_full((4, 1), 2.0),
    env.base_pos + rotate([-0.2, 0.1, 0.05]),
    env.base_quat[:, [1, 2, 3, 0]],
    neutral.new_tensor([[[0.8, 0.6, 0.0]]]).expand(4, 1, 3),
    env.base_pos,
    env.local_to_world.mT,
)
for value in (state, servo, ends, distances):
    torch.testing.assert_close(value[0], value[1], atol=3e-6, rtol=0)
torch.testing.assert_close(env._boundary_ranges()[0], neutral.new_tensor([0.2, 1.0, 1.0, 0.7]))

# Same gap, different closing speeds. A fast approach toward a more distant
# object may require braking even if the nearest object is receding.
env._step_distances = neutral.new_tensor([[0.6, 1.2]]).expand(4, -1)
env._closing_speed = neutral.new_tensor([[-2.0, 0.0], [0.0, 0.0], [1.0, 0.0], [-2.0, 4.0]])
cost = -env._reward_safety()
assert 0 < cost[0] == cost[1] < cost[2] < cost[3]
env.base_pos[:, 2] = neutral.new_tensor([0.3, 0.5, 3.5, 3.8])
torch.testing.assert_close(env._reward_height_penalty(), neutral.new_tensor([0.04, 0.0, 0.0, 0.09]))
# Changing physics resolution should preserve the integral over 20 ms.
for dt, steps in ((0.002, 10), (0.004, 5)):
    cfg["sim"]["dt"] = dt
    cfg["action"]["hold_steps"] = steps
    env = HoverEnv(4, cfg, cfg["observation"], cfg["reward"], cfg["command"], device=device)
    env.reset()
    cmd = neutral.clone()
    cmd[:, 0] += 0.25
    assert not step(cmd)["done"].any()
    expected = neutral.new_full((4,), -0.05 * 0.5 * 0.02)
    torch.testing.assert_close(env.episode_sums["smooth"], expected)
    step(cmd)
    torch.testing.assert_close(env.episode_sums["smooth"], expected)
print("Partial scan, reprojection, rotation, termination and reward tests passed", device)
