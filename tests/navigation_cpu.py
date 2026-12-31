"""Run with PYTHONPATH=. python tests/navigation_cpu.py from the repository root."""

from pathlib import Path

import numpy as np
import torch
import yaml
from tensordict import TensorDict

from envs.hover_env import HoverEnv
from envs.scenario.terrain import BOX
from point_rl.spec import STATE_DIM


def step(actions):
    return env.step(TensorDict({"action": actions}, batch_size=[5]))["next"]


torch.manual_seed(5)
np.random.seed(5)
cfg = yaml.safe_load(Path("config/envs/navigation.yaml").read_text())["env_cfg"]
env = HoverEnv(
    5,
    cfg,
    cfg["observation"],
    cfg["reward"],
    cfg["command"],
    show_viewer=False,
    device="cpu",
)
neutral = torch.full((5, 3), 0.5)
for sign in (1, -1):
    first = env.reset()["observation"]
    assert not first["history"].any()
    assert env._lidar_hist_valid.sum().item() == 5
    initial_pattern = env._get_ray_dirs_sensor_frame_from_sensor().clone()
    address = env.lidar_sensor.ray_vectors.ptr
    assert torch.isfinite(env._lidar_distances_cache).all()
    controls = neutral.clone()
    controls[1:4] += sign * torch.eye(3) * 0.025
    for _ in range(50 if sign == 1 else 25):
        result = step(controls)
        assert not result["done"].any()
        if _ == 24:
            frames = result["observation", "history"]
            assert frames[..., -1].all()
            assert torch.equal(frames[:, 0, :STATE_DIM], first["state"])
            assert torch.equal(frames[:, 0, STATE_DIM:-1], first["lidar"])
    assert address == env.lidar_sensor.ray_vectors.ptr
    assert not torch.equal(initial_pattern, env._get_ray_dirs_sensor_frame_from_sensor())
    assert env.base_lin_vel[0].norm() < 0.001
    local = (env.local_to_world.mT @ env.base_lin_vel.unsqueeze(-1)).squeeze(-1)
    assert (sign * local[1:4].diag() > 0.12).all(), local
    assert env.base_ang_vel[:, 2].abs().max() < 0.02
    assert env._lidar_hist_valid.all()

env.reset()
for _ in range(5):
    step(neutral)
old = env._lidar_hist_ray_dirs[env._lidar_hist_ray_ref[1].long()].clone()
env.commands[0] = env.base_pos[0]
partial = step(neutral)
assert partial["done"].sum() == 1
hist = partial["observation", "history"]
assert not hist[0].any() and hist[1, -1, -1] == 1
assert env.termination_reasons["target_reached"][0]
assert env._lidar_hist_valid[0].sum() == 1 and env._lidar_hist_valid[1].sum() == 2
assert torch.equal(old[:2], env._lidar_hist_ray_dirs[env._lidar_hist_ray_ref[1, :2].long()])
env.reset()
assert not env._check_static_obs_collision().any()
state_obs = env._build_state_obs()
assert state_obs.shape == (5, STATE_DIM)
scale = env.commands.new_tensor([env.state_xy_norm, env.state_xy_norm, env.state_z_norm])
assert torch.allclose(
    state_obs[:, -3:],
    ((env.local_to_world.mT @ env.rel_pos.unsqueeze(-1)).squeeze(-1) / scale).clamp(-1, 1),
)
assert not env._build_obs_tensordict()["observation", "history"].any()
goals = env.commands.clone()
assert not step(neutral)["done"].any()
assert torch.equal(goals, env.commands)
# Force one collision and one invalid control on the same tick as timeout.
pos = env.base_pos.clone()
posts = env.terrain.centers[0, env.terrain.geometry[0] == BOX]
pos[0] = posts[0]
pos[0, 2] = 1.5
env.drone.reset(torch.arange(5), pos, env.base_quat)
env.episode_length_buf[:] = env.max_episode_length - 1
controls = neutral.clone()
controls[1, 1] = float("nan")
out = step(controls)
assert env.termination_reasons["static_collision"][0]
assert out["terminated"].flatten().tolist() == [True, True, False, False, False]
assert torch.equal(out["terminated"], ~out["truncated"]) and out["done"].all()
assert env._lidar_hist_valid.sum() == 5
for _ in range(5):
    step(neutral)
assert env._lidar_hist_valid.sum() == 10
env.reset()
assert env._lidar_hist_valid.sum() == 5
print("Navigation CPU checks passed")
