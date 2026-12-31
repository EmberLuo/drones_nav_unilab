"""Shared map, independent resets, static mesh and interior sampling."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from envs.hover_env import HoverEnv
from envs.scenario.terrain import (
    BALL,
    BEAMS,
    BOX,
    CONE,
    POSTS,
    Terrain,
    cone_distance,
    cone_mesh,
    generate_terrain,
)

device = os.getenv("TERRAIN_TEST_DEVICE", "cpu")
torch.manual_seed(81)
cfg = yaml.safe_load(Path("config/envs/navigation.yaml").read_text())["env_cfg"]
st = cfg["obstacles"]["static"]
scene = Terrain(
    SimpleNamespace(
        device=device,
        num_envs=4096,
        static_obs_cfg=st,
        episode_cfg=cfg["episode"],
        termination_cfg=cfg["termination"],
        static_collision_drone_radius=0.2,
    )
)
for seed in (0, 1, 2, 37, 48, 57, 99):
    k, c, s = generate_terrain(seed)
    assert [sum(k == kind) for kind in (BOX, BALL, CONE)] == [312, 35, 35]
    assert (abs(c[:, :2]) + s[:, :2] / 2 <= 20.00001).all()
    # Independent center/half-extent calculation for unequal footprints.
    gap = abs(c[:, None, :2] - c[None, :, :2]) - (s[:, None, :2] + s[None, :, :2]) / 2
    gap = gap[np.triu_indices(len(k), 1)]
    assert (gap.max(1) > -1e-5).all()
    separation = np.linalg.norm(gap.clip(0), axis=1)
    assert ((separation < 1e-5) | (separation > 1.00001)).all()
    assert (s[:POSTS, 2] == 20).all() and (c[:POSTS, 2] == 10).all()
    beams = s[POSTS : POSTS + BEAMS]
    assert (beams[:, 2] == 0.4).all() and (beams[:, :2].max(1) >= 2.4).all()
    assert (c[k == CONE, 2] == s[k == CONE, 2] / 2).all()
    assert ((c[k == BALL, 2] >= 0.5) & (c[k == BALL, 2] <= 2.5)).all()
    if seed:
        assert not np.array_equal(c, scene.geometry[1])
    else:
        for actual, expected in zip(scene.geometry, (k, c, s)):
            np.testing.assert_array_equal(actual, expected)
idx = torch.arange(4096, device=device)
p = scene.select(idx)
assert (p[:, :, :2].abs().amax(-1) <= 16.1).all()
assert (p[:, :, 2] >= 0.5).all() and (p[:, :, 2] <= 2.5).all()
assert ((p[:, 0] - p[:, 1]).norm(dim=-1) >= 12).all()
assert scene.distance(p).min() > 0.4
for end in p.unbind(1):
    assert end.unique(dim=0).shape[0] == 4096
# Independent segment/slab intersection against posts expanded by a square
# inscribed in the collision disk.
start = p[:, 0, None, :2]
delta = p[:, 1, None, :2] - start
center = scene.centers[:, :POSTS, :2]
half = scene.sizes[:, :POSTS, :2] / 2 + 0.2 / np.sqrt(2)
a = (center - half - start) / delta
b = (center + half - start) / delta
enter = torch.minimum(a, b).amax(-1).clamp_min(0)
leave = torch.maximum(a, b).amin(-1).clamp_max(1)
assert (enter < leave).any(1).all()
assert not torch.equal(p, scene.select(idx))
print("4096 distinct starts and goals, clearance", float(scene.distance(p).min()))
if device.startswith("cuda"):
    import time

    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(500):
        scene.select(idx)
    torch.cuda.synchronize()
    print("4096 endpoints ms/batch", (time.perf_counter() - t) * 2)
env = HoverEnv(4, cfg, cfg["observation"], cfg["reward"], cfg["command"], device=device)
env.reset()
mesh = env.lidar_wp_mesh
vertices = env._lidar_vertex_tensor.clone()
goals = env.commands.clone()
env.reset_idx(torch.tensor([0, 2], device=device))
assert torch.equal(env.commands[1::2], goals[1::2]) and not torch.equal(
    env.commands[::2], goals[::2]
)
assert mesh is env.lidar_wp_mesh
env._refresh_lidar_scan()
assert torch.equal(vertices, env._lidar_vertex_tensor)
assert env.terrain.distance(env.base_pos[:, None]).min() > 0.4
print("Shared scene and partial reset passed", device)
size = torch.tensor([2.0, 2.0, 2.0])
points = torch.tensor(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, -2.0],
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, -5.0],
    ]
)
torch.testing.assert_close(
    cone_distance(points, size),
    torch.tensor([0.0, 1.0, 1.0, 0.0, 1 / np.sqrt(5.0), 5.0], dtype=torch.float32),
)
np.testing.assert_allclose(cone_mesh(size.numpy()).bounds, [[-1, -1, -1], [1, 1, 1]])
