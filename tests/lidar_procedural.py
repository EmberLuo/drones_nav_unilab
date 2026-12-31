"""Check the procedural sweep and analytic distances independently of training."""

import math
import os

import torch
import warp as wp

from envs.lidar import LidarConfig, LidarSensor

wp.init()
device = os.environ.get("LIDAR_TEST_DEVICE", "cpu")

for bad in (
    {"sensor_type": "unknown"},
    {"num_rays": 0},
    {"num_rays": 1.5},
    {"vertical_fov_deg_min": -91.0},
    {"vertical_fov_deg_max": -8.0},
    {"horizontal_fov_deg": 361.0},
    {"update_frequency_hz": 0.0},
    {"max_range": 1000.0},
    {"no_hit_value": math.inf},
):
    try:
        LidarConfig(**bad)
    except ValueError:
        continue
    raise AssertionError(bad)

# Three perpendicular faces at x=5, y=4, z=3. The other directions are open.
vertices = []
indices = []
for axis, offset in enumerate((5.0, 4.0, 3.0)):
    start = len(vertices)
    for a, b in ((-20, -20), (-20, 20), (20, 20), (20, -20)):
        vertex = [a, b]
        vertex.insert(axis, offset)
        vertices.append(vertex)
    indices.extend(start + i for i in (0, 1, 2, 2, 3, 0))
mesh = wp.Mesh(
    points=wp.array(vertices, dtype=wp.vec3, device=device),
    indices=wp.array(indices, dtype=wp.int32, device=device),
)
mesh_ids = wp.array([mesh.id], dtype=wp.uint64, device=device)
s = math.sqrt(0.5)
# Identity, yaw +90, roll +90, pitch -90 (xyzw).
quats = torch.tensor([[0, 0, 0, 1], [0, 0, s, s], [s, 0, 0, s], [0, -s, 0, s]], device=device)
positions = torch.zeros((len(quats), 3), device=device)
if device.startswith("cuda"):
    torch.cuda.synchronize(device)


def make_sensor(cfg):
    return LidarSensor(len(quats), mesh_ids, positions, quats, cfg, device)


sensor = make_sensor(LidarConfig())
legacy = make_sensor(LidarConfig(sensor_type="mid360"))
assert legacy.num_rays == sensor.num_rays == 20_000
assert sensor.update_dt == 0.1 and sensor.lidar_tensor is None
assert sensor.directions.data_ptr() == sensor.ray_vectors.ptr
ptr = sensor.ray_vectors.ptr
rays = sensor.directions.clone()
assert torch.equal(rays, legacy.directions)
assert (rays.norm(dim=1) - 1).abs().max() < 1e-5
yaw = torch.rad2deg(torch.atan2(rays[:, 1], rays[:, 0]))
elevation = torch.rad2deg(torch.asin(rays[:, 2]))
for angles, low, high in ((yaw, -180, 180), (elevation, -7, 52)):
    assert low - 1e-5 <= angles.min() < low + 0.1
    assert high - 0.1 < angles.max() <= high + 1e-5
    assert (torch.histc(angles, bins=20, min=low, max=high) - 1000).abs().max() < 10

sensor.update()
sensor.capture()
sensor.env_dt = 0.06
sensor.update(torch.tensor([3, 1], device=device))
assert torch.equal(sensor.directions, rays)
sensor.env_dt = 0.04
sensor.update()
legacy.env_dt = 0.1
legacy.update()
assert sensor.directions.data_ptr() == ptr == sensor.ray_vectors.ptr
assert not torch.equal(sensor.directions, rays)
assert torch.equal(sensor.directions, legacy.directions)
torch.testing.assert_close(sensor.lidar_dist_tensor, legacy.lidar_dist_tensor)

# Overwrite just the first four beams in the fixed-address buffer for exact checks.
sensor.env_dt = 0.0
sensor.directions[:4] = positions.new_tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
miss = 1000.0
expected = positions.new_tensor(
    [[5, 4, 3, miss], [4, miss, 3, miss], [5, 3, miss, miss], [3, 4, miss, miss]]
)
_, distances = sensor.update()
torch.testing.assert_close(distances[:, :4], expected, atol=1e-4, rtol=0)
positions[0, 0] = -41.0
sensor.update(torch.tensor([0], device=device))
assert distances[0, 0] == miss  # A previously visible wall is now beyond the range limit.
print("Procedural sweep and analytic ranges passed", device)
