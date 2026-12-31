"""Verify velocity tracking with identical initial motion and different navigation goals."""

from pathlib import Path

import torch
import yaml
from tensordict import TensorDict

from envs.hover_env import HoverEnv
from envs.velocity import track_velocity
from utils.control import validate_mode

torch.manual_seed(81)
cfg = yaml.safe_load(Path("config/envs/navigation.yaml").read_text())["env_cfg"]
for checkpoint in ({}, {"control_mode": "legacy"}, {"control_mode": "rates"}):
    try:
        validate_mode(checkpoint, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted a missing or mismatched control interface")
validate_mode({"control_mode": "velocity"}, cfg)
invalid_cfg = dict(cfg, control_mode="rates")
try:
    validate_mode({"control_mode": "velocity"}, invalid_cfg)
except ValueError:
    pass
else:
    raise AssertionError("Accepted an incompatible environment configuration")
try:
    HoverEnv(1, invalid_cfg, cfg["observation"], cfg["reward"], cfg["command"], device="cpu")
except ValueError as error:
    assert "control_mode" in str(error)
else:
    raise AssertionError("Accepted an unsupported control interface")
q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
assert torch.allclose(
    track_velocity(torch.zeros(1, 3), torch.zeros(1, 3), q, torch.eye(3)[None]),
    torch.tensor([[0.5, 0.0, 0.0, 0.0]]),
)
env = HoverEnv(
    5,
    cfg,
    cfg["observation"],
    cfg["reward"],
    cfg["command"],
    show_viewer=False,
    device="cpu",
)
env.reset()
a = torch.full((5, 3), 0.5)
a[1:4, :3] += torch.eye(3) * 0.10
a[4, 0] = 0.4
for _ in range(20):
    out = env.step(TensorDict({"action": a}, batch_size=[5]))["next"]
    assert not out["done"].any(), env.termination_reasons
assert env.base_lin_vel[0].norm() < 0.001
local = (env.local_to_world.mT @ env.base_lin_vel.unsqueeze(-1)).squeeze(-1)
assert (local[1:4].diag() > 0.35).all(), local
assert local[4, 0] < -0.35
assert env.base_ang_vel[:, 2].abs().max() < 0.02
assert torch.allclose(env.last_actions, 2 * a - 1)
print("Velocity tracking passed")
