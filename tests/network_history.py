import sys

import torch

from envs.scenario.observations import ActionSpec, ObsSpec
from point_rl import PPO, PPOConfig
from point_rl.spec import FRAME_DIM, STATE_DIM
from point_rl.storage.rollout_storage import RolloutStorage

torch.manual_seed(13)
spec = ObsSpec(3)
net = PPO(PPOConfig(), spec, ActionSpec(3)).eval()
if len(sys.argv) > 1:
    net.load_state_dict(
        torch.load(sys.argv[1], map_location="cpu", weights_only=True)["policy_state_dict"]
    )
obs = spec.zero()["observation"]
x, lidar, h = obs["state"], obs["lidar"], obs["history"]
h.normal_()
h[..., -1] = 1
h[:, 0, -1] = 0


def encode(state, scan, hist, branch):
    return net._fuse(net._encode(dict(state=state, lidar=scan, history=hist)), branch)


def predict(hist):
    f = encode(x, lidar, hist, "actor")
    a, b = net.actor_head(f)
    return a / (a + b)


changed = h.clone()
changed[:, 0, :-1] = 90
assert torch.equal(predict(h), predict(changed))
reversed_valid = h[:, [0, 4, 3, 2, 1]]
delta = (predict(h) - predict(reversed_valid)).abs().max().item()
assert delta > 1e-7
for branch in ("actor", "critic"):
    hist = h.clone().requires_grad_()
    encode(x, lidar, hist, branch)[:, 0].sum().backward()
    assert hist.grad[:, 0].abs().sum() == 0
    for part in (hist.grad[:, 1:, :STATE_DIM], hist.grad[:, 1:, STATE_DIM:-1]):
        assert (part.abs().sum(-1) > 0).all()
print(
    "Mask, ordering and gradient checks passed",
    delta,
    sum(p.numel() for p in net.parameters()),
)

# Shared frame references must sum gradients, even across partial resets.

net.double()
store = RolloutStorage()
store.n, store.steps, store.prefix = 2, 12, 25
store.frames = torch.randn(38, 2, FRAME_DIM, dtype=torch.float64)
store.lags = torch.arange(25, 0, -5)
store.valid = torch.ones(2, 13, 5, dtype=torch.bool)
store.valid[1, 4:] = torch.arange(9)[:, None] >= store.lags
idx = torch.randperm(24)
packed = store.unique_frames(idx)
assert len(packed[0]) < 6 * len(idx)
for branch in ("actor", "critic"):
    regular = encode(*store.observation(idx), branch)
    unique = net._fuse(net._encode_unique(packed), branch)
    torch.testing.assert_close(regular, unique, atol=1e-5, rtol=1e-4)
    probe = torch.randn_like(regular)
    params = list(net.lidar_encoder.parameters())
    a = torch.autograd.grad((regular * probe).sum(), params)
    b = torch.autograd.grad((unique * probe).sum(), params)
    for grad, ref in zip(b, a):
        torch.testing.assert_close(grad, ref, atol=1e-9, rtol=1e-8)
print("Frame reuse outputs and CNN gradients passed")
