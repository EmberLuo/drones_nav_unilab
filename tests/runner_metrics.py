"""Regression for uneven numbers of simultaneous resets and resume counters."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from point_rl.runner.on_policy_runner import OnPolicyRunner

raw = SimpleNamespace(termination_reasons={}, extras={"episode": {}})
env = SimpleNamespace(num_envs=3, reset=lambda: None, raw_env=lambda: raw)
cfg = SimpleNamespace(device="cpu", log_dir=None, num_steps_per_env=32)
policy = torch.nn.Linear(1, 1)
policy.optimizer = torch.optim.Adam(policy.parameters())
runner = OnPolicyRunner(env, policy, cfg)
for done, success in [([True, False, False], True), ([True, True, True], False)]:
    raw.termination_reasons["target_reached"] = torch.tensor(done) & success
    raw.extras["episode"]["target_reached_rate"] = float(success)
    runner._process_env_step({"done": torch.tensor(done), "reward": torch.ones(3)})
assert list(runner._episode_metric_buffers["target_reached_rate"]) == [1, 0, 0, 0]
assert list(runner._rewbuffer) == [1, 1, 2, 2]
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "runner.pt"
    runner._iter, runner._tot_timesteps = 2, 192
    runner._tot_time, runner._timed_iterations = 3.5, 2
    runner.save(str(path))
    cfg.num_steps_per_env = 16
    resumed = OnPolicyRunner(env, policy, cfg)
    resumed.load(str(path))
    assert (resumed._iter, resumed._tot_timesteps) == (2, 192)
    assert (resumed._tot_time, resumed._timed_iterations) == (3.5, 2)
print("Runner metrics passed")

with TemporaryDirectory() as tmp:
    raw.env_cfg = {"control_mode": "velocity"}
    path = str(Path(tmp) / "velocity.pt")
    runner.save(path)
    raw.env_cfg["control_mode"] = "rates"
    try:
        resumed.load(path)
    except ValueError as error:
        assert "control mode" in str(error)
    else:
        raise AssertionError("Accepted a velocity checkpoint in direct control mode")
