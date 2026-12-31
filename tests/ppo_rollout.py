"""Check bootstrap, frame reuse and policy consistency across real auto-resets."""

import os
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from envs.hover_env import HoverEnv
from point_rl import PPO, OnPolicyRunner, PPOConfig, RunnerConfig
from point_rl.adapters import TorchRLEnvAdapter
from point_rl.utils.rl_ops import GAE

# First episode times out at t=1, the next one terminates at t=2.
reward = torch.tensor([[[1.0], [2.0], [100.0]]])
terminated = torch.tensor([[[False], [False], [True]]])
done = torch.tensor([[[False], [True], [True]]])
adv, ret = GAE(0.5, 0.5)(
    reward, terminated, torch.zeros_like(reward), torch.tensor([[[0.0], [8.0], [99.0]]]), done=done
)
torch.testing.assert_close(adv, torch.tensor([[[2.5], [6.0], [100.0]]]))
torch.testing.assert_close(adv, ret)
for ckpt in (
    {},
    {"policy_api_version": "v2", "arch_version": PPO.ARCH_VERSION},
    {"policy_api_version": PPO.POLICY_API_VERSION, "arch_version": "previous"},
):
    try:
        PPO.validate_checkpoint(ckpt)
    except RuntimeError as exc:
        assert "Retraining" in str(exc)
    else:
        raise AssertionError("Accepted old checkpoint")

torch.manual_seed(157)
device = os.getenv("PPO_TEST_DEVICE", "cpu")
cfg = yaml.safe_load(Path("config/envs/navigation.yaml").read_text())["env_cfg"]
env = HoverEnv(4, cfg, cfg["observation"], cfg["reward"], cfg["command"], device=device)
net = PPO(
    PPOConfig(num_mini_batches=3, num_learning_epochs=2, use_clipped_value_loss=False),
    env.observation_spec,
    env.action_spec,
    device=device,
)
runner = OnPolicyRunner(
    TorchRLEnvAdapter(env), net, RunnerConfig(num_steps_per_env=13, device=device)
)
# Force a timeout, success and a collision that coincides with success and the time limit.
env.episode_length_buf[:3] = env.max_episode_length - 1
env.commands[1] = env.base_pos[1]
position = env.base_pos[2:3].clone()
position[0, :2] = env.terrain.centers[0, 0, :2]
env.drone.reset(torch.tensor([2], device=device), position, env.base_quat[2:3])
env.commands[2] = position[0]

with patch.object(net, "value", wraps=net.value) as critic:
    storage = runner.collect()
    assert critic.call_count == 1
    final = critic.call_args.args[0]
    expected = net.value(final)
    assert final["state"][0, 10:13].abs().sum() > 0
    assert not storage.observation(torch.tensor([1], device=device))[0][0, 10:13].any()
    torch.testing.assert_close(storage.data["timeout_value"][0, 0], expected[0])
    assert not storage.data["timeout_value"][1:].any()
    assert storage.data["next", "terminated"][:, 0, 0].tolist() == [False, True, True, False]
    assert storage.data["next", "truncated"][:, 0, 0].tolist() == [True, False, False, False]
    assert list(runner._episode_metric_buffers["target_reached_rate"]) == [0, 1, 0]
    assert list(runner._episode_metric_buffers["static_collision_rate"]) == [0, 0, 1]
    assert len(runner._episode_metric_buffers["collision_speed_mps"]) == 1
    assert not net.state_norm.count and not net.lidar_norm.count
    expected_returns = storage.data["next", "reward"][:3, 0].clone()
    expected_returns[0] += net.cfg.gamma * net.value_norm.denormalize(expected[0])


@torch.no_grad()
def check_replay(batch):
    perm = batch.shuffled_indices()
    assert torch.equal(perm.sort().values, torch.arange(batch.n * batch.steps, device=device))
    td = batch.data.reshape(-1)[perm]
    features = net._encode_unique(batch.unique_frames(perm))
    dist = net._build_action_distribution(net._fuse(features, "actor"))
    ratio = (dist.log_prob(td["action_normalized"]) - td["sample_log_prob"]).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=3e-5, rtol=0)
    torch.testing.assert_close(
        net.critic_head(net._fuse(features, "critic")), td["state_value"], atol=3e-5, rtol=0
    )
    print("Maximum pre-update ratio error", float((ratio - 1).abs().max()))


check_replay(storage)
counts = []
handle = net.optimizer.register_step_pre_hook(
    lambda *args: counts.append(float(net.state_norm.count))
)
info = net.update(storage)
handle.remove()
assert counts == [0] * 6 and info["skipped_update"] == 0
actual_returns = net.value_norm.denormalize(storage.data["ret"][:3, 0])
torch.testing.assert_close(actual_returns, expected_returns, atol=1e-5, rtol=1e-5)
assert net.state_norm.count == 52 and net.lidar_norm.count == 52
check_replay(runner.collect())
assert net.state_norm.count == 52 and net.lidar_norm.count == 52
runner.close()
print("PPO timeout, normalization, cache and minibatch tests passed", device)
