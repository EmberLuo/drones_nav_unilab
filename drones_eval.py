"""Evaluate a checkpoint on shared static terrain, one episode per initial state."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from envs.hover_env import HoverEnv
from point_rl import PPO, PPOConfig


def straight_path_blocked(env):
    """Sample the direct line at <=5 cm spacing for evaluation only."""
    samples = int(torch.ceil(env.rel_pos.norm(dim=1).max() / 0.05)) + 1
    blocked = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for t in torch.linspace(0, 1, samples, device=env.device).split(32):
        path = env.base_pos[:, None] + env.rel_pos[:, None] * t[None, :, None]
        d = env.terrain.distance(path)
        blocked |= d.amin((1, 2)) <= env.static_collision_drone_radius
    return blocked


@torch.no_grad()
def evaluate(args):
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    PPO.validate_checkpoint(data)
    config = yaml.safe_load((args.checkpoint.parent / "config.yaml").read_text())
    cfg = config["env_cfg"]
    if args.terrain_seed is not None:
        cfg["obstacles"]["static"]["terrain_seed"] = args.terrain_seed
    if args.physics_backend:
        cfg["sim"]["backend"] = args.physics_backend
    from utils.control import validate_mode

    validate_mode(data, cfg)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = HoverEnv(
        args.count,
        cfg,
        cfg["observation"],
        cfg["reward"],
        cfg["command"],
        show_viewer=False,
        device=args.device,
    )
    policy = PPO(
        PPOConfig(
            **{
                k: v
                for k, v in config["train_cfg"]["algorithm"].items()
                if k in PPOConfig.__dataclass_fields__
            }
        ),
        env.observation_spec,
        env.action_spec,
        device=args.device,
    )
    policy.load_state_dict(data["policy_state_dict"])
    policy.eval()
    metrics = [
        "target_reached",
        "static_collision",
        "world_boundary_violation",
        "timeout",
        "close_to_ground",
        "attitude_violation",
        "crash",
    ]
    if cfg["termination"]["world_boundary"]["enable"]:
        env.report_boundary_axes = True
        metrics += ["x_low", "x_high", "y_low", "y_high", "ceiling"]
    results = []
    if args.view:
        from envs.live_view import LiveView

        viewer = LiveView(env)
    for i in range(args.batches):
        seed = args.seed + i
        np.random.seed(seed)
        torch.manual_seed(seed)
        obs = env.reset()
        active = torch.ones(args.count, device=args.device, dtype=torch.bool)
        if args.view:
            if not viewer.window.is_running():
                return
            viewer.reset(env)
        blocked = straight_path_blocked(env)
        cache = {}
        arrival_ticks = 0
        counts = dict.fromkeys(metrics, 0)
        detour = dict.fromkeys(metrics, 0)
        for t in range((env.max_episode_length + env.hold_steps - 1) // env.hold_steps):
            action = policy.act(
                obs, deterministic=True, actor_only=True, cache=cache, slot=t % env.history_stride
            )
            assert torch.isfinite(action["action"]).all()
            obs = env.step(action)["next"]
            ended = obs["done"].flatten() & active
            if args.view:
                if not viewer.window.is_running():
                    return
                if active[0] and not ended[0]:
                    viewer.display(env)
            if ended.any():
                for key in metrics:
                    flags = env.termination_reasons[key] & ended
                    counts[key] += int(flags.sum())
                    detour[key] += int((flags & blocked).sum())
                arrival_ticks += (t + 1) * int(
                    (env.termination_reasons["target_reached"] & ended).sum()
                )
                active &= ~ended
                if not active.any():
                    break
        assert not active.any(), "Unfinished first episodes"

        results.append(
            dict(
                seed=seed,
                episodes=args.count,
                arrival_seconds_sum=arrival_ticks * env.policy_dt,
                blocked_line=dict(episodes=int(blocked.sum()), **detour),
                **counts,
            )
        )
        print(results[-1], flush=True)
    report = dict(
        checkpoint=str(args.checkpoint),
        iteration=data["iteration"],
        policy_api_version=data["policy_api_version"],
        arch_version=data["arch_version"],
        physics_backend=cfg["sim"].get("backend", "mujoco"),
        control_mode=cfg["control_mode"],
        terrain_seed=cfg["obstacles"]["static"]["terrain_seed"],
        static_obstacles=env.terrain.centers.shape[1],
        batches=results,
        rates={k: sum(m[k] for m in results) / (args.batches * args.count) for k in metrics},
    )
    print(json.dumps(report["rates"]))
    if args.view:
        viewer.window.close()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=9100)
    parser.add_argument("--terrain-seed", type=int, help="Override the saved terrain seed")
    parser.add_argument("--physics-backend", choices=("mujoco", "mjwarp"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--view", action="store_true", help="Show live MuJoCo evaluation")
    evaluate(parser.parse_args())
