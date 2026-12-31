import argparse
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from envs.hover_env import HoverEnv
from envs.lidar import SUPPORTED_LIDAR_TYPES
from point_rl.adapters import TorchRLEnvAdapter
from point_rl.spec import ACTION_DIM, CONTROL_MODE, HISTORY_DIM, HISTORY_LEN, LIDAR_DIM, STATE_DIM
from utils.config import process_config
from utils.rl_builder import build_policy_and_runner


def _run_preflight_checks(env, algo_cfg, runner_cfg, args):
    num_envs = int(args.num_envs)
    num_steps_per_env = int(runner_cfg.num_steps_per_env)
    num_minibatches = int(algo_cfg.get("num_mini_batches", 4))
    min_frames = num_envs * num_steps_per_env
    if min_frames < num_minibatches:
        raise ValueError(
            f"Invalid PPO batch split: num_envs({num_envs}) * num_steps_per_env({num_steps_per_env}) "
            f"< num_mini_batches({num_minibatches})."
        )

    if env.dt <= 0:
        raise ValueError(f"Invalid sim dt: {env.dt}.")
    if env.max_episode_length <= 0:
        raise ValueError(f"Invalid max_episode_length: {env.max_episode_length}.")
    if env.env_cfg.get("control_mode") != CONTROL_MODE or env.num_actions != ACTION_DIM:
        raise ValueError("Policy action count does not match the control interface")

    check_tensors = {
        "base_init_pos": env.base_init_pos,
        "base_init_quat": env.base_init_quat,
    }
    for name, tensor in check_tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite tensor in preflight: {name}.")

    obs_zero = env.observation_spec.zero(device=str(env.device))
    lidar_vector_dim = LIDAR_DIM
    if int(getattr(env, "lidar_sector_dim", -1)) != lidar_vector_dim:
        raise ValueError(
            f"Sector CNN requires lidar_sector_dim={lidar_vector_dim}, "
            f"got {getattr(env, 'lidar_sector_dim', None)}."
        )
    lidar_type = str(getattr(env, "lidar_cfg", {}).get("type", "")).lower()
    if lidar_type not in SUPPORTED_LIDAR_TYPES:
        raise ValueError(f"Unsupported lidar type {lidar_type!r}")
    min_lidar_rays = 10000
    lidar_num_rays = int(getattr(env, "lidar_num_rays", 0))
    if lidar_num_rays < min_lidar_rays:
        raise ValueError(
            f"Lidar ray count too low for sector observations: got {lidar_num_rays}, "
            f"expected >= {min_lidar_rays}."
        )
    lidar_shape = (num_envs, lidar_vector_dim)
    required_obs_shapes = {
        ("observation", "state"): (num_envs, STATE_DIM),
        ("observation", "lidar"): lidar_shape,
        ("observation", "history"): (num_envs, HISTORY_LEN, HISTORY_DIM),
    }
    for key, expected_shape in required_obs_shapes.items():
        value = obs_zero.get(key)
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"Observation spec mismatch for {'.'.join(key)}: "
                f"expected {expected_shape}, got {tuple(value.shape)}."
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite zeros in observation spec for {'.'.join(key)}.")

    strict_finite_monitor = bool(algo_cfg.get("strict_finite_monitor", True))

    print(
        "[preflight] "
        f"num_envs={num_envs}, num_steps_per_env={num_steps_per_env}, "
        f"num_mini_batches={num_minibatches}, strict_finite_monitor={strict_finite_monitor}"
    )
    physical_steps_per_update = num_steps_per_env * int(getattr(env, "hold_steps", 1))
    print(
        "[preflight] rollout="
        f"policy_steps_per_update={num_steps_per_env}, "
        f"hold_steps={getattr(env, 'hold_steps', 1)}, "
        f"physical_steps_per_update={physical_steps_per_update}"
    )
    print(
        "[preflight] control_timing="
        f"dt={env.dt}, policy_dt={getattr(env, 'policy_dt', env.dt)}, "
        f"control_hz={getattr(env, 'control_hz', 0.0)}, "
        f"effective_control_hz={getattr(env, 'effective_control_hz', 1.0 / env.dt)}"
    )
    print(
        "[preflight] lidar_representation="
        f"sector({env.sector_az_bins}x{env.sector_el_bins}={env.lidar_sector_dim}), "
        f"lidar_type={lidar_type}, lidar_num_rays={lidar_num_rays}, "
        f"history_hz={env.history_hz}, history_k={env.history_k}, "
        f"distance_cap_m={env.distance_cap_m}, unknown_base={env.unknown_base}, "
        f"no_hit_threshold={env.no_hit_threshold}, sample_interval={env.history_sample_interval}"
    )
    print(
        f"[preflight] shared_sector_cnn=True, history=5x100ms, gru=128, state={STATE_DIM}, "
        f"control={env.env_cfg['control_mode']}, actions={env.num_actions}, physics={env.sim_cfg['backend']}"
    )
    return strict_finite_monitor


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="navigation3d")
    parser.add_argument("-B", "--num_envs", type=int, default=1024)
    parser.add_argument("--max_iterations", type=int, default=600)
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default=None,
        help="Path to checkpoint file (e.g., logs/.../model_450.pt) to resume training from.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--physics-backend", choices=("mujoco", "mjwarp"), default=None)
    parser.add_argument("--terrain-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.physics_backend is None:
        args.physics_backend = "mjwarp" if torch.device(args.device).type == "cuda" else "mujoco"
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 带时间戳的日志目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    log_dir = f"{current_dir}/logs/{args.exp_name}_{timestamp}"

    os.makedirs(log_dir, exist_ok=False)
    args.log_dir = log_dir

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = process_config(args, current_dir)
    # 创建 HoverEnv（point_rl TensorDict-native）
    env = HoverEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
        device=args.device,
    )

    # 包装为 TorchRLEnvAdapter
    env_adapter = TorchRLEnvAdapter(env)

    algo_cfg, _, runner_cfg, policy, runner = build_policy_and_runner(
        train_cfg=train_cfg,
        env_adapter=env_adapter,
        device=args.device,
        log_dir=log_dir,
        max_iterations=args.max_iterations,
    )
    strict_finite_monitor = _run_preflight_checks(env, algo_cfg, runner_cfg, args)

    if algo_cfg.get("hover_init", False) and not args.resume_ckpt:
        if policy.action_distribution != "beta":
            raise ValueError("hover_init requires the Beta action distribution")
        # A symmetric Beta distribution centers each action at 0.5.
        assert env_cfg["action"]["twr_max"] == 2.0
        for layer in (policy.actor_head.alpha_layer, policy.actor_head.beta_layer):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.constant_(layer.bias, 4.0)

    if args.resume_ckpt:
        resume_path = Path(args.resume_ckpt)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        runner.load(str(resume_path))
        print(f"resumed from checkpoint: {resume_path} (iteration={runner._iter})")
        if runner_cfg.max_iterations <= runner._iter:
            raise ValueError(
                f"--max_iterations ({runner_cfg.max_iterations}) must be greater than loaded iteration ({runner._iter})."
            )
    runner.strict_finite_monitor = strict_finite_monitor

    # 训练循环
    start_iter = runner._iter
    for _ in range(start_iter + 1, runner_cfg.max_iterations + 1):
        runner.learn()

        if (
            runner._iter % runner_cfg.save_interval == 0
            and runner._iter < runner_cfg.max_iterations
        ):
            runner.save(f"{log_dir}/model_{runner._iter}.pt")

    # 最终保存
    runner.save(f"{log_dir}/model_{runner_cfg.max_iterations}.pt")
    runner.close()
    print(f"model saved to {log_dir}/model_{runner_cfg.max_iterations}.pt")


if __name__ == "__main__":
    main()
