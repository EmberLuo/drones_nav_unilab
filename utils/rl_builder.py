from point_rl import (
    PPO,
    OnPolicyRunner,
    PPOConfig,
    RunnerConfig,
)


def build_policy_and_runner(
    train_cfg, env_adapter, device="cuda:0", log_dir=None, max_iterations=None
):
    algo_cfg = train_cfg.get("algorithm", train_cfg)
    runner_cfg_dict = train_cfg.get("runner", {})

    ppo_cfg = PPOConfig(
        clip_param=float(algo_cfg.get("clip_param", 0.2)),
        learning_rate=float(algo_cfg.get("learning_rate", 0.0003)),
        value_loss_coef=float(algo_cfg.get("value_loss_coef", 1.0)),
        entropy_coef=float(algo_cfg.get("entropy_coef", 0.002)),
        num_learning_epochs=int(algo_cfg.get("num_learning_epochs", 5)),
        num_mini_batches=int(algo_cfg.get("num_mini_batches", 4)),
        use_clipped_value_loss=bool(algo_cfg.get("use_clipped_value_loss", True)),
        normalize_advantage_per_mini_batch=bool(
            algo_cfg.get("normalize_advantage_per_mini_batch", False)
        ),
        # Keep legacy aliases synchronized for backward compatibility.
        entropy_loss_coefficient=float(algo_cfg.get("entropy_coef", 0.002)),
        training_epoch_num=int(algo_cfg.get("num_learning_epochs", 5)),
        num_minibatches=int(algo_cfg.get("num_mini_batches", 4)),
        gamma=algo_cfg.get("gamma", 0.99),
        lam=algo_cfg.get("lam", 0.95),
        max_grad_norm=algo_cfg.get("max_grad_norm", 1.0),
        log_ratio_clip=algo_cfg.get("log_ratio_clip", 20.0),
        action_distribution=str(algo_cfg.get("action_distribution", "beta")).lower(),
        action_eps=algo_cfg.get("action_eps", 1e-4),
        gaussian_init_std=float(algo_cfg.get("gaussian_init_std", 1.0)),
        obs_normalization=bool(algo_cfg.get("obs_normalization", True)),
        skip_nonfinite_update=bool(algo_cfg.get("skip_nonfinite_update", True)),
    )

    runner_max_iterations = (
        int(max_iterations)
        if max_iterations is not None
        else int(runner_cfg_dict.get("max_iterations", 800))
    )
    runner_cfg = RunnerConfig(
        num_steps_per_env=int(runner_cfg_dict.get("num_steps_per_env", 100)),
        max_iterations=runner_max_iterations,
        save_interval=int(runner_cfg_dict.get("save_interval", 100)),
        device=device,
        log_dir=log_dir,
    )

    policy = PPO(
        ppo_cfg,
        env_adapter.observation_spec,
        env_adapter.action_spec,
        device=device,
    )
    runner = OnPolicyRunner(env_adapter, policy, runner_cfg)
    return algo_cfg, ppo_cfg, runner_cfg, policy, runner
