from pathlib import Path

import yaml

from point_rl.spec import CONTROL_MODE


def process_config(args, current_dir):
    root = Path(current_dir) / "config"
    env = yaml.safe_load((root / "envs/navigation.yaml").read_text())["env_cfg"]
    train = yaml.safe_load((root / "train/navigation.yaml").read_text())
    train["experiment_name"] = args.exp_name
    train["runner"]["max_iterations"] = args.max_iterations
    env["sim"]["backend"] = args.physics_backend
    env["obstacles"]["static"]["terrain_seed"] = args.terrain_seed
    env["control_mode"] = CONTROL_MODE
    config = dict(args_command_line=vars(args), env_cfg=env, train_cfg=train)
    (Path(args.log_dir) / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return env, env["observation"], env["reward"], env["command"], train
