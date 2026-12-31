"""Check the published training command without allocating environments."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from drones_train import parse_args
from utils.config import process_config

with patch("torch.cuda.is_available", return_value=True):
    args = parse_args([])
assert (args.device, args.physics_backend) == ("cuda:0", "mjwarp")
assert (args.num_envs, args.max_iterations, args.terrain_seed, args.seed) == (1024, 600, 0, 42)
with patch("torch.cuda.is_available", return_value=False):
    cpu = parse_args([])
assert (cpu.device, cpu.physics_backend) == ("cpu", "mujoco")
assert parse_args(["--device", "cuda:1", "--physics-backend", "mujoco"]).physics_backend == "mujoco"
for option in ("--velocity-control", "--predictive-safety", "--approach-speed"):
    with redirect_stderr(StringIO()):
        try:
            parse_args([option])
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError(f"Unexpected option accepted: {option}")

with TemporaryDirectory() as args.log_dir:
    env, _, reward, _, train = process_config(args, Path.cwd())
assert env["control_mode"] == "velocity" and env["sim"]["backend"] == "mjwarp"
assert train["runner"]["max_iterations"] == 600
assert set(reward["reward_scales"]) == {
    "target_progress",
    "target_reached",
    "angular",
    "smooth",
    "safety",
    "vel",
    "height_penalty",
    "crash",
    "thrust",
}
print("Training defaults passed")
