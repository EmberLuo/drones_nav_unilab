"""Compare two physics backends on identical commands, including a forced collision."""

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
import yaml
from tensordict import TensorDict

from envs.hover_env import HoverEnv

ROOT = Path(__file__).resolve().parents[1]
STEPS = 20


class ProbeEnv(HoverEnv):
    def _physics_state(self):
        return {
            "position_m": self.base_pos,
            "quaternion": self.base_quat,
            "velocity_mps": self.base_lin_vel,
            "rates_rad_s": self.base_ang_vel,
        }

    def _finish_episodes(self, ids):
        # Capture terminal physics before auto-reset overwrites these rows.
        self.final = {key: value[ids] for key, value in self._physics_state().items()}
        super()._finish_episodes(ids)


@torch.no_grad()
def simulate(backend, device, seed):
    cfg = yaml.safe_load((ROOT / "config/envs/navigation.yaml").read_text())["env_cfg"]
    cfg["sim"]["backend"] = backend
    env = ProbeEnv(3, cfg, cfg["observation"], cfg["reward"], cfg["command"], device=device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env.reset()
    start = torch.cat((env.base_pos, env.base_quat, env.commands), dim=1).clone()
    actions = torch.full((STEPS, 3, env.num_actions), 0.5, device=device)
    # Row 0 hovers. Row 1 manoeuvres, row 2 is placed inside a post at the last step.
    actions[4:12, 1] += actions.new_tensor([0.08, -0.05, 0.04])
    trace = []
    for t, action in enumerate(actions):
        if t == STEPS - 1:
            ids = torch.tensor([2], device=device)
            env.base_pos[ids, :2] = env.terrain.centers[0, 0, :2]
            env.drone.reset(ids, env.base_pos[ids], env.base_quat[ids])
        out = env.step(TensorDict({"action": action}, batch_size=[3]))["next"]
        state = {key: value.clone() for key, value in env._physics_state().items()}
        expected = torch.tensor([False, False, t == STEPS - 1], device=device)
        for key in ("done", "terminated", "truncated"):
            state[key] = out[key].flatten().clone()
            target = torch.zeros_like(expected) if key == "truncated" else expected
            torch.testing.assert_close(state[key], target)
        state["collision"] = env.termination_reasons["static_collision"].clone()
        torch.testing.assert_close(state["collision"], expected)
        if t == STEPS - 1:
            for key, value in env.final.items():
                state[key][ids] = value
        state["reward"] = out["reward"].clone()
        trace.append(state)
    return start, {key: torch.stack([step[key] for step in trace]) for key in trace[0]}


def compare(args):
    start, reference = simulate("mujoco", args.device, args.seed)
    other_start, actual = simulate("mjwarp", args.device, args.seed)
    torch.testing.assert_close(start, other_start, atol=0, rtol=0)
    errors = {}
    for key, a in reference.items():
        b = actual[key]
        if a.dtype == torch.bool:
            torch.testing.assert_close(a, b)
            continue
        if key == "quaternion":
            # q and -q encode the same rotation.
            b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
        errors[key] = float((a - b).abs().amax())
        torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-4, msg=lambda m: f"{key}: {m}")
    return {"max_abs_error": errors, "termination_masks_equal": True, "collisions": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=81)
    args = parser.parse_args()
    if find_spec("mujoco_warp") is None:
        parser.error("Install MJWarp with python -m pip install -r requirements-mjwarp.txt")
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("This comparison requires CUDA")
    print(json.dumps(dict(seed=args.seed, steps=STEPS, velocity=compare(args)), indent=2))


if __name__ == "__main__":
    main()
