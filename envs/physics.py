"""UniLab batched MuJoCo bridge for the drone_ex1 rate controller."""

from importlib.util import find_spec
from pathlib import Path

import torch
from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg

from envs.geom import quat_to_R


class Quadrotor:
    KF = 3.16e-10
    n_propellers = 4

    def __init__(self, count, dt, device, backend="mujoco"):
        self.device = torch.device(device)
        scene = SceneCfg(model_file=str(Path(__file__).with_name("drone.xml")))
        if backend == "mjwarp":
            if self.device.type != "cuda":
                raise ValueError("MJWarp requires a CUDA device")
            if find_spec("mujoco_warp") is None:
                raise ImportError(
                    "MJWarp requires mujoco-warp. Run python -m pip install -r requirements-mjwarp.txt"
                )
            torch.cuda.set_device(
                self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
        elif backend != "mujoco":
            raise ValueError(f"Unsupported physics backend: {backend}")
        self.backend = create_backend(backend, scene, count, dt)
        self.backend.materialize()
        self.thrust = torch.zeros(count, 4, device=self.device)

    def get_mass(self):
        return self.thrust.new_tensor([0.3])

    def reset(self, ids, positions, quats):
        qpos = torch.cat((positions, quats), dim=-1)
        self.backend.set_state_tensor(ids.long().contiguous(), qpos, qpos.new_zeros(len(ids), 6))
        self.thrust[ids] = 0
        self._read()

    def _read(self):
        state = self.backend.get_state_views(("qpos", "qvel"), device=self.device)
        self.qpos = state["qpos"]
        self.qvel = state["qvel"]

    def set_propellers_rpm(self, rpm):
        self.thrust = (rpm.square() * self.KF).contiguous()

    def step(self):
        self.backend.step_tensor(self.thrust)
        self._read()

    def get_pos(self):
        return self.qpos[:, :3]

    def get_quat(self):
        return self.qpos[:, 3:7]

    def get_vel(self):
        return self.qvel[:, :3]

    def get_body_rates(self):
        return self.qvel[:, 3:]

    def get_ang(self):
        # MuJoCo free-joint angular velocities use body coordinates.
        return (quat_to_R(self.get_quat()) @ self.qvel[:, 3:, None]).squeeze(-1)
