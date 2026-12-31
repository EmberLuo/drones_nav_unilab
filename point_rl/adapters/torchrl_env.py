from tensordict.tensordict import TensorDictBase

from .base import BaseEnvAdapter


class TorchRLEnvAdapter(BaseEnvAdapter):
    def __init__(self, env):
        self.env = env

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def device(self):
        return self.env.device

    @property
    def observation_spec(self):
        return self.env.observation_spec

    @property
    def action_spec(self):
        return self.env.action_spec

    def reset(self) -> TensorDictBase:
        reset_out = self.env.reset()
        if isinstance(reset_out, tuple):
            reset_out = reset_out[0]
        return reset_out

    def step(self, action_td: TensorDictBase) -> TensorDictBase:
        step_out = self.env.step(action_td)
        if isinstance(step_out, tuple):
            step_out = step_out[0]
        return step_out

    def raw_env(self):
        return self.env
