from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from tensordict.tensordict import TensorDictBase


class BaseEnvAdapter(ABC):
    @property
    @abstractmethod
    def num_envs(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def device(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def observation_spec(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def action_spec(self):
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> TensorDictBase:
        raise NotImplementedError

    @abstractmethod
    def step(self, action_td: TensorDictBase) -> TensorDictBase:
        raise NotImplementedError

    @abstractmethod
    def raw_env(self) -> Any:
        raise NotImplementedError
