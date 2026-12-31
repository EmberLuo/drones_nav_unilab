from typing import Iterable, Union

import torch
import torch.nn as nn
from tensordict.tensordict import TensorDict


class ValueNorm(nn.Module):
    def __init__(self, input_shape: Union[int, Iterable], beta=0.995, epsilon=1e-5) -> None:
        super().__init__()
        self.input_shape = (
            torch.Size(input_shape)
            if isinstance(input_shape, Iterable)
            else torch.Size((input_shape,))
        )
        self.epsilon = epsilon
        self.beta = beta
        self.running_mean: torch.Tensor
        self.running_mean_sq: torch.Tensor
        self.debiasing_term: torch.Tensor
        self.register_buffer("running_mean", torch.zeros(input_shape))
        self.register_buffer("running_mean_sq", torch.zeros(input_shape))
        self.register_buffer("debiasing_term", torch.tensor(0.0))
        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, input_vector: torch.Tensor):
        assert input_vector.shape[-len(self.input_shape) :] == self.input_shape
        dim = tuple(range(input_vector.dim() - len(self.input_shape)))
        batch_mean = input_vector.mean(dim=dim)
        batch_sq_mean = (input_vector**2).mean(dim=dim)

        weight = self.beta
        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector: torch.Tensor):
        assert input_vector.shape[-len(self.input_shape) :] == self.input_shape
        mean, var = self.running_mean_var()
        return (input_vector - mean) / torch.sqrt(var)

    def denormalize(self, input_vector: torch.Tensor):
        assert input_vector.shape[-len(self.input_shape) :] == self.input_shape
        mean, var = self.running_mean_var()
        return input_vector * torch.sqrt(var) + mean


class EmpiricalNormalization(nn.Module):
    """Online mean-variance normalization over leading batch dimensions."""

    def __init__(self, input_shape: Union[int, Iterable], epsilon=1e-5) -> None:
        super().__init__()
        self.input_shape = (
            torch.Size(input_shape)
            if isinstance(input_shape, Iterable)
            else torch.Size((input_shape,))
        )
        self.epsilon = float(epsilon)
        self.register_buffer("count", torch.tensor(0.0))
        self.register_buffer("mean", torch.zeros(self.input_shape))
        self.register_buffer("var", torch.ones(self.input_shape))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        assert x.shape[-len(self.input_shape) :] == self.input_shape
        dims = tuple(range(x.dim() - len(self.input_shape)))
        batch_count = x.numel() / self.mean.numel()
        if batch_count == 0:
            return
        batch_mean = x.mean(dim=dims)
        batch_var = x.var(dim=dims, unbiased=False)
        batch_count = torch.tensor(batch_count, device=x.device, dtype=x.dtype)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count.clamp(min=1.0)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count.clamp(min=1.0)
        new_var = m2 / tot_count.clamp(min=1.0)

        if not (torch.isfinite(new_mean) & torch.isfinite(new_var)).all():
            raise FloatingPointError("Non-finite observation statistics")
        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp(min=self.epsilon))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor):
        assert x.shape[-len(self.input_shape) :] == self.input_shape
        return ((x - self.mean) / torch.sqrt(self.var.clamp(min=self.epsilon))).clamp(-10, 10)


class GAE(nn.Module):
    def __init__(self, gamma: float, lmbda: float):
        super().__init__()
        self.register_buffer("gamma", torch.tensor(gamma))
        self.register_buffer("lmbda", torch.tensor(lmbda))
        self.gamma: torch.Tensor
        self.lmbda: torch.Tensor

    def forward(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        value: torch.Tensor,
        next_value: torch.Tensor,
        *,
        done: torch.Tensor | None = None,
    ):
        num_steps = terminated.shape[1]
        advantages = torch.zeros_like(reward)
        bootstrap = 1 - terminated.float()
        not_done = 1 - (terminated if done is None else done).float()
        gae = 0
        for step in reversed(range(num_steps)):
            delta = (
                reward[:, step]
                + self.gamma * next_value[:, step] * bootstrap[:, step]
                - value[:, step]
            )
            advantages[:, step] = gae = delta + (self.gamma * self.lmbda * not_done[:, step] * gae)
        returns = advantages + value
        return advantages, returns


def make_batch(tensordict: TensorDict, num_minibatches: int):
    tensordict = tensordict.reshape(-1)
    actual_minibatches = min(num_minibatches, tensordict.shape[0])
    perm = torch.randperm(
        (tensordict.shape[0] // actual_minibatches) * actual_minibatches,
        device=tensordict.device,
    ).reshape(actual_minibatches, -1)
    for indices in perm:
        yield tensordict[indices]
