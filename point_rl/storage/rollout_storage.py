import torch

from ..spec import STATE_DIM


class RolloutStorage:
    """Store each frame once and reconstruct history for just the requested rows."""

    def __init__(self):
        self.frames = None

    def begin(self, env, steps):
        bank = env._policy_frames
        self.lags = env._policy_lags
        self.prefix = bank.size(1) - 1
        self.stride = env.history_stride
        self.steps = steps
        self.n = bank.size(0)
        shape = (self.prefix + steps + 1, self.n, bank.size(2) - 1)
        if self.frames is None or self.frames.shape != shape:
            self.frames = bank.new_empty(shape)
        tick = env.global_step_counter // env.hold_steps
        for i in range(self.prefix):
            self.frames[i].copy_(bank[:, (tick - self.prefix + i) % bank.size(1), :-1])
        self.rows = []

    def _write(self, t, obs):
        frame = self.frames[self.prefix + t]
        frame[:, :STATE_DIM] = obs["state"]
        frame[:, STATE_DIM:] = obs["lidar"]
        return obs["history"][..., -1].bool()

    def add(self, td):
        t = len(self.rows)
        row = td.exclude("observation", ("next", "observation")).clone()
        row["valid"] = self._write(t, td["observation"])
        if t + 1 == self.steps:
            self.last_valid = self._write(self.steps, td["next", "observation"])
        self.rows.append(row)

    def finish(self):
        self.data = torch.stack(self.rows, dim=1)
        self.valid = torch.cat([self.data["valid"], self.last_valid[:, None]], dim=1)
        return self

    def observation(self, indices, offset=0):
        env = indices // self.steps
        t = indices % self.steps + offset
        frame = self.frames[self.prefix + t, env]
        history = self.frames[self.prefix + t[:, None] - self.lags, env[:, None]]
        # Respect asynchronous resets, including those inside this rollout.
        valid = self.valid[env, t, :, None]
        history.masked_fill_(~valid, 0)
        return frame[:, :STATE_DIM], frame[:, STATE_DIM:], torch.cat([history, valid], -1)

    def shuffled_indices(self):
        """Mix environments and time phases, retaining shared frames within each phase."""
        device = self.frames.device
        groups = torch.randperm(self.n * self.stride, device=device)
        offsets = torch.arange(0, self.steps, self.stride, device=device)
        times = groups[:, None] % self.stride + offsets
        indices = (groups[:, None] // self.stride) * self.steps + times
        return indices[times < self.steps]

    def unique_frames(self, indices):
        """Return unique (time, environment) rows and a differentiable gather map."""
        env = indices // self.steps
        t = indices % self.steps
        valid = self.valid[env, t]
        current = (self.prefix + t) * self.n + env
        past = current[:, None] - self.lags * self.n
        # Invalid slots never enter the GRU. Alias them to the current frame.
        ids = torch.cat([torch.where(valid, past, current[:, None]), current[:, None]], 1)
        unique, inverse = torch.unique(ids, return_inverse=True)
        return self.frames.flatten(0, 1)[unique], inverse, valid
