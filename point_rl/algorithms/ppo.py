import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import PPOConfig
from ..modules.distributions import IndependentBeta, IndependentBoundedNormal
from ..modules.networks import (
    BetaActor,
    GaussianActor,
    HistoryEncoder,
    SectorCNN,
    make_feature_fusion_mlp,
)
from ..spec import HISTORY_DIM, HISTORY_LEN, LIDAR_DIM, STATE_DIM
from ..utils.rl_ops import GAE, EmpiricalNormalization, ValueNorm


class PPO(nn.Module):
    ARCH_VERSION = "shared_sector_cnn_gru5_local_v6"
    POLICY_API_VERSION = "v3"
    LIDAR_VECTOR_DIM = LIDAR_DIM

    REQUIRED_OBS_KEYS = (
        ("observation", "state"),
        ("observation", "lidar"),
        ("observation", "history"),
    )

    @classmethod
    def validate_checkpoint(cls, ckpt):
        for key, expected in (
            ("policy_api_version", cls.POLICY_API_VERSION),
            ("arch_version", cls.ARCH_VERSION),
        ):
            if ckpt.get(key) != expected:
                raise RuntimeError(
                    f"Checkpoint {key} mismatch: expected {expected}, got {ckpt.get(key)}. Retraining is required."
                )

    @staticmethod
    def _require_keys(tensordict, keys, source: str):
        missing = []
        for key in keys:
            try:
                tensordict.get(key)
            except Exception:
                missing.append(".".join(key))
        if missing:
            raise RuntimeError(f"{source} missing required keys: {', '.join(missing)}")

    def __init__(
        self,
        cfg: PPOConfig,
        observation_spec,
        action_spec,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.arch_version = self.ARCH_VERSION
        self.policy_api_version = self.POLICY_API_VERSION

        try:
            dummy_input = observation_spec.zero(device=str(self.device))
        except TypeError:
            dummy_input = observation_spec.zero()

        lidar_example = dummy_input.get(("observation", "lidar"))
        if lidar_example.dim() != 2 or int(lidar_example.shape[-1]) != self.LIDAR_VECTOR_DIM:
            raise RuntimeError(
                f"This network requires vectorized lidar with shape (N, {self.LIDAR_VECTOR_DIM}), "
                f"but got shape={tuple(lidar_example.shape)}."
            )

        state_example = dummy_input.get(("observation", "state"))
        self.state_dim = int(state_example.shape[-1])
        if self.state_dim != STATE_DIM or dummy_input["observation", "history"].shape[-2:] != (
            HISTORY_LEN,
            HISTORY_DIM,
        ):
            raise ValueError(
                f"Expected state[{STATE_DIM}] and history[{HISTORY_LEN}, {HISTORY_DIM}]"
            )

        action_shape = None
        try:
            action_shape = action_spec["action"].shape
        except Exception:
            action_shape = getattr(action_spec, "shape", None)

        if action_shape is None:
            raise ValueError("Unable to infer action shape from action_spec.")

        if len(action_shape) >= 1:
            self.action_dim = int(action_shape[-1])
        else:
            raise ValueError(f"Unsupported action shape: {action_shape}")

        # Share spatial processing but give policy and value separate memories.
        self.lidar_encoder = SectorCNN().to(self.device)
        self.actor_history_encoder = HistoryEncoder().to(self.device)
        self.actor_fusion = make_feature_fusion_mlp().to(self.device)
        self.critic_history_encoder = HistoryEncoder().to(self.device)
        self.critic_fusion = make_feature_fusion_mlp().to(self.device)

        action_dist = str(self.cfg.action_distribution).lower()
        if action_dist not in {"beta", "gaussian"}:
            raise ValueError(f"Unsupported action_distribution={self.cfg.action_distribution!r}.")
        self.action_distribution = action_dist

        if self.action_distribution == "beta":
            self.actor_head = BetaActor(self.action_dim).to(self.device)
        else:
            self.actor_head = GaussianActor(
                self.action_dim, init_std=self.cfg.gaussian_init_std
            ).to(self.device)
        self.critic_head = nn.LazyLinear(1).to(self.device)

        norm = EmpiricalNormalization if self.cfg.obs_normalization else lambda _: nn.Identity()
        self.state_norm = norm(self.state_dim).to(self.device)
        self.lidar_norm = norm(LIDAR_DIM).to(self.device)

        self.value_norm = ValueNorm(1).to(self.device)
        self.gae = GAE(self.cfg.gamma, self.cfg.lam).to(self.device)

        # Materialize lazy layers before applying initialization.
        with torch.no_grad():
            self.forward(dummy_input[:1])

        self.apply(self._init_linear)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.cfg.learning_rate)

    @staticmethod
    def _init_linear(module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight)
            nn.init.constant_(module.bias, 0.0)

    def _images(self, lidar):
        # Bound convolution workspace during large parallel rollouts.
        rows = lidar.flatten(0, 1)
        encoded = [self.lidar_encoder(self.lidar_norm(chunk)) for chunk in rows.split(2048)]
        return torch.cat(encoded).reshape(*lidar.shape[:2], -1)

    def _encode(self, obs, previous=None):
        state, lidar, history = obs["state"], obs["lidar"], obs["history"]
        valid = history[..., -1].bool()
        states = torch.cat([history[..., :STATE_DIM], state[:, None]], dim=1)
        states[:, :-1].masked_fill_(~valid[..., None], 0)
        if previous is None:
            images = torch.cat([history[..., STATE_DIM:-1], lidar[:, None]], dim=1)
            images[:, :-1].masked_fill_(~valid[..., None], 0)
            features = self._images(images)
        else:
            # At t+stride, the last five features at t become the history.
            # Validity is always taken from the environment after auto-resets.
            features = torch.cat([previous, self._images(lidar[:, None])], dim=1)
        return features, self.state_norm(states), valid

    def _encode_unique(self, obs):
        frames, inverse, valid = obs
        states = self.state_norm(frames[:, :STATE_DIM])
        features = self.lidar_encoder(self.lidar_norm(frames[:, STATE_DIM:]))
        return features[inverse], states[inverse], valid

    def _fuse(self, encoded, branch):
        features, states, valid = encoded
        memory = getattr(self, branch + "_history_encoder")
        fusion = getattr(self, branch + "_fusion")
        latent = memory(features[:, :-1], states[:, :-1], valid)
        return fusion(torch.cat([features[:, -1], states[:, -1], latent], -1))

    def _build_action_distribution(self, actor_feature):
        if self.action_distribution == "beta":
            alpha, beta = self.actor_head(actor_feature)
            return IndependentBeta(alpha, beta)
        mean, std = self.actor_head(actor_feature)
        return IndependentBoundedNormal(mean, std)

    def _deterministic_action(self, action_dist):
        if self.action_distribution == "beta":
            action = action_dist.mean
        else:
            action = action_dist.mode
        action = torch.nan_to_num(action, nan=0.5, posinf=1.0, neginf=0.0)
        action = action.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)
        return action

    def _sample_action(self, action_dist):
        action = action_dist.rsample()
        action = torch.nan_to_num(action, nan=0.5, posinf=1.0, neginf=0.0)
        action = action.clamp(self.cfg.action_eps, 1.0 - self.cfg.action_eps)
        return action

    def _entropy(self, action_dist):
        entropy = action_dist.entropy()
        entropy = torch.nan_to_num(entropy, nan=0.0, posinf=0.0, neginf=0.0)
        return entropy

    def value(self, obs):
        return self.critic_head(self._fuse(self._encode(obs), "critic"))

    def forward(self, tensordict, deterministic=False, *, cache=None, slot=0, actor_only=False):
        self._require_keys(tensordict, self.REQUIRED_OBS_KEYS, "PPO.forward")
        encoded = self._encode(
            tensordict["observation"], None if cache is None else cache.get(slot)
        )
        if cache is not None:
            cache[slot] = encoded[0][:, 1:].detach()
        actor_feature = self._fuse(encoded, "actor")
        action_dist = self._build_action_distribution(actor_feature)
        action = (
            self._deterministic_action(action_dist)
            if deterministic
            else self._sample_action(action_dist)
        )
        tensordict["action_normalized"] = action
        tensordict["action"] = action
        if actor_only:
            return tensordict
        tensordict["sample_log_prob"] = action_dist.log_prob(action)
        tensordict["state_value"] = self.critic_head(self._fuse(encoded, "critic"))
        return tensordict

    def act(self, obs_td, deterministic=False, **kwargs):
        return self.forward(obs_td, deterministic=deterministic, **kwargs)

    chunk_size = 512

    @torch.no_grad()
    def _returns(self, rollout):
        td = rollout.data
        last = torch.arange(rollout.n, device=self.device) * rollout.steps + rollout.steps - 1
        tail = []
        for idx in last.split(self.chunk_size):
            state, lidar, history = rollout.observation(idx, offset=1)
            tail.append(self.value(dict(state=state, lidar=lidar, history=history)))
        next_values = torch.cat([td["state_value"][:, 1:], torch.cat(tail)[:, None]], dim=1)
        next_values = torch.where(td["next", "truncated"], td["timeout_value"], next_values)
        values = self.value_norm.denormalize(td["state_value"])
        adv, ret = self.gae(
            td["next", "reward"],
            td["next", "terminated"],
            values,
            self.value_norm.denormalize(next_values),
            done=td["next", "done"],
        )
        if not torch.isfinite(ret).all():
            raise FloatingPointError("Non-finite returns in rollout")
        if not self.cfg.normalize_advantage_per_mini_batch:
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        self.value_norm.update(ret)
        td.set("adv", adv)
        td.set("ret", self.value_norm.normalize(ret))
        variance = ret.var(unbiased=False)
        return torch.where(
            variance > 1e-6, 1 - (ret - values).var(unbiased=False) / variance.clamp_min(1e-6), 0.0
        )

    @torch.no_grad()
    def _update_obs_stats(self, rollout):
        if self.cfg.obs_normalization:
            frames = rollout.frames[rollout.prefix : rollout.prefix + rollout.steps]
            self.state_norm.update(frames[..., :STATE_DIM])
            self.lidar_norm.update(frames[..., STATE_DIM:])

    def update(self, rollout):
        explained = self._returns(rollout)
        infos = []
        for _ in range(self.cfg.num_learning_epochs):
            for idx in rollout.shuffled_indices().tensor_split(self.cfg.num_mini_batches):
                infos.append(self._update_minibatch(rollout, idx))
        # Freeze input statistics from the first action through the final epoch.
        self._update_obs_stats(rollout)
        metrics = dict(zip(self.metric_keys, torch.stack(infos).mean(0)))
        actions = rollout.data["action_normalized"] * 2 - 1
        metrics.update(
            explained_var=explained,
            action_mean=actions.mean(),
            action_std=actions.std(unbiased=False),
            action_saturation=(actions.abs() >= 0.95).float().mean(),
        )
        for i, axis in enumerate(actions.unbind(-1)):
            metrics[f"action_{i}_mean"] = axis.mean()
            metrics[f"action_{i}_std"] = axis.std(unbiased=False)
        return dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))

    metric_keys = (
        "actor_loss",
        "critic_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "feature_grad_norm",
        "actor_grad_norm",
        "critic_grad_norm",
        "skipped_update",
    )

    def _loss(self, batch, obs):
        encoded = self._encode_unique(obs)
        dist = self._build_action_distribution(self._fuse(encoded, "actor"))
        actions = batch["action_normalized"]
        log_ratio = (dist.log_prob(actions) - batch["sample_log_prob"]).clamp(
            -self.cfg.log_ratio_clip, self.cfg.log_ratio_clip
        )
        ratio = log_ratio.exp()
        advantage = batch["adv"].squeeze(-1)
        clip = self.cfg.clip_param
        actor_loss = -torch.minimum(
            advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip)
        ).mean()
        entropy = self._entropy(dist).mean()
        value = self.critic_head(self._fuse(encoded, "critic"))
        ret = batch["ret"]
        error = F.smooth_l1_loss(value, ret, reduction="none")
        if self.cfg.use_clipped_value_loss:
            old = batch["state_value"]
            clipped = old + (value - old).clamp(-clip, clip)
            error = torch.maximum(error, F.smooth_l1_loss(clipped, ret, reduction="none"))
        critic_loss = error.mean()
        loss = actor_loss + self.cfg.value_loss_coef * critic_loss - self.cfg.entropy_coef * entropy
        with torch.no_grad():
            kl = (log_ratio.expm1() - log_ratio).mean()
            clipped_fraction = ((ratio - 1).abs() > clip).float().mean()
            metrics = torch.stack([actor_loss, critic_loss, entropy, kl, clipped_fraction])
        return loss, metrics

    def _update_minibatch(self, rollout, indices):
        batch = rollout.data.reshape(-1)[indices]
        if self.cfg.normalize_advantage_per_mini_batch:
            adv = batch["adv"]
            batch["adv"] = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        self.optimizer.zero_grad(set_to_none=True)
        metrics = torch.zeros(len(self.metric_keys), device=self.device)
        for start in range(0, len(indices), self.chunk_size):
            section = slice(start, start + self.chunk_size)
            idx = indices[section]
            weight = len(idx) / len(indices)
            loss, stats = self._loss(batch[section], rollout.unique_frames(idx))
            (loss * weight).backward()
            metrics[:5] += stats * weight
        # Keep critic gradients from consuming the policy's clipping budget.
        for i, prefix in enumerate(("lidar_encoder.", "actor_", "critic_"), 5):
            params = [p for name, p in self.named_parameters() if name.startswith(prefix)]
            metrics[i] = nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
        if not torch.isfinite(metrics).all():
            self.optimizer.zero_grad(set_to_none=True)
            if not self.cfg.skip_nonfinite_update:
                raise FloatingPointError("Non-finite PPO loss or gradient")
            metrics.zero_()
            metrics[-1] = 1
            return metrics
        self.optimizer.step()
        return metrics
