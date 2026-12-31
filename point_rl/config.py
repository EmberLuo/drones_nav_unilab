from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ActorConfig:
    learning_rate: float = 5e-4
    clip_ratio: float = 0.1


@dataclass
class CriticConfig:
    learning_rate: float = 5e-4
    clip_ratio: float = 0.1


@dataclass
class PPOConfig:
    # New PPO-style fields (rsl_rl aligned).
    clip_param: float = 0.2
    learning_rate: float = 5e-4
    value_loss_coef: float = 1.0
    entropy_coef: float = 1e-3
    num_learning_epochs: int = 4
    num_mini_batches: int = 16
    use_clipped_value_loss: bool = True
    normalize_advantage_per_mini_batch: bool = False
    actor: ActorConfig = field(default_factory=ActorConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    # Legacy aliases retained for compatibility.
    entropy_loss_coefficient: float = 1e-3
    training_epoch_num: int = 4
    num_minibatches: int = 16
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    log_ratio_clip: float = 20.0
    action_distribution: str = "beta"  # "beta" | "gaussian"
    action_eps: float = 1e-4
    gaussian_init_std: float = 1.0
    obs_normalization: bool = True
    skip_nonfinite_update: bool = True

    def __post_init__(self):
        # Fold legacy fields into canonical ones when legacy fields are explicitly used.
        if self.entropy_loss_coefficient != 1e-3 or self.entropy_coef == 1e-3:
            self.entropy_coef = float(self.entropy_loss_coefficient)
        if self.training_epoch_num != 4 or self.num_learning_epochs == 4:
            self.num_learning_epochs = int(self.training_epoch_num)
        if self.num_minibatches != 16 or self.num_mini_batches == 16:
            self.num_mini_batches = int(self.num_minibatches)
        # Prefer explicit top-level values if user provides them via builder.
        if self.learning_rate == 5e-4 and self.actor.learning_rate != 5e-4:
            self.learning_rate = float(self.actor.learning_rate)
        if self.clip_param == 0.2 and self.actor.clip_ratio != 0.1:
            self.clip_param = float(self.actor.clip_ratio)


@dataclass
class RunnerConfig:
    num_steps_per_env: int = 32
    max_iterations: int = 10000
    save_interval: int = 1000
    device: str = "cpu"
    log_dir: Optional[str] = None
