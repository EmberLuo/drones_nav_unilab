import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from ..spec import AZIMUTH_BINS, ELEVATION_BINS, STATE_DIM


class BetaActor(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.alpha_layer = nn.LazyLinear(action_dim)
        self.beta_layer = nn.LazyLinear(action_dim)
        self.alpha_softplus = nn.Softplus()
        self.beta_softplus = nn.Softplus()

    def forward(self, features: torch.Tensor):
        alpha = 1.0 + self.alpha_softplus(self.alpha_layer(features)) + 1e-6
        beta = 1.0 + self.beta_softplus(self.beta_layer(features)) + 1e-6
        return alpha, beta


class GaussianActor(nn.Module):
    def __init__(self, action_dim: int, init_std: float = 1.0) -> None:
        super().__init__()
        self.mean_layer = nn.LazyLinear(action_dim)
        self.log_std_layer = nn.LazyLinear(action_dim)
        self._init_log_std = float(torch.log(torch.tensor(init_std)).item())

    def forward(self, features: torch.Tensor):
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features) + self._init_log_std
        log_std = torch.clamp(log_std, min=-5.0, max=2.0)
        std = torch.exp(log_std)
        return mean, std


class SectorCNN(nn.Sequential):
    """Azimuth wraps at +/- pi. Elevation has two distinct poles."""

    def __init__(self):
        layers = []
        for cin, cout in ((1, 8), (8, 16), (16, 32)):
            layers.extend(
                [
                    nn.CircularPad2d((0, 0, 2, 2)),
                    nn.Conv2d(cin, cout, (5, 3), stride=2, padding=(0, 1)),
                    nn.ELU(),
                ]
            )
        super().__init__(
            Rearrange("b (a e) -> b 1 a e", a=AZIMUTH_BINS, e=ELEVATION_BINS),
            *layers,
            nn.Flatten(),
            nn.Linear(32 * 10 * 5, 128),
            nn.LayerNorm(128),
        )


class HistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_proj = nn.Linear(STATE_DIM, 128)
        self.gru = nn.GRUCell(128, 128)

    def forward(self, images, states, valid):
        seq = torch.nn.functional.elu(images + self.state_proj(states))
        h = seq.new_zeros(seq.size(0), 128)
        for i in range(seq.size(1)):
            h = torch.where(valid[:, i, None], self.gru(seq[:, i], h), h)
        return h


def make_feature_fusion_mlp() -> nn.Module:
    # Fusion trunk: input -> 128 -> 256 -> 256 -> 128
    return nn.Sequential(
        nn.LazyLinear(128),
        nn.ELU(),
        nn.LayerNorm(128),
        nn.LazyLinear(256),
        nn.ELU(),
        nn.LayerNorm(256),
        nn.LazyLinear(256),
        nn.ELU(),
        nn.LayerNorm(256),
        nn.LazyLinear(128),
        nn.ELU(),
        nn.LayerNorm(128),
    )
