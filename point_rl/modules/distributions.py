import torch


class IndependentBeta(torch.distributions.Independent):
    def __init__(self, alpha, beta, validate_args=None):
        beta_dist = torch.distributions.Beta(alpha, beta)
        super().__init__(beta_dist, 1, validate_args=validate_args)


class IndependentBoundedNormal:
    """Gaussian policy squashed to [0, 1] with torchrl TanhNormal."""

    def __init__(self, mean, std):
        from inspect import signature

        from torchrl.modules.distributions.continuous import TanhNormal

        bounds = (
            dict(low=0.0, high=1.0)
            if "low" in signature(TanhNormal).parameters
            else dict(min=0.0, max=1.0)
        )
        self._dist = TanhNormal(mean, std, **bounds, event_dims=1, tanh_loc=False)

    def rsample(self):
        return self._dist.rsample()

    def sample(self):
        with torch.no_grad():
            return self._dist.rsample()

    def log_prob(self, value):
        return self._dist.log_prob(value)

    def entropy(self):
        try:
            return self._dist.entropy()
        except (NotImplementedError, AttributeError):
            return self._dist.base_dist.entropy()

    @property
    def mode(self):
        return self._dist.mode
