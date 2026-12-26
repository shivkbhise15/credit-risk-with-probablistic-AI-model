"""In-house variational Bayesian neural-network layers built with PyTorch."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class BayesianLinear(nn.Module):
    """Linear layer with diagonal Gaussian posterior over weights and biases.

    The prior is a fixed isotropic Gaussian N(prior_mu, prior_sigma^2).
    Learnable `mu` and `rho` parameters define posterior standard deviation as
    softplus(rho), ensuring the scale remains positive.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        prior_mu: float = 0.0,
        prior_sigma: float = 1.0,
        initial_rho: float = -5.0,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive.")
        if prior_sigma <= 0 or not math.isfinite(prior_sigma):
            raise ValueError("prior_sigma must be finite and positive.")
        self.in_features = in_features
        self.out_features = out_features
        self.prior_mu = float(prior_mu)
        self.prior_sigma = float(prior_sigma)
        bound = math.sqrt(6.0 / in_features)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).uniform_(-bound, bound))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), initial_rho))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), initial_rho))

    @property
    def weight_sigma(self) -> Tensor:
        return F.softplus(self.weight_rho)

    @property
    def bias_sigma(self) -> Tensor:
        return F.softplus(self.bias_rho)

    def forward(self, inputs: Tensor, *, sample: bool = True) -> Tensor:
        """Apply a sampled linear transform, or use posterior means if sample=False."""
        if sample:
            weights = self.weight_mu + self.weight_sigma * torch.randn_like(self.weight_mu)
            biases = self.bias_mu + self.bias_sigma * torch.randn_like(self.bias_mu)
        else:
            weights, biases = self.weight_mu, self.bias_mu
        return F.linear(inputs, weights, biases)

    @staticmethod
    def _normal_kl(mu: Tensor, sigma: Tensor, prior_mu: float, prior_sigma: float) -> Tensor:
        """Analytic sum KL[N(mu,sigma²) || N(prior_mu,prior_sigma²)]."""
        prior_var = prior_sigma**2
        posterior_var = sigma.square()
        return 0.5 * (
            (posterior_var + (mu - prior_mu).square()) / prior_var
            - 1.0
            + 2.0 * (math.log(prior_sigma) - torch.log(sigma))
        ).sum()

    def kl_divergence(self) -> Tensor:
        """Return summed analytic KL divergence for this layer's parameters."""
        return self._normal_kl(self.weight_mu, self.weight_sigma, self.prior_mu, self.prior_sigma) + self._normal_kl(
            self.bias_mu, self.bias_sigma, self.prior_mu, self.prior_sigma
        )
