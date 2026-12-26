"""Configurable in-house Bayesian multilayer perceptron architecture."""

from collections.abc import Sequence

from torch import Tensor, nn

from credit_risk.models.bayesian_layers import BayesianLinear


class BayesianNeuralNetwork(nn.Module):
    """Bayesian MLP returning one logit per row for binary classification."""

    def __init__(
        self,
        input_features: int,
        hidden_sizes: Sequence[int] = (32, 16),
        *,
        activation: str = "relu",
        prior_mu: float = 0.0,
        prior_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if input_features <= 0:
            raise ValueError("input_features must be positive.")
        if any(size <= 0 for size in hidden_sizes):
            raise ValueError("Every hidden layer size must be positive.")
        activations = {"relu": nn.ReLU, "tanh": nn.Tanh}
        if activation not in activations:
            raise ValueError(f"Unsupported activation {activation!r}; choose from {sorted(activations)}.")
        self.input_features = input_features
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.activation_name = activation
        dimensions = (input_features, *self.hidden_sizes)
        self.hidden_layers = nn.ModuleList([
            BayesianLinear(dimensions[index], dimensions[index + 1], prior_mu=prior_mu, prior_sigma=prior_sigma)
            for index in range(len(dimensions) - 1)
        ])
        self.output_layer = BayesianLinear(
            dimensions[-1], 1, prior_mu=prior_mu, prior_sigma=prior_sigma
        )
        self.activation = activations[activation]()

    def forward(self, inputs: Tensor, *, sample: bool = True) -> Tensor:
        """Return binary logits. Apply sigmoid only when converting logits to probabilities."""
        hidden = inputs
        for layer in self.hidden_layers:
            hidden = self.activation(layer(hidden, sample=sample))
        return self.output_layer(hidden, sample=sample).squeeze(-1)

    def kl_divergence(self) -> Tensor:
        """Return total summed KL divergence across all Bayesian parameters."""
        return sum((layer.kl_divergence() for layer in self.modules() if isinstance(layer, BayesianLinear)))
