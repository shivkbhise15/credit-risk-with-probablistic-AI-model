"""Monte Carlo posterior predictive uncertainty summaries for binary models."""

from dataclasses import dataclass

import numpy as np

from credit_risk.uncertainty.entropy import binary_entropy


@dataclass(frozen=True)
class MonteCarloPrediction:
    """Per-case posterior predictive samples and derived uncertainty quantities.

    `samples` has shape (posterior draws, cases). Entropies are in nats.
    `predictive_variance` is the population variance across weight draws.
    `predictive_entropy` is total predictive uncertainty; `expected_entropy`
    is conditional/aleatoric uncertainty; their difference is mutual
    information, used here as an epistemic uncertainty estimate.
    """

    samples: np.ndarray
    default_probability: np.ndarray
    predictive_variance: np.ndarray
    predictive_entropy: np.ndarray
    expected_entropy: np.ndarray
    epistemic_uncertainty: np.ndarray

    @property
    def aleatoric_uncertainty(self) -> np.ndarray:
        """Expected conditional Bernoulli entropy across sampled weights."""
        return self.expected_entropy

    def to_records(self) -> list[dict[str, float]]:
        """Return one structured numeric result dictionary per applicant."""
        rows: list[dict[str, float]] = []
        for index in range(len(self.default_probability)):
            rows.append({
                "default_probability": float(self.default_probability[index]),
                "predictive_variance": float(self.predictive_variance[index]),
                "predictive_entropy": float(self.predictive_entropy[index]),
                "expected_entropy": float(self.expected_entropy[index]),
                "aleatoric_uncertainty": float(self.aleatoric_uncertainty[index]),
                "epistemic_uncertainty": float(self.epistemic_uncertainty[index]),
            })
        return rows


def estimate_binary_uncertainty(probability_samples, epsilon: float = 1e-12) -> MonteCarloPrediction:
    """Estimate posterior predictive moments and entropy decomposition.

    `probability_samples[s, i]` is P(y_i=1 | x_i, w_s) from weight draw `s`.
    Predictive entropy is H(E[p]); expected entropy is E[H(p)]; mutual
    information is H(E[p]) - E[H(p]). The latter is a standard epistemic
    uncertainty measure under this posterior approximation.
    """
    samples = np.asarray(probability_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 2 or samples.shape[1] < 1:
        raise ValueError("Probability samples must have shape (at least 2 draws, at least 1 case).")
    if not np.isfinite(samples).all() or ((samples < 0) | (samples > 1)).any():
        raise ValueError("Probability samples must be finite values in [0, 1].")
    mean_probability = samples.mean(axis=0)
    predictive_entropy = binary_entropy(mean_probability, epsilon)
    expected_entropy = binary_entropy(samples, epsilon).mean(axis=0)
    mutual_information = np.maximum(predictive_entropy - expected_entropy, 0.0)
    return MonteCarloPrediction(
        samples=samples,
        default_probability=mean_probability,
        predictive_variance=samples.var(axis=0, ddof=0),
        predictive_entropy=predictive_entropy,
        expected_entropy=expected_entropy,
        epistemic_uncertainty=mutual_information,
    )
