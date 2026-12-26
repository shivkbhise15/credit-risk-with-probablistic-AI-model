"""Numerically stable binary predictive entropy helpers (natural-log units)."""

import numpy as np


def binary_entropy(probabilities, epsilon: float = 1e-12) -> np.ndarray:
    """Calculate Bernoulli entropy in nats for probabilities in [0, 1]."""
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be strictly between 0 and 0.5.")
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    return -(clipped * np.log(clipped) + (1.0 - clipped) * np.log1p(-clipped))
