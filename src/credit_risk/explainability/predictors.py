"""Prediction adapters that expose BNN posterior predictive means to XAI tools."""

import numpy as np


class BayesianPosteriorPredictor:
    """Expose deterministic Monte Carlo posterior predictive probabilities.

    A fixed sample seed makes repeated explainability queries deterministic.
    This adapter returns probabilities only; it does not expose uncertainty to
    SHAP or LIME or claim that feature attribution measures uncertainty.
    """

    classes_ = np.array([0, 1])

    def __init__(self, trainer, n_samples: int = 20, sample_seed: int = 31415) -> None:
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2.")
        self.trainer = trainer
        self.n_samples = n_samples
        self.sample_seed = sample_seed

    def predict_proba(self, features) -> np.ndarray:
        result = self.trainer.predict_mc(features, n_samples=self.n_samples, seed=self.sample_seed)
        positive = result.default_probability
        return np.column_stack([1.0 - positive, positive])
