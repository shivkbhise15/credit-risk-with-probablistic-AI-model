"""Additional probabilistic baselines: categorical Naive Bayes and GPC."""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB

from credit_risk.models.bayesian_network import BayesianNetworkClassifier
from credit_risk.models.gaussian_process import GaussianProcessClassifierModel
from credit_risk.preprocessing.discrete import DiscreteFeatureEncoder


class CategoricalNaiveBayesClassifier:
    """Categorical Naive Bayes with training-fitted discrete feature encoding."""

    def __init__(self, alpha: float = 1.0, n_numeric_bins: int = 4) -> None:
        self.alpha = alpha
        self.n_numeric_bins = n_numeric_bins
        self.encoder: DiscreteFeatureEncoder | None = None
        self.estimator: CategoricalNB | None = None

    @property
    def classes_(self):
        if self.estimator is None:
            raise RuntimeError("Call fit before reading classes_.")
        return self.estimator.classes_

    def fit(self, features: pd.DataFrame, target) -> "CategoricalNaiveBayesClassifier":
        self.encoder = DiscreteFeatureEncoder(self.n_numeric_bins).fit(features)
        discrete = self.encoder.transform(features)
        self.estimator = CategoricalNB(alpha=self.alpha, min_categories=self.encoder.cardinalities_).fit(
            discrete, target
        )
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.encoder is None or self.estimator is None:
            raise RuntimeError("Call fit before predict_proba.")
        return self.estimator.predict_proba(self.encoder.transform(features))


def build_additional_probabilistic_models(random_seed: int = 42) -> dict[str, object]:
    """Return fresh Naive Bayes, TAN Bayesian Network, and GP classifiers."""
    return {
        "naive_bayes": CategoricalNaiveBayesClassifier(alpha=1.0, n_numeric_bins=4),
        "bayesian_network": BayesianNetworkClassifier(alpha=1.0, n_numeric_bins=4),
        "gaussian_process": GaussianProcessClassifierModel(random_seed=random_seed),
    }
