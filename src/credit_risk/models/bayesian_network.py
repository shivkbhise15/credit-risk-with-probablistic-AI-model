"""A discrete Tree-Augmented Naive Bayes (TAN) Bayesian network."""

import numpy as np
from scipy.special import logsumexp

from credit_risk.preprocessing.discrete import DiscreteFeatureEncoder


class TreeAugmentedNaiveBayes:
    """Binary Bayesian network with class -> features and a feature tree.

    Conditional mutual information from training data selects a maximum
    spanning feature tree. Every feature depends on the class and at most one
    other feature. Conditional probability tables use symmetric Dirichlet
    smoothing with concentration `alpha` per state.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        self.alpha = float(alpha)
        self.cardinalities_: np.ndarray | None = None
        self.feature_parents_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None
        self.conditional_tables_: list[np.ndarray] = []
        self.conditional_mutual_information_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    @staticmethod
    def _conditional_mutual_information(X: np.ndarray, y: np.ndarray, cards: np.ndarray) -> np.ndarray:
        count_features = X.shape[1]
        matrix = np.zeros((count_features, count_features), dtype=float)
        total = len(y)
        for first in range(count_features):
            for second in range(first + 1, count_features):
                score = 0.0
                for label in (0, 1):
                    rows = y == label
                    n_class = int(rows.sum())
                    if n_class == 0:
                        continue
                    counts = np.zeros((cards[first], cards[second]), dtype=float)
                    np.add.at(counts, (X[rows, first], X[rows, second]), 1.0)
                    joint = counts / n_class
                    first_marginal = joint.sum(axis=1, keepdims=True)
                    second_marginal = joint.sum(axis=0, keepdims=True)
                    expected = first_marginal @ second_marginal
                    nonzero = joint > 0
                    mutual_information = np.sum(joint[nonzero] * np.log(joint[nonzero] / expected[nonzero]))
                    score += (n_class / total) * mutual_information
                matrix[first, second] = matrix[second, first] = score
        return matrix

    @staticmethod
    def _maximum_spanning_tree(weights: np.ndarray) -> np.ndarray:
        n_features = weights.shape[0]
        parents = np.full(n_features, -1, dtype=np.int64)
        if n_features <= 1:
            return parents
        visited = {0}
        while len(visited) < n_features:
            best: tuple[float, int, int] | None = None
            for parent in sorted(visited):
                for child in range(n_features):
                    if child in visited:
                        continue
                    candidate = (weights[parent, child], -parent, -child)
                    if best is None or candidate > best:
                        best = candidate
                        selected_parent, selected_child = parent, child
            if best is None:
                raise RuntimeError("Could not construct TAN feature tree.")
            parents[selected_child] = selected_parent
            visited.add(selected_child)
        return parents

    def fit(self, X, y, cardinalities) -> "TreeAugmentedNaiveBayes":
        discrete = np.asarray(X, dtype=np.int64)
        labels = np.asarray(y, dtype=np.int64).reshape(-1)
        cards = np.asarray(cardinalities, dtype=np.int64)
        if discrete.ndim != 2 or len(discrete) == 0 or len(discrete) != len(labels):
            raise ValueError("X must be a non-empty 2D matrix aligned with y.")
        if np.unique(labels).tolist() != [0, 1]:
            raise ValueError("TAN requires both binary classes encoded as 0 and 1.")
        if cards.shape != (discrete.shape[1],) or (cards < 1).any():
            raise ValueError("cardinalities must provide one positive state count per feature.")
        if (discrete < 0).any() or (discrete >= cards[None, :]).any():
            raise ValueError("Feature values must be in [0, cardinality) for each column.")
        self.cardinalities_ = cards
        self.n_features_in_ = discrete.shape[1]
        self.conditional_mutual_information_ = self._conditional_mutual_information(discrete, labels, cards)
        self.feature_parents_ = self._maximum_spanning_tree(self.conditional_mutual_information_)
        class_counts = np.bincount(labels, minlength=2).astype(float)
        self.class_prior_ = (class_counts + self.alpha) / (len(labels) + 2 * self.alpha)
        self.conditional_tables_ = []
        for feature in range(discrete.shape[1]):
            feature_cardinality = cards[feature]
            parent = self.feature_parents_[feature]
            if parent < 0:
                counts = np.zeros((2, feature_cardinality), dtype=float)
                np.add.at(counts, (labels, discrete[:, feature]), 1.0)
                probs = counts + self.alpha
                probs /= probs.sum(axis=1, keepdims=True)
            else:
                parent_cardinality = cards[parent]
                counts = np.zeros((2, parent_cardinality, feature_cardinality), dtype=float)
                np.add.at(counts, (labels, discrete[:, parent], discrete[:, feature]), 1.0)
                probs = counts + self.alpha
                probs /= probs.sum(axis=2, keepdims=True)
            self.conditional_tables_.append(probs)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.class_prior_ is None or self.cardinalities_ is None or self.feature_parents_ is None:
            raise RuntimeError("Call fit before predict_proba.")
        discrete = np.asarray(X, dtype=np.int64)
        if discrete.ndim != 2 or discrete.shape[1] != self.n_features_in_:
            raise ValueError("Prediction matrix has the wrong shape.")
        if (discrete < 0).any() or (discrete >= self.cardinalities_[None, :]).any():
            raise ValueError("Prediction feature is outside a fitted category range.")
        log_scores = np.tile(np.log(self.class_prior_), (len(discrete), 1))
        for feature, table in enumerate(self.conditional_tables_):
            parent = self.feature_parents_[feature]
            if parent < 0:
                for label in (0, 1):
                    log_scores[:, label] += np.log(table[label, discrete[:, feature]])
            else:
                for label in (0, 1):
                    log_scores[:, label] += np.log(table[label, discrete[:, parent], discrete[:, feature]])
        log_scores -= logsumexp(log_scores, axis=1, keepdims=True)
        return np.exp(log_scores)


class BayesianNetworkClassifier:
    """DataFrame-facing TAN classifier with training-fitted discretization."""

    def __init__(self, alpha: float = 1.0, n_numeric_bins: int = 4) -> None:
        self.alpha = alpha
        self.n_numeric_bins = n_numeric_bins
        self.encoder: DiscreteFeatureEncoder | None = None
        self.network: TreeAugmentedNaiveBayes | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, features, target) -> "BayesianNetworkClassifier":
        self.encoder = DiscreteFeatureEncoder(self.n_numeric_bins).fit(features)
        discrete = self.encoder.transform(features)
        self.network = TreeAugmentedNaiveBayes(self.alpha).fit(
            discrete, target, self.encoder.cardinalities_
        )
        return self

    def predict_proba(self, features) -> np.ndarray:
        if self.encoder is None or self.network is None:
            raise RuntimeError("Call fit before predict_proba.")
        return self.network.predict_proba(self.encoder.transform(features))
