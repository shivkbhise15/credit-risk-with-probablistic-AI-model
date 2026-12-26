"""Training-fitted discretization for categorical probabilistic models."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

from credit_risk.preprocessing.pipeline import infer_feature_types


class DiscreteFeatureEncoder:
    """Impute, quantile-bin numeric columns, and ordinal-encode categories.

    Quantile boundaries and category vocabularies are learned only in `fit`.
    Duplicate quantiles are removed explicitly; constant numeric features get
    one state. One additional category state per categorical feature is
    reserved for unknown validation/inference values.
    """

    def __init__(self, n_numeric_bins: int = 4) -> None:
        if n_numeric_bins < 2:
            raise ValueError("n_numeric_bins must be at least 2.")
        self.n_numeric_bins = n_numeric_bins
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self.numeric_imputer: SimpleImputer | None = None
        self.categorical_imputer: SimpleImputer | None = None
        self.ordinal_encoder: OrdinalEncoder | None = None
        self.numeric_edges_: list[np.ndarray] = []
        self.cardinalities_: np.ndarray | None = None
        self.feature_names_: list[str] | None = None

    def fit(self, features: pd.DataFrame) -> "DiscreteFeatureEncoder":
        if not isinstance(features, pd.DataFrame) or features.shape[1] == 0:
            raise ValueError("DiscreteFeatureEncoder requires a non-empty pandas DataFrame.")
        self.numeric_features, self.categorical_features = infer_feature_types(features)
        cardinalities: list[int] = []
        if self.numeric_features:
            self.numeric_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            numeric = np.asarray(self.numeric_imputer.fit_transform(features[self.numeric_features]), dtype=float)
            quantiles = np.linspace(0.0, 1.0, self.n_numeric_bins + 1)[1:-1]
            self.numeric_edges_ = []
            for column in range(numeric.shape[1]):
                values = numeric[:, column]
                if np.unique(values).size <= 1:
                    edges = np.empty(0, dtype=float)
                else:
                    candidates = np.quantile(values, quantiles)
                    edges = np.unique(candidates[(candidates > values.min()) & (candidates < values.max())])
                self.numeric_edges_.append(np.asarray(edges, dtype=float))
                cardinalities.append(len(edges) + 1)
        if self.categorical_features:
            self.categorical_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
            categorical = self.categorical_imputer.fit_transform(features[self.categorical_features])
            self.ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.ordinal_encoder.fit(categorical)
            cardinalities.extend(len(values) + 1 for values in self.ordinal_encoder.categories_)
        self.cardinalities_ = np.asarray(cardinalities, dtype=np.int64)
        self.feature_names_ = self.numeric_features + self.categorical_features
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        if self.cardinalities_ is None:
            raise RuntimeError("Call fit before transform.")
        expected = self.numeric_features + self.categorical_features
        if set(features.columns) != set(expected) or len(features.columns) != len(expected):
            raise ValueError("Input columns must match the fitted discrete encoder feature set.")
        ordered = features[expected]
        columns: list[np.ndarray] = []
        if self.numeric_features:
            numeric = np.asarray(self.numeric_imputer.transform(ordered[self.numeric_features]), dtype=float)
            for column, edges in enumerate(self.numeric_edges_):
                columns.append(np.searchsorted(edges, numeric[:, column], side="right").astype(np.int64))
        if self.categorical_features:
            categorical = self.categorical_imputer.transform(ordered[self.categorical_features])
            encoded = self.ordinal_encoder.transform(categorical).astype(np.int64)
            offset = len(self.numeric_features)
            for column in range(encoded.shape[1]):
                unknown_state = self.cardinalities_[offset + column] - 1
                encoded[:, column] = np.where(encoded[:, column] < 0, unknown_state, encoded[:, column])
                columns.append(encoded[:, column])
        discrete = np.column_stack(columns).astype(np.int64)
        if (discrete < 0).any() or (discrete >= self.cardinalities_[None, :]).any():
            raise ValueError("Encoded feature category is outside its fitted cardinality.")
        return discrete

    def fit_transform(self, features: pd.DataFrame) -> np.ndarray:
        return self.fit(features).transform(features)
