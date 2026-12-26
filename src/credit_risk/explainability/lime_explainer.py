"""LIME tabular local explanations for fitted credit-risk classifiers."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LimeResult:
    """Local surrogate explanation for positive-class probability."""

    contributions: tuple[tuple[str, float], ...]
    local_score: float
    local_prediction: float
    model_probabilities: tuple[float, float]
    intercept: float


class _LimeDataAdapter:
    """Map mixed raw DataFrames to/from LIME's numeric tabular interface."""

    def __init__(self, features: pd.DataFrame) -> None:
        self.columns = list(features.columns)
        self.numeric = features.select_dtypes(include="number").columns.tolist()
        self.categorical = [name for name in self.columns if name not in self.numeric]
        self.medians = {name: float(features[name].median()) for name in self.numeric}
        self.categories: dict[str, list] = {}
        self.modes: dict[str, object] = {}
        for name in self.categorical:
            non_missing = features[name].dropna()
            categories = list(pd.unique(non_missing))
            if not categories:
                raise ValueError(f"Categorical feature {name!r} contains no observed value.")
            self.categories[name] = categories
            self.modes[name] = non_missing.mode(dropna=True).iloc[0]

    def encode(self, features: pd.DataFrame) -> np.ndarray:
        matrix = np.zeros((len(features), len(self.columns)), dtype=float)
        for index, name in enumerate(self.columns):
            if name in self.numeric:
                matrix[:, index] = pd.to_numeric(features[name], errors="raise").fillna(self.medians[name])
            else:
                mapping = {value: code for code, value in enumerate(self.categories[name])}
                values = features[name].fillna(self.modes[name]).tolist()
                unknown = len(mapping)
                matrix[:, index] = [mapping.get(value, unknown) for value in values]
        return matrix

    def decode(self, encoded) -> pd.DataFrame:
        values = np.asarray(encoded)
        frame = pd.DataFrame(index=np.arange(len(values)), columns=self.columns)
        for index, name in enumerate(self.columns):
            if name in self.numeric:
                frame[name] = values[:, index].astype(float)
            else:
                categories = self.categories[name]
                codes = np.rint(values[:, index]).astype(int)
                frame[name] = [categories[code] if 0 <= code < len(categories) else "__UNKNOWN__" for code in codes]
        return frame


def explain_lime(
    model,
    training_features: pd.DataFrame,
    applicant: pd.Series | pd.DataFrame,
    *,
    num_features: int = 10,
    num_samples: int = 2000,
    random_seed: int = 42,
) -> LimeResult:
    """Fit a local weighted linear surrogate around one raw applicant row.

    LIME perturbs an interpretable feature representation, queries the fitted
    model, and fits a distance-weighted local linear explanation. Contributions
    explain the model probability locally and are not uncertainty estimates.
    """
    if not isinstance(training_features, pd.DataFrame) or training_features.empty:
        raise ValueError("training_features must be a non-empty DataFrame.")
    if num_features <= 0 or num_samples < 100:
        raise ValueError("num_features must be positive and num_samples at least 100.")
    if isinstance(applicant, pd.Series):
        applicant_frame = applicant.to_frame().T
    else:
        applicant_frame = applicant
    if len(applicant_frame) != 1 or list(applicant_frame.columns) != list(training_features.columns):
        raise ValueError("applicant must be one row with the training columns in the same order.")
    from lime.lime_tabular import LimeTabularExplainer

    adapter = _LimeDataAdapter(training_features)
    training_encoded = adapter.encode(training_features)
    applicant_encoded = adapter.encode(applicant_frame)[0]
    categorical_indices = [adapter.columns.index(name) for name in adapter.categorical]
    categorical_names = {
        adapter.columns.index(name): [str(value) for value in values] + ["__UNKNOWN__"]
        for name, values in adapter.categories.items()
    }

    def prediction_function(values):
        raw = adapter.decode(values)
        probabilities = np.asarray(model.predict_proba(raw), dtype=float)
        classes = list(model.classes_)
        if probabilities.ndim == 1:
            positive = probabilities
        else:
            if 1 not in classes:
                raise ValueError(f"Model does not expose class 1; found {classes!r}.")
            positive = probabilities[:, classes.index(1)]
        return np.column_stack([1.0 - positive, positive])

    explainer = LimeTabularExplainer(
        training_encoded,
        feature_names=adapter.columns,
        class_names=["not_bad_risk", "bad_risk"],
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        mode="classification",
        discretize_continuous=True,
        random_state=random_seed,
    )
    explanation = explainer.explain_instance(
        applicant_encoded,
        prediction_function,
        labels=(1,),
        num_features=min(num_features, len(adapter.columns)),
        num_samples=num_samples,
    )
    predicted = prediction_function(applicant_encoded.reshape(1, -1))[0]
    return LimeResult(
        contributions=tuple((str(feature), float(weight)) for feature, weight in explanation.as_list(label=1)),
        local_score=float(explanation.score),
        local_prediction=float(np.asarray(explanation.local_pred).reshape(-1)[0]),
        model_probabilities=(float(predicted[0]), float(predicted[1])),
        intercept=float(explanation.intercept[1]),
    )
