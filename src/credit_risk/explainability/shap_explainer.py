"""SHAP global and local explanations for fitted credit-risk classifiers."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ShapResult:
    """SHAP attributions and class-1 prediction metadata."""

    values: np.ndarray
    base_value: float
    feature_names: tuple[str, ...]
    predictions: np.ndarray
    explainer_type: str

    def global_importance(self) -> pd.DataFrame:
        """Return mean absolute SHAP value by feature, sorted descending."""
        importance = np.mean(np.abs(self.values), axis=0)
        return pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": importance}).sort_values(
            "mean_abs_shap", ascending=False, ignore_index=True
        )


def _positive_probabilities(model, features) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim == 1:
        return probabilities
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Model does not expose positive class 1; found {classes!r}.")
    return probabilities[:, classes.index(1)]


def _as_dense(values) -> np.ndarray:
    return values.toarray() if sparse.issparse(values) else np.asarray(values)


def _select_positive_shap(values) -> np.ndarray:
    if isinstance(values, list):
        if len(values) < 2:
            return np.asarray(values[0])
        return np.asarray(values[1])
    array = np.asarray(values)
    if array.ndim == 3:
        # SHAP versions/explainers may put class axis last or first.
        if array.shape[-1] == 2:
            array = array[:, :, 1]
        elif array.shape[0] == 2:
            array = array[1]
    return array


def explain_shap(
    model,
    background: pd.DataFrame,
    examples: pd.DataFrame,
    *,
    max_background: int = 40,
    kernel_samples: int = 200,
    random_seed: int = 42,
) -> ShapResult:
    """Explain positive-class probabilities, using TreeExplainer when suitable.

    Tree models inside a preprocessing Pipeline use TreeExplainer on transformed
    features. Other model APIs, including the custom BNN, use model-agnostic
    KernelExplainer on raw DataFrame columns. SHAP explains feature contribution
    to the fitted model output; it does not measure predictive uncertainty.
    """
    if not isinstance(background, pd.DataFrame) or not isinstance(examples, pd.DataFrame):
        raise TypeError("background and examples must be pandas DataFrames.")
    if list(background.columns) != list(examples.columns):
        raise ValueError("Background and example DataFrames must have identical columns and order.")
    if len(background) == 0 or len(examples) == 0 or max_background <= 0 or kernel_samples <= 0:
        raise ValueError("Background/examples must be non-empty and sample limits must be positive.")
    import shap

    rng = np.random.default_rng(random_seed)
    selected = rng.choice(len(background), min(max_background, len(background)), replace=False)
    background_sample = background.iloc[selected]
    if isinstance(model, Pipeline) and len(model.steps) >= 2:
        estimator = model.steps[-1][1]
        supported_tree = isinstance(estimator, (DecisionTreeClassifier, RandomForestClassifier)) or (
            estimator.__class__.__module__.startswith("xgboost")
        )
        if supported_tree:
            transformer = model[:-1]
            bg_transformed = _as_dense(transformer.transform(background_sample))
            example_transformed = _as_dense(transformer.transform(examples))
            feature_names = tuple(transformer.get_feature_names_out())
            explainer = shap.TreeExplainer(
                estimator,
                data=bg_transformed,
                model_output="probability",
                feature_perturbation="interventional",
            )
            raw_values = explainer.shap_values(example_transformed, check_additivity=False)
            base = explainer.expected_value
            positive_base = float(np.asarray(base).reshape(-1)[-1])
            predictions = _positive_probabilities(model, examples)
            values = _select_positive_shap(raw_values)
            return ShapResult(values, positive_base, feature_names, predictions, "TreeExplainer")

    columns = list(examples.columns)

    def prediction_function(values):
        frame = pd.DataFrame(values, columns=columns)
        return _positive_probabilities(model, frame)

    explainer = shap.KernelExplainer(prediction_function, background_sample, link="identity")
    values = _select_positive_shap(explainer.shap_values(examples, nsamples=kernel_samples))
    base = np.asarray(explainer.expected_value).reshape(-1)[-1]
    predictions = _positive_probabilities(model, examples)
    return ShapResult(values, float(base), tuple(columns), predictions, "KernelExplainer")
