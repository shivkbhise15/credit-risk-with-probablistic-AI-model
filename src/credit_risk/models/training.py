"""Common train/validation workflow and model artifact persistence."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from credit_risk.evaluation.metrics import binary_metrics
from credit_risk.models.classical import build_classical_models, build_model_pipeline


@dataclass
class TrainedModel:
    """Fitted preprocessing + estimator and its validation summary."""

    name: str
    pipeline: object
    metrics: dict[str, float]
    training_seconds: float
    configuration: dict[str, object]


def positive_probabilities(pipeline, features) -> list[float]:
    """Extract P(class=1), respecting the estimator's learned class order."""
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError(f"Fitted estimator does not contain positive class 1: {classes!r}.")
    column = classes.index(1)
    return pipeline.predict_proba(features)[:, column].tolist()


def train_classical_models(
    X_train: pd.DataFrame,
    y_train,
    X_validation: pd.DataFrame,
    y_validation,
    *,
    random_seed: int = 42,
    threshold: float = 0.5,
    selected_models: list[str] | None = None,
) -> dict[str, TrainedModel]:
    """Fit selected baselines on identical training rows and score validation rows.

    The validation partition supports model comparison and later selection. Do
    not pass the final test set repeatedly during experimentation.
    """
    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError("Training and validation features must have identical columns in identical order.")
    if len(X_train) != len(y_train) or len(X_validation) != len(y_validation):
        raise ValueError("Feature and target row counts must match within each partition.")
    factories = build_classical_models(random_seed)
    names = selected_models or list(factories)
    unknown = sorted(set(names) - set(factories))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown!r}.")
    results: dict[str, TrainedModel] = {}
    for name in names:
        estimator = factories[name]()
        pipeline = build_model_pipeline(name, estimator, X_train, random_seed)
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        duration = perf_counter() - started
        probabilities = positive_probabilities(pipeline, X_validation)
        metrics = binary_metrics(y_validation, probabilities, threshold)
        results[name] = TrainedModel(
            name=name,
            pipeline=pipeline,
            metrics=metrics,
            training_seconds=duration,
            configuration={"random_seed": random_seed, "threshold": threshold, "estimator": estimator.get_params()},
        )
    return results


def save_model_artifacts(models: dict[str, TrainedModel], directory: str | Path) -> None:
    """Save each fitted pipeline and JSON metadata in a caller-selected folder."""
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    for name, result in models.items():
        joblib.dump(result.pipeline, output / f"{name}.joblib")
        metadata = {
            "name": result.name,
            "training_seconds": result.training_seconds,
            "configuration": result.configuration,
            "validation_metrics": result.metrics,
            "positive_class": 1,
            "probability_note": "Class probability estimate; not Bayesian parameter uncertainty.",
        }
        (output / f"{name}.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def metrics_table(models: dict[str, TrainedModel]) -> pd.DataFrame:
    """Return a model-by-metric validation summary table."""
    return pd.DataFrame({name: result.metrics | {"training_seconds": result.training_seconds}
                         for name, result in models.items()}).T.rename_axis("model")
