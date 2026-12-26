"""Train and compare Phase 5 additional probabilistic model families."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import load_csv
from credit_risk.data.validation import validate_binary_target
from credit_risk.evaluation.metrics import binary_metrics
from credit_risk.models.probabilistic import build_additional_probabilistic_models
from credit_risk.models.training import TrainedModel, metrics_table, positive_probabilities, save_model_artifacts


def _resolve_positive_label(series: pd.Series, requested: str):
    matches = [value for value in series.dropna().unique().tolist() if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed label.")
    return matches[0]


def run(csv_path: str, target: str, positive_label: str, *, seed: int = 42,
        output_dir: str = "artifacts") -> dict[str, TrainedModel]:
    frame = load_csv(csv_path)
    if target not in frame:
        raise ValueError(f"Target column {target!r} is not present in the CSV.")
    positive = _resolve_positive_label(frame[target], positive_label)
    y = validate_binary_target(frame, target, positive)
    X = frame.drop(columns=[target])
    X_development, X_test, y_development, _y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development, y_development, test_size=0.25, stratify=y_development, random_state=seed
    )
    trained: dict[str, TrainedModel] = {}
    for name, model in build_additional_probabilistic_models(seed).items():
        started = perf_counter()
        model.fit(X_train, y_train)
        duration = perf_counter() - started
        probabilities = positive_probabilities(model, X_validation)
        trained[name] = TrainedModel(
            name=name,
            pipeline=model,
            metrics=binary_metrics(y_validation, probabilities),
            training_seconds=duration,
            configuration={
                "random_seed": seed,
                "model_type": type(model).__name__,
                "parameters": {
                    key: value for key, value in vars(model).items()
                    if isinstance(value, (str, int, float, bool, type(None)))
                },
            },
        )
    root = Path(output_dir)
    save_model_artifacts(trained, root / "models")
    (root / "results").mkdir(parents=True, exist_ok=True)
    metrics_table(trained).to_csv(root / "results" / "additional_probabilistic_validation_metrics.csv")
    pd.Series({
        "dataset_path": str(Path(csv_path)), "target_column": target,
        "positive_label": str(positive), "random_seed": seed,
        "train_rows": len(X_train), "validation_rows": len(X_validation),
        "held_out_test_rows": len(X_test), "test_evaluated": False,
        "models": list(trained),
    }).to_json(root / "results" / "additional_probabilistic_run_metadata.json", indent=2)
    return trained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--positive-label", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    print(metrics_table(run(args.csv, args.target, args.positive_label,
                            seed=args.seed, output_dir=args.output_dir)))


if __name__ == "__main__":
    main()
