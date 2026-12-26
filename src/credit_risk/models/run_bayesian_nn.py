"""Train the in-house Bayesian neural network on the documented CSV split."""

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import load_csv
from credit_risk.data.validation import validate_binary_target
from credit_risk.evaluation.metrics import binary_metrics
from credit_risk.models.bayesian_training import BayesianNNConfig, BayesianNNTrainer


def _resolve_positive_label(series: pd.Series, requested: str):
    matches = [value for value in series.dropna().unique().tolist() if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed label.")
    return matches[0]


def run(csv_path: str, target: str, positive_label: str, *, seed: int = 42,
        epochs: int = 50, batch_size: int = 64, output_dir: str = "artifacts") -> dict[str, float]:
    """Fit BNN on train data; score validation posterior-mean-weight probabilities."""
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
    config = BayesianNNConfig(epochs=epochs, batch_size=batch_size, random_seed=seed)
    started = perf_counter()
    trainer = BayesianNNTrainer(config).fit(X_train, y_train)
    training_seconds = perf_counter() - started
    probabilities = trainer.predict_proba(X_validation)
    metrics = binary_metrics(y_validation, probabilities)

    root = Path(output_dir)
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)
    trainer.save(root / "models" / "bayesian_nn.pt")
    pd.DataFrame([metrics | {"training_seconds": training_seconds,
                            "prediction_basis": "sigmoid of posterior-mean weights; not MC posterior predictive"}]).to_csv(
        root / "results" / "bayesian_nn_validation_metrics.csv", index=False
    )
    metadata = {
        "dataset_path": str(Path(csv_path)), "target_column": target,
        "positive_label": str(positive), "random_seed": seed,
        "train_rows": len(X_train), "validation_rows": len(X_validation),
        "held_out_test_rows": len(X_test), "test_evaluated": False,
        "training_config": {**config.__dict__, "hidden_sizes": list(config.hidden_sizes)},
        "last_training_objective": trainer.history[-1],
        "prediction_basis": "posterior-mean-weight plug-in; Phase 4 will implement posterior predictive MC",
        "package_versions": {name: _version(name) for name in ("torch", "numpy", "pandas", "scikit-learn")},
    }
    (root / "results" / "bayesian_nn_run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metrics


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--positive-label", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    print(run(args.csv, args.target, args.positive_label, seed=args.seed,
              epochs=args.epochs, batch_size=args.batch_size, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
