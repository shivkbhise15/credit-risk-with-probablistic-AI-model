"""Command-line runner for reproducible conventional baseline experiments."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import load_csv
from credit_risk.data.validation import validate_binary_target
from credit_risk.models.training import metrics_table, save_model_artifacts, train_classical_models


def _positive_label(observed: pd.Series, requested: str):
    """Resolve a CLI string to one observed label without ambiguous guessing."""
    values = observed.dropna().unique().tolist()
    matches = [value for value in values if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed target value {values!r}.")
    return matches[0]


def run(csv_path: str, target: str, positive_label: str, *, seed: int = 42,
        output_dir: str = "artifacts") -> pd.DataFrame:
    """Load a real CSV, create train/validation/test partitions, and fit baselines."""
    frame = load_csv(csv_path)
    if target not in frame:
        raise ValueError(f"Target column {target!r} is not present in the CSV.")
    positive = _positive_label(frame[target], positive_label)
    y = validate_binary_target(frame, target, positive)
    X = frame.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature besides the target.")
    X_development, X_test, y_development, _y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development, y_development, test_size=0.25, stratify=y_development, random_state=seed
    )
    models = train_classical_models(X_train, y_train, X_validation, y_validation, random_seed=seed)
    root = Path(output_dir)
    save_model_artifacts(models, root / "models")
    (root / "results").mkdir(parents=True, exist_ok=True)
    table = metrics_table(models)
    table.to_csv(root / "results" / "conventional_validation_metrics.csv")
    pd.Series({
        "dataset_path": str(Path(csv_path)), "target_column": target,
        "positive_label": str(positive), "random_seed": seed,
        "train_rows": len(X_train), "validation_rows": len(X_validation),
        "held_out_test_rows": len(X_test), "validation_only_metrics": True,
        "test_evaluated": False,
        "python_version": __import__("sys").version.split()[0],
        "package_versions": {
            package: _package_version(package)
            for package in ("numpy", "pandas", "scikit-learn", "xgboost")
        },
    }).to_json(root / "results" / "run_metadata.json", indent=2)
    return table


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to a documented, header-bearing local CSV")
    parser.add_argument("--target", required=True, help="Binary target column name")
    parser.add_argument("--positive-label", required=True, help="Observed label meaning bad/default risk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    print(run(args.csv, args.target, args.positive_label, seed=args.seed, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
