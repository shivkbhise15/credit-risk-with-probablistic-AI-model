"""Validation threshold selection and one final held-out test comparison."""

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import load_csv
from credit_risk.data.validation import validate_binary_target
from credit_risk.evaluation.calibration import calibration_table
from credit_risk.evaluation.comparison import evaluate_probability_predictions, select_f1_threshold
from credit_risk.evaluation.visualization import save_research_plots
from credit_risk.models.bayesian_training import BayesianNNTrainer
from credit_risk.models.training import positive_probabilities


MODEL_NAMES = (
    "logistic_regression", "decision_tree", "random_forest", "support_vector_machine", "xgboost",
    "naive_bayes", "bayesian_network", "gaussian_process", "bayesian_nn",
)


def _resolve_positive_label(series: pd.Series, requested: str):
    matches = [value for value in series.dropna().unique().tolist() if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed label.")
    return matches[0]


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _load_models(model_dir: str | Path) -> dict[str, object]:
    root = Path(model_dir)
    models: dict[str, object] = {}
    for name in MODEL_NAMES:
        if name == "bayesian_nn":
            models[name] = BayesianNNTrainer.load(root / "bayesian_nn.pt")
        else:
            models[name] = joblib.load(root / f"{name}.joblib")
    return models


def run(csv_path: str, *, target: str, positive_label: str, model_dir: str = "artifacts/models",
        split_seed: int = 42, mc_samples: int = 100, mc_seed: int = 2026,
        ece_bins: int = 10, output_dir: str = "artifacts/results/final_evaluation") -> pd.DataFrame:
    """Choose each threshold using validation F1; evaluate the test set once."""
    frame = load_csv(csv_path)
    if target not in frame:
        raise ValueError(f"Target column {target!r} is not present in the CSV.")
    positive = _resolve_positive_label(frame[target], positive_label)
    y = validate_binary_target(frame, target, positive)
    X = frame.drop(columns=[target])
    X_development, X_test, y_development, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=split_seed
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development, y_development, test_size=0.25, stratify=y_development, random_state=split_seed
    )
    models = _load_models(model_dir)
    validation_probabilities: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    if mc_samples < 2:
        raise ValueError("mc_samples must be at least 2.")
    for name, model in models.items():
        if name == "bayesian_nn":
            validation_probabilities[name] = model.predict_mc(
                X_validation, n_samples=mc_samples, seed=mc_seed
            ).default_probability
            test_probabilities[name] = model.predict_mc(
                X_test, n_samples=mc_samples, seed=mc_seed + 1
            ).default_probability
        else:
            validation_probabilities[name] = np.asarray(positive_probabilities(model, X_validation))
            test_probabilities[name] = np.asarray(positive_probabilities(model, X_test))

    rows = []
    calibration_rows = []
    confusion_rows = []
    selected_thresholds: dict[str, float] = {}
    curve_dir = Path(output_dir) / "curves"
    curve_dir.mkdir(parents=True, exist_ok=True)
    for name in MODEL_NAMES:
        val_prob = validation_probabilities[name]
        test_prob = test_probabilities[name]
        threshold = select_f1_threshold(y_validation, val_prob)
        selected_thresholds[name] = threshold
        val_metrics = evaluate_probability_predictions(y_validation, val_prob, threshold, ece_bins=ece_bins)
        test_metrics = evaluate_probability_predictions(y_test, test_prob, threshold, ece_bins=ece_bins)
        rows.append({
            "model": name,
            "validation_selected_threshold": threshold,
            **{f"validation_{key}": value for key, value in val_metrics.items()},
            **{f"test_{key}": value for key, value in test_metrics.items()},
        })
        for partition, truth, probs in (
            ("validation", y_validation, val_prob), ("test", y_test, test_prob)
        ):
            calibration_rows.append(calibration_table(
                truth, probs, model_name=name, partition=partition, n_bins=ece_bins
            ))
        matrix = confusion_matrix(y_test, test_prob >= threshold, labels=[0, 1])
        confusion_rows.append({
            "model": name, "threshold": threshold,
            "true_negative": int(matrix[0, 0]), "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]), "true_positive": int(matrix[1, 1]),
        })
        fpr, tpr, roc_thresholds = roc_curve(y_test, test_prob)
        pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr,
                      "threshold": np.pad(roc_thresholds, (0, max(0, len(fpr)-len(roc_thresholds))), constant_values=np.nan)[:len(fpr)]}).to_csv(
            curve_dir / f"{name}_roc.csv", index=False
        )
        precision, recall, pr_thresholds = precision_recall_curve(y_test, test_prob)
        padded_thresholds = np.pad(pr_thresholds, (0, max(0, len(precision)-len(pr_thresholds))), constant_values=np.nan)
        pd.DataFrame({"precision": precision, "recall": recall,
                      "threshold": padded_thresholds[:len(precision)]}).to_csv(
            curve_dir / f"{name}_precision_recall.csv", index=False
        )

    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(results_dir / "final_model_comparison.csv")
    pd.concat(calibration_rows, ignore_index=True).to_csv(results_dir / "calibration_bins.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(results_dir / "test_confusion_matrices.csv", index=False)
    save_research_plots(y_test, test_probabilities, results_dir / "plots", selected_thresholds)
    metadata = {
        "dataset_path": str(Path(csv_path)), "target_column": target, "positive_label": str(positive),
        "split_seed": split_seed, "train_rows": len(X_train),
        "validation_rows": len(X_validation), "test_rows": len(X_test),
        "threshold_selection": "maximum validation F1; ties prefer threshold nearest 0.5",
        "test_evaluation": "one final evaluation using validation-selected thresholds",
        "ece_bins": ece_bins, "bnn_posterior_samples": mc_samples, "bnn_validation_sample_seed": mc_seed,
        "bnn_test_sample_seed": mc_seed + 1,
        "package_versions": {name: _package_version(name) for name in
                              ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "shap", "lime")},
    }
    (results_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--positive-label", required=True)
    parser.add_argument("--model-dir", default="artifacts/models")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--mc-samples", type=int, default=100)
    parser.add_argument("--mc-seed", type=int, default=2026)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--output-dir", default="artifacts/results/final_evaluation")
    args = parser.parse_args()
    print(run(args.csv, target=args.target, positive_label=args.positive_label,
              model_dir=args.model_dir, split_seed=args.split_seed, mc_samples=args.mc_samples,
              mc_seed=args.mc_seed, ece_bins=args.ece_bins, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
