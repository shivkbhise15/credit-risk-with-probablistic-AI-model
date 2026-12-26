"""Monte Carlo posterior predictive analysis using a saved Phase 3 BNN."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import load_csv
from credit_risk.data.validation import validate_binary_target
from credit_risk.evaluation.metrics import binary_metrics
from credit_risk.models.bayesian_training import BayesianNNTrainer


def _resolve_positive_label(series: pd.Series, requested: str):
    matches = [value for value in series.dropna().unique().tolist() if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed label.")
    return matches[0]


def run(csv_path: str, checkpoint: str, target: str, positive_label: str, *, seed: int = 42,
        n_samples: int = 100, sample_seed: int = 2026,
        output_dir: str = "artifacts") -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate uncertainty for validation rows; final test rows remain untouched."""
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
    trainer = BayesianNNTrainer.load(checkpoint)
    prediction = trainer.predict_mc(X_validation, n_samples=n_samples, seed=sample_seed)
    metrics = binary_metrics(y_validation, prediction.default_probability)
    applicants = pd.DataFrame(prediction.to_records(), index=X_validation.index)
    applicants.index.name = "original_row_index"
    applicants["observed_positive_label"] = y_validation
    root = Path(output_dir)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    applicants.to_csv(results_dir / "bayesian_nn_mc_validation.csv")
    np.savez_compressed(results_dir / "bayesian_nn_mc_probability_samples.npz", samples=prediction.samples)
    aggregate = {
        "mean_predictive_variance": float(prediction.predictive_variance.mean()),
        "mean_predictive_entropy": float(prediction.predictive_entropy.mean()),
        "mean_expected_entropy": float(prediction.expected_entropy.mean()),
        "mean_epistemic_uncertainty": float(prediction.epistemic_uncertainty.mean()),
    }
    summary = {
        "dataset_path": str(Path(csv_path)), "checkpoint": str(Path(checkpoint)),
        "target_column": target, "positive_label": str(positive),
        "split_seed": seed, "posterior_sample_seed": sample_seed,
        "posterior_samples": n_samples, "train_rows": len(X_train),
        "validation_rows": len(X_validation), "held_out_test_rows": len(X_test),
        "test_evaluated": False,
        "metric_prediction_basis": "Monte Carlo posterior predictive mean",
        "classification_and_probability_metrics": metrics,
        "uncertainty_aggregates": aggregate,
        "entropy_units": "nats",
        "interpretation": {
            "predictive_variance": "variance across sampled model default probabilities; epistemic variation",
            "predictive_entropy": "total predictive uncertainty H(E[p])",
            "expected_entropy": "expected conditional Bernoulli entropy E[H(p)]; aleatoric component",
            "epistemic_uncertainty": "mutual information H(E[p])-E[H(p)]",
        },
    }
    (results_dir / "bayesian_nn_mc_run_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return applicants, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint", default="artifacts/models/bayesian_nn.pt")
    parser.add_argument("--target", required=True)
    parser.add_argument("--positive-label", required=True)
    parser.add_argument("--seed", type=int, default=42, help="Must match the checkpoint's train/validation split")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--sample-seed", type=int, default=2026)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    applicants, metrics = run(
        args.csv, args.checkpoint, args.target, args.positive_label,
        seed=args.seed, n_samples=args.n_samples, sample_seed=args.sample_seed,
        output_dir=args.output_dir,
    )
    print(f"Applicants with uncertainty: {len(applicants)}")
    print(metrics)
    print(applicants[["default_probability", "predictive_variance", "predictive_entropy",
                      "expected_entropy", "epistemic_uncertainty"]].mean())


if __name__ == "__main__":
    main()
