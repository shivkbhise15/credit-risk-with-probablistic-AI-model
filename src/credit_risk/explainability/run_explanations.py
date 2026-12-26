"""Generate reproducible SHAP and LIME artifacts for saved baseline models."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import load_csv
from credit_risk.data.validation import validate_binary_target
from credit_risk.explainability.lime_explainer import explain_lime
from credit_risk.explainability.predictors import BayesianPosteriorPredictor
from credit_risk.explainability.shap_explainer import explain_shap
from credit_risk.models.bayesian_training import BayesianNNTrainer


def _resolve_positive_label(series: pd.Series, requested: str):
    matches = [value for value in series.dropna().unique().tolist() if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed label.")
    return matches[0]


def run(csv_path: str, *, target: str, positive_label: str, seed: int = 42,
        background_rows: int = 30, explained_rows: int = 10,
        kernel_samples: int = 120, lime_samples: int = 500,
        bnn_samples: int = 12, output_dir: str = "artifacts/results") -> dict[str, Path]:
    frame = load_csv(csv_path)
    positive = _resolve_positive_label(frame[target], positive_label)
    y = validate_binary_target(frame, target, positive)
    X = frame.drop(columns=[target])
    X_development, _X_test, y_development, _y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_validation, _y_train, _y_validation = train_test_split(
        X_development, y_development, test_size=0.25, stratify=y_development, random_state=seed
    )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    background = X_train.sample(min(background_rows, len(X_train)), random_state=seed)
    examples = X_validation.iloc[:min(explained_rows, len(X_validation))]
    outputs: dict[str, Path] = {}

    forest = joblib.load("artifacts/models/random_forest.joblib")
    forest_shap = explain_shap(
        forest, background, examples, max_background=background_rows, random_seed=seed
    )
    path = root / "shap_random_forest_global.csv"
    forest_shap.global_importance().to_csv(path, index=False)
    outputs["shap_random_forest_global"] = path
    path = root / "shap_random_forest_local.csv"
    local = pd.DataFrame(forest_shap.values, columns=forest_shap.feature_names, index=examples.index)
    local.insert(0, "default_probability", forest_shap.predictions)
    local.insert(0, "base_value", forest_shap.base_value)
    local.to_csv(path, index_label="original_row_index")
    outputs["shap_random_forest_local"] = path

    logistic = joblib.load("artifacts/models/logistic_regression.joblib")
    logistic_lime = explain_lime(
        logistic, X_train, examples.iloc[0], num_features=min(10, X.shape[1]),
        num_samples=lime_samples, random_seed=seed,
    )
    path = root / "lime_logistic_regression_local.csv"
    pd.DataFrame(logistic_lime.contributions, columns=["feature_condition", "contribution"]).to_csv(path, index=False)
    outputs["lime_logistic_regression_local"] = path
    path = root / "lime_logistic_regression_local_metadata.json"
    path.write_text(json.dumps({
        "local_score": logistic_lime.local_score, "local_prediction": logistic_lime.local_prediction,
        "model_probabilities": logistic_lime.model_probabilities, "intercept": logistic_lime.intercept,
    }, indent=2), encoding="utf-8")
    outputs["lime_logistic_regression_local_metadata"] = path

    bnn = BayesianNNTrainer.load("artifacts/models/bayesian_nn.pt")
    posterior_predictor = BayesianPosteriorPredictor(bnn, n_samples=bnn_samples, sample_seed=seed)
    bnn_shap = explain_shap(
        posterior_predictor, background, examples.iloc[:min(2, len(examples))],
        max_background=min(background_rows, 10), kernel_samples=kernel_samples, random_seed=seed,
    )
    path = root / "shap_bnn_posterior_predictive_local.csv"
    bnn_local = pd.DataFrame(bnn_shap.values, columns=bnn_shap.feature_names,
                             index=examples.index[:len(bnn_shap.values)])
    bnn_local.insert(0, "posterior_predictive_mean", bnn_shap.predictions)
    bnn_local.insert(0, "base_value", bnn_shap.base_value)
    bnn_local.to_csv(path, index_label="original_row_index")
    outputs["shap_bnn_posterior_predictive_local"] = path

    bnn_lime = explain_lime(
        posterior_predictor, X_train, examples.iloc[0], num_features=min(10, X.shape[1]),
        num_samples=lime_samples, random_seed=seed,
    )
    path = root / "lime_bnn_posterior_predictive_local.csv"
    pd.DataFrame(bnn_lime.contributions, columns=["feature_condition", "contribution"]).to_csv(path, index=False)
    outputs["lime_bnn_posterior_predictive_local"] = path
    path = root / "lime_bnn_posterior_predictive_local_metadata.json"
    path.write_text(json.dumps({
        "local_score": bnn_lime.local_score, "local_prediction": bnn_lime.local_prediction,
        "model_probabilities": bnn_lime.model_probabilities, "intercept": bnn_lime.intercept,
        "bnn_posterior_draws_per_query": bnn_samples,
        "bnn_posterior_draw_seed": seed,
    }, indent=2), encoding="utf-8")
    outputs["lime_bnn_posterior_predictive_local_metadata"] = path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--positive-label", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--background-rows", type=int, default=30)
    parser.add_argument("--explained-rows", type=int, default=10)
    parser.add_argument("--kernel-samples", type=int, default=120)
    parser.add_argument("--lime-samples", type=int, default=500)
    parser.add_argument("--bnn-samples", type=int, default=12)
    parser.add_argument("--output-dir", default="artifacts/results")
    args = parser.parse_args()
    outputs = run(
        args.csv, target=args.target, positive_label=args.positive_label, seed=args.seed,
        background_rows=args.background_rows, explained_rows=args.explained_rows,
        kernel_samples=args.kernel_samples, lime_samples=args.lime_samples,
        bnn_samples=args.bnn_samples, output_dir=args.output_dir,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
