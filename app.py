"""Streamlit research dashboard for the Credit Risk Assessment project."""

from __future__ import annotations

import io
import json
import sys
from time import perf_counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.data.validation import audit_dataset, validate_binary_target
from credit_risk.evaluation.metrics import binary_metrics
from credit_risk.models.bayesian_training import BayesianNNConfig, BayesianNNTrainer
from credit_risk.models.classical import build_classical_models
from credit_risk.models.probabilistic import build_additional_probabilistic_models
from credit_risk.models.training import TrainedModel, positive_probabilities, save_model_artifacts
from credit_risk.preprocessing.pipeline import build_preprocessor, infer_feature_types

st.set_page_config(page_title="Credit Risk Research Dashboard", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def _read_csv_bytes(payload: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(payload))


@st.cache_data(show_spinner=False)
def _load_default_dataset() -> tuple[pd.DataFrame | None, str | None]:
    config_path = ROOT / "config" / "config.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        data_path = ROOT / config["data"]["path"]
        if not data_path.is_file():
            return None, f"Configured CSV does not exist: {data_path}"
        return pd.read_csv(data_path), None
    except Exception as error:
        return None, f"Could not load configured dataset: {error}"


def _positive_label(series: pd.Series, requested: str):
    matches = [value for value in series.dropna().unique() if str(value) == requested]
    if len(matches) != 1:
        raise ValueError(f"Positive label {requested!r} must match exactly one observed target value.")
    return matches[0]


def _partition(features, target, seed: int = 42):
    from sklearn.model_selection import train_test_split

    x_development, x_test, y_development, y_test = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=seed
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_development, y_development, test_size=0.25, stratify=y_development, random_state=seed
    )
    return x_train, x_validation, y_train, y_validation, x_test, y_test


def _experiment_models() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    folders = [ROOT / "artifacts" / "models"]
    experiments = ROOT / "artifacts" / "experiments"
    if experiments.exists():
        folders.extend(run / "models" for run in experiments.glob("*"))
    for folder in folders:
        if folder.is_dir():
            for path in folder.glob("*.joblib"):
                label = path.stem if folder == ROOT / "artifacts" / "models" else f"{folder.parent.name}/{path.stem}"
                paths[label] = path
            for path in folder.glob("*.pt"):
                label = path.stem if folder == ROOT / "artifacts" / "models" else f"{folder.parent.name}/{path.stem}"
                paths[label] = path
    return paths


def _train_selected(frame: pd.DataFrame, target_name: str, positive_label: str,
                    selected: list[str], *, seed: int, bnn_epochs: int, progress) -> tuple[Path, pd.DataFrame]:
    positive = _positive_label(frame[target_name], positive_label)
    target = validate_binary_target(frame, target_name, positive)
    features = frame.drop(columns=[target_name])
    x_train, x_validation, y_train, y_validation, _x_test, _y_test = _partition(features, target, seed)
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = ROOT / "artifacts" / "experiments" / run_id
    model_dir = run_dir / "models"
    results_dir = run_dir / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    trained: dict[str, TrainedModel] = {}
    metric_rows: dict[str, dict[str, float]] = {}
    total = max(1, len(selected))

    classical = build_classical_models(seed)
    additional = build_additional_probabilistic_models(seed)
    for index, name in enumerate(selected):
        if name in classical:
            started = perf_counter()
            estimator = classical[name]()
            numeric, categorical = infer_feature_types(x_train)
            from sklearn.pipeline import Pipeline
            model = Pipeline([("preprocess", build_preprocessor(numeric, categorical)), ("classifier", estimator)])
            model.fit(x_train, y_train)
            duration = perf_counter() - started
            probability = positive_probabilities(model, x_validation)
            metric_rows[name] = binary_metrics(y_validation, probability)
            trained[name] = TrainedModel(name, model, metric_rows[name], duration,
                                         {"seed": seed, "estimator": estimator.get_params()})
        elif name in additional:
            started = perf_counter()
            model = additional[name]
            model.fit(x_train, y_train)
            duration = perf_counter() - started
            probability = positive_probabilities(model, x_validation)
            metric_rows[name] = binary_metrics(y_validation, probability)
            trained[name] = TrainedModel(name, model, metric_rows[name], duration,
                                         {"seed": seed, "model_type": type(model).__name__})
        elif name == "bayesian_nn":
            started = perf_counter()
            trainer = BayesianNNTrainer(BayesianNNConfig(epochs=bnn_epochs, random_seed=seed)).fit(x_train, y_train)
            duration = perf_counter() - started
            probability = trainer.predict_proba(x_validation)
            metric_rows[name] = binary_metrics(y_validation, probability)
            trainer.save(model_dir / "bayesian_nn.pt")
            pd.DataFrame([metric_rows[name] | {"training_seconds": duration}]).to_csv(
                results_dir / "bayesian_nn_validation_metrics.csv", index=False
            )
        progress.progress((index + 1) / total, text=f"Trained {name}")

    save_model_artifacts(trained, model_dir)
    metrics = pd.DataFrame(metric_rows).T
    if len(metrics):
        metrics.to_csv(results_dir / "validation_metrics.csv", index_label="model")
    metadata = {
        "target": target_name, "positive_label": str(positive), "seed": seed,
        "train_rows": len(x_train), "validation_rows": len(x_validation),
        "held_out_test_rows": len(_x_test), "test_evaluated": False, "models": selected,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return run_dir, metrics


def _risk_category(probability: float, low: float, high: float, epistemic: float | None,
                   review_limit: float) -> str:
    if epistemic is not None and epistemic >= review_limit:
        return "Requires Further Assessment"
    if probability < low:
        return "Low Risk"
    if probability < high:
        return "Medium Risk"
    return "High Risk"


def _overview() -> None:
    st.title("Intelligent Credit Risk Assessment")
    st.caption("Academic research and decision-support prototype")
    st.warning("This dashboard is for research and learning. It is not a production banking system or an automated loan approval tool.")
    st.markdown("""
This project compares conventional classifiers with probabilistic AI. Conventional models can output a probability for bad credit risk. The custom Bayesian Neural Network learns distributions over weights and can estimate predictive uncertainty by sampling those weights. A class probability and an uncertainty measure answer different questions.

The framework uses a historical German Credit dataset as an initial research example. It does not establish current lending policy or generalize automatically to other populations.
""")
    st.subheader("Research workflow")
    st.markdown("""
1. Inspect data provenance, target meaning, missingness, and class balance.
2. Fit preprocessing and models on training rows only.
3. Compare validation performance and calibration.
4. Keep the final test set out of model selection.
5. Inspect feature explanations separately from predictive uncertainty.
""")


def _dataset_page(frame: pd.DataFrame, target_name: str) -> None:
    st.header("Dataset Explorer")
    summary = audit_dataset(frame, target_name if target_name in frame.columns else None)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", summary["rows"])
    c2.metric("Columns", summary["columns"])
    c3.metric("Exact duplicate rows", summary["duplicate_rows"])
    st.subheader("Column types and missing values")
    missing = pd.DataFrame({"column": list(summary["missing_by_column"]),
                            "missing": list(summary["missing_by_column"].values())})
    st.dataframe(pd.DataFrame({"dtype": summary["dtypes"], "missing": summary["missing_by_column"]}), width="stretch")
    if missing["missing"].max() > 0:
        st.plotly_chart(px.bar(missing.query("missing > 0"), x="column", y="missing", title="Missing values by column"), width="stretch")
    if target_name in frame.columns:
        counts = frame[target_name].value_counts(dropna=False).rename_axis("label").reset_index(name="count")
        st.plotly_chart(px.bar(counts, x="label", y="count", title="Target distribution"), width="stretch")
    numeric = frame.select_dtypes(include="number")
    if len(numeric.columns) >= 2:
        st.plotly_chart(px.imshow(numeric.corr(), text_auto=".2f", aspect="auto", title="Numeric feature correlation"), width="stretch")
    candidates = [column for column in frame.columns if column != target_name]
    if candidates:
        feature = st.selectbox("Feature distribution", candidates)
        if pd.api.types.is_numeric_dtype(frame[feature]):
            chart = px.histogram(frame, x=feature, color=target_name if target_name in frame else None,
                                 marginal="box", title=f"Distribution of {feature}")
        else:
            chart = px.histogram(frame, x=feature, color=target_name if target_name in frame else None,
                                 barmode="group", title=f"Category counts for {feature}")
        st.plotly_chart(chart, width="stretch")
    st.caption("Dataset schema and target labels must be interpreted using the recorded source documentation.")


def _training_page(frame: pd.DataFrame, target_name: str, positive_label: str) -> None:
    st.header("Model Training")
    st.write("Training runs save to a separate experiment folder and do not overwrite the locked final evaluation models or test results.")
    model_names = [
        "logistic_regression", "decision_tree", "random_forest", "support_vector_machine", "xgboost",
        "naive_bayes", "bayesian_network", "gaussian_process", "bayesian_nn",
    ]
    selected = st.multiselect("Models to train", model_names, default=[])
    epochs = st.slider("BNN epochs (used only when selected)", 5, 200, 50, 5)
    if st.button("Train selected models", type="primary", disabled=not selected):
        progress = st.progress(0.0, text="Preparing split")
        try:
            run_dir, metrics = _train_selected(frame, target_name, positive_label, selected,
                                               seed=42, bnn_epochs=epochs, progress=progress)
            st.success(f"Validation-only experiment saved to {run_dir.relative_to(ROOT)}")
            if not metrics.empty:
                st.dataframe(metrics, width="stretch")
            st.info("The experiment runner held out its test rows. It did not evaluate them.")
        except Exception as error:
            st.error(f"Training failed: {error}")


def _comparison_page() -> None:
    st.header("Model Comparison")
    final_path = ROOT / "artifacts" / "results" / "final_evaluation" / "final_model_comparison.csv"
    if final_path.is_file():
        st.subheader("Locked final evaluation report")
        table = pd.read_csv(final_path)
        st.dataframe(table, width="stretch")
        metric = st.selectbox("Compare test metric", ["test_roc_auc", "test_pr_auc", "test_brier_score", "test_f1", "test_ece"])
        chart = px.bar(table, x="model", y=metric, title=f"Final report: {metric}")
        st.plotly_chart(chart, width="stretch")
        st.caption("Thresholds were selected on validation data. The test set was evaluated once; these results are not used for training.")
    else:
        st.info("No final evaluation artifact is available yet. Train and evaluate documented data before interpreting model results.")
    experiments = ROOT / "artifacts" / "experiments"
    for path in sorted(experiments.glob("*/results/validation_metrics.csv")) if experiments.exists() else []:
        with st.expander(f"Validation-only experiment: {path.parents[1].name}"):
            st.dataframe(pd.read_csv(path), width="stretch")


def _assessment_page(frame: pd.DataFrame, target_name: str) -> None:
    st.header("Credit Risk Assessment")
    st.caption("Exploratory prediction for one input row. The displayed risk category is configurable and has not been validated as a lending policy.")
    model_paths = _experiment_models()
    if not model_paths:
        st.info("Train a model first. No placeholder prediction is shown.")
        return
    selected_name = st.selectbox("Saved model", sorted(model_paths))
    feature_columns = [column for column in frame.columns if column != target_name]
    st.write("Enter values using this dataset's documented feature definitions and units.")
    values = {}
    with st.form("assessment_form"):
        columns = st.columns(2)
        for index, name in enumerate(feature_columns):
            series = frame[name]
            with columns[index % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    median = float(series.median())
                    step = 1.0 if pd.api.types.is_integer_dtype(series) else 0.1
                    values[name] = st.number_input(name, value=median, step=step)
                else:
                    options = list(pd.unique(series.dropna()))
                    values[name] = st.selectbox(name, options, format_func=str)
        low = st.slider("Low-risk upper probability", 0.05, 0.45, 0.20, 0.01)
        high = st.slider("High-risk lower probability", low + 0.05, 0.95, max(0.5, low + 0.05), 0.01)
        review_limit = st.number_input("BNN epistemic uncertainty threshold for further assessment (nats)",
                                       min_value=0.0, max_value=1.0, value=0.01, step=0.001,
                                       help="User-set exploratory threshold, not a validated operating rule.")
        samples = st.number_input("BNN posterior draws", min_value=10, max_value=1000, value=100, step=10)
        submitted = st.form_submit_button("Estimate risk", type="primary")
    if not submitted:
        return
    applicant = pd.DataFrame([values], columns=feature_columns)
    path = model_paths[selected_name]
    try:
        epistemic = None
        if path.suffix == ".pt":
            trainer = BayesianNNTrainer.load(path)
            result = trainer.predict_mc(applicant, n_samples=int(samples), seed=2026)
            probability = float(result.default_probability[0])
            epistemic = float(result.epistemic_uncertainty[0])
            st.write("Model-specific Monte Carlo uncertainty (nats except variance):")
            metric_cols = st.columns(5)
            metric_cols[0].metric("Predictive variance", f"{result.predictive_variance[0]:.5f}")
            metric_cols[1].metric("Predictive entropy", f"{result.predictive_entropy[0]:.4f}")
            metric_cols[2].metric("Expected entropy", f"{result.expected_entropy[0]:.4f}")
            metric_cols[3].metric("Epistemic / MI", f"{epistemic:.5f}")
            metric_cols[4].metric("Posterior draws", int(samples))
        else:
            model = joblib.load(path)
            probability = float(positive_probabilities(model, applicant)[0])
            st.info("This model supplies a class probability, not a posterior parameter-uncertainty estimate.")
        category = _risk_category(probability, low, high, epistemic, review_limit)
        st.metric("Predicted bad-risk probability", f"{probability:.1%}")
        st.subheader(category)
        st.session_state["last_assessment"] = {
            "model": selected_name, "probability": probability, "category": category,
            "epistemic_uncertainty": epistemic,
        }
    except Exception as error:
        st.error(f"Prediction failed: {error}")


def _explainability_page() -> None:
    st.header("Explainability")
    st.write("SHAP and LIME describe feature contributions to fitted model outputs. They do not estimate predictive uncertainty or establish causality.")
    root = ROOT / "artifacts" / "results"
    paths = sorted([*root.glob("shap_*.csv"), *root.glob("lime_*.csv")])
    if not paths:
        st.info("No explanation artifacts are available. Generate them with the documented explainability runner.")
        return
    selected = st.selectbox("Explanation artifact", paths, format_func=lambda path: path.name)
    table = pd.read_csv(selected)
    st.dataframe(table, width="stretch")
    if "feature" in table.columns and "mean_abs_shap" in table.columns:
        st.plotly_chart(px.bar(table.head(20), x="mean_abs_shap", y="feature", orientation="h",
                               title="Mean absolute SHAP contribution"), width="stretch")
    metadata = selected.with_name(selected.stem + "_metadata.json")
    if metadata.is_file():
        st.json(json.loads(metadata.read_text(encoding="utf-8")))


def _uncertainty_page() -> None:
    st.header("Uncertainty Analysis")
    st.write("The BNN's posterior predictive uncertainty is model-specific. Predictive entropy is total uncertainty; expected entropy and mutual information separate conditional outcome uncertainty from epistemic uncertainty under the learned posterior.")
    path = ROOT / "artifacts" / "results" / "bayesian_nn_mc_validation.csv"
    metadata_path = ROOT / "artifacts" / "results" / "bayesian_nn_mc_run_metadata.json"
    if not path.is_file():
        st.info("No BNN Monte Carlo uncertainty artifact is available yet.")
        return
    table = pd.read_csv(path)
    st.dataframe(table.head(50), width="stretch")
    feature = st.selectbox("Uncertainty quantity", ["predictive_variance", "predictive_entropy", "expected_entropy", "epistemic_uncertainty"])
    st.plotly_chart(px.histogram(table, x=feature, nbins=30, title=f"Validation distribution: {feature}"), width="stretch")
    if metadata_path.is_file():
        st.json(json.loads(metadata_path.read_text(encoding="utf-8"))["uncertainty_aggregates"])


def _research_results_page() -> None:
    st.header("Research Results")
    root = ROOT / "artifacts" / "results" / "final_evaluation"
    table_path = root / "final_model_comparison.csv"
    if not table_path.is_file():
        st.info("The final evaluation report has not been created. No results are fabricated.")
        return
    table = pd.read_csv(table_path)
    st.dataframe(table, width="stretch")
    plots = root / "plots"
    for filename, caption in [
        ("test_roc_curves.png", "ROC curves"),
        ("test_precision_recall_curves.png", "Precision-recall curves"),
        ("test_calibration_curves.png", "Calibration curves"),
        ("test_brier_scores.png", "Brier score comparison"),
        ("test_confusion_matrices.png", "Confusion matrices at validation-selected thresholds"),
    ]:
        image = plots / filename
        if image.is_file():
            st.image(str(image), caption=caption, width="stretch")
    st.caption("This locked test report is descriptive of one split and dataset. It is not a production credit policy.")


def main() -> None:
    default, error = _load_default_dataset()
    st.sidebar.title("Research dashboard")
    upload = st.sidebar.file_uploader("Use a CSV dataset", type=["csv"])
    if upload is not None:
        try:
            frame = _read_csv_bytes(upload.getvalue())
        except Exception as issue:
            st.error(f"Could not read uploaded CSV: {issue}")
            return
    elif default is not None:
        frame = default
        st.sidebar.caption("Using configured local CSV")
    else:
        st.sidebar.error(error or "No dataset configured")
        frame = None

    page = st.sidebar.radio("Section", [
        "Project Overview", "Dataset Explorer", "Model Training", "Model Comparison",
        "Credit Risk Assessment", "Explainability", "Uncertainty Analysis", "Research Results",
    ])
    if frame is not None and len(frame.columns):
        config = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
        default_target = config.get("data", {}).get("target_column")
        target_index = frame.columns.tolist().index(default_target) if default_target in frame.columns else 0
        target_name = st.sidebar.selectbox("Target column", frame.columns.tolist(), index=target_index)
        target_values = frame[target_name].dropna().unique().tolist()
        positive_default = str(config.get("data", {}).get("positive_label", ""))
        positive_index = next((i for i, value in enumerate(target_values) if str(value) == positive_default), 0)
        positive_label = str(st.sidebar.selectbox("Positive/bad-risk label", target_values, index=positive_index, format_func=str))
    else:
        target_name, positive_label = "", ""

    if page == "Project Overview":
        _overview()
    elif page == "Dataset Explorer":
        if frame is None:
            st.info("Upload or configure a CSV to explore data.")
        else:
            _dataset_page(frame, target_name)
    elif page == "Model Training":
        if frame is None or target_name not in frame:
            st.info("Upload a CSV with a valid target column before training.")
        else:
            _training_page(frame, target_name, positive_label)
    elif page == "Model Comparison":
        _comparison_page()
    elif page == "Credit Risk Assessment":
        if frame is None:
            st.info("Upload the feature schema associated with a saved model.")
        else:
            _assessment_page(frame, target_name)
    elif page == "Explainability":
        _explainability_page()
    elif page == "Uncertainty Analysis":
        _uncertainty_page()
    elif page == "Research Results":
        _research_results_page()


if __name__ == "__main__":
    main()
