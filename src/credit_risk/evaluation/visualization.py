"""Matplotlib plots for held-out research comparison artifacts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, precision_recall_curve, roc_curve

from credit_risk.evaluation.calibration import calibration_table


def save_research_plots(y_test, probability_predictions: dict[str, np.ndarray], output_dir: str | Path,
                        thresholds: dict[str, float] | None = None) -> None:
    """Save ROC, PR, calibration, Brier, and confusion-matrix charts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, probabilities in probability_predictions.items():
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out test ROC curves")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "test_roc_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, probabilities in probability_predictions.items():
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        ax.plot(recall, precision, label=name)
    ax.set(xlabel="Recall", ylabel="Precision", title="Held-out test precision-recall curves")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "test_precision_recall_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect calibration")
    for name, probabilities in probability_predictions.items():
        table = calibration_table(y_test, probabilities, model_name=name, partition="test", n_bins=10)
        ax.plot(table["mean_predicted_probability"], table["observed_positive_fraction"], marker="o", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction", title="Held-out test calibration")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "test_calibration_curves.png", dpi=160)
    plt.close(fig)

    names = list(probability_predictions)
    brier_scores = [brier_score_loss(y_test, probability_predictions[name]) for name in names]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(names, brier_scores)
    ax.set(ylabel="Brier score (lower is better)", title="Held-out test Brier scores")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(output / "test_brier_scores.png", dpi=160)
    plt.close(fig)

    n_columns = 3
    n_rows = int(np.ceil(len(names) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(4 * n_columns, 3.8 * n_rows), squeeze=False)
    for axis, name in zip(axes.flat, names):
        threshold = 0.5 if thresholds is None else thresholds[name]
        matrix = confusion_matrix(y_test, probability_predictions[name] >= threshold, labels=[0, 1])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(f"{name}\nthreshold={threshold:.3f}")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_xticks([0, 1], ["not bad", "bad"])
        axis.set_yticks([0, 1], ["not bad", "bad"])
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "test_confusion_matrices.png", dpi=160)
    plt.close(fig)


def save_summary_plots_from_tables(metrics_csv: str | Path, confusion_csv: str | Path,
                                   output_dir: str | Path) -> None:
    """Render Brier and confusion plots from already-computed result tables.

    This allows presentation updates without re-reading/evaluating held-out
    test predictions.
    """
    import pandas as pd

    metrics = pd.read_csv(metrics_csv)
    confusion = pd.read_csv(confusion_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(metrics["model"], metrics["test_brier_score"])
    ax.set(ylabel="Brier score (lower is better)", title="Held-out test Brier scores")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(output / "test_brier_scores.png", dpi=160)
    plt.close(fig)

    names = confusion["model"].tolist()
    n_columns = 3
    n_rows = int(np.ceil(len(names) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(4 * n_columns, 3.8 * n_rows), squeeze=False)
    for axis, row in zip(axes.flat, confusion.itertuples(index=False)):
        matrix = np.array([[row.true_negative, row.false_positive],
                           [row.false_negative, row.true_positive]])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(f"{row.model}\nthreshold={row.threshold:.3f}")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_xticks([0, 1], ["not bad", "bad"])
        axis.set_yticks([0, 1], ["not bad", "bad"])
        for r in range(2):
            for c in range(2):
                axis.text(c, r, str(matrix[r, c]), ha="center", va="center")
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "test_confusion_matrices.png", dpi=160)
    plt.close(fig)
