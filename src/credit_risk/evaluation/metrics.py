"""Classification and probability-quality metrics for binary risk models."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true, probabilities, threshold: float = 0.5) -> dict[str, float]:
    """Calculate threshold and probability metrics for positive class 1."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")
    truth = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or probs.ndim != 1 or len(truth) != len(probs) or len(truth) == 0:
        raise ValueError("y_true and probabilities must be non-empty, aligned 1D arrays.")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("y_true must use binary labels 0 and 1.")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("probabilities must be finite values in [0, 1].")
    if np.unique(truth).size != 2:
        raise ValueError("Evaluation data must contain both classes for ROC-AUC and PR-AUC.")
    predicted = (probs >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "roc_auc": float(roc_auc_score(truth, probs)),
        "pr_auc": float(average_precision_score(truth, probs)),
        "log_loss": float(log_loss(truth, np.column_stack([1 - probs, probs]), labels=[0, 1])),
        "brier_score": float(brier_score_loss(truth, probs)),
    }
