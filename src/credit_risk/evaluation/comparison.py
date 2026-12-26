"""Validation model-selection helpers and final held-out comparison."""

import numpy as np
from sklearn.metrics import f1_score

from credit_risk.evaluation.calibration import expected_calibration_error
from credit_risk.evaluation.metrics import binary_metrics


def select_f1_threshold(y_true, probabilities, candidates=None) -> float:
    """Select threshold by validation F1; ties prefer the value nearest 0.5."""
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("Validation labels and probabilities must be non-empty and aligned.")
    if candidates is None:
        candidates = np.linspace(0.05, 0.95, 181)
    candidates = np.asarray(candidates, dtype=float)
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if ((candidates <= 0) | (candidates >= 1)).any():
        raise ValueError("Threshold candidates must be strictly between 0 and 1.")
    scores = np.array([f1_score(truth, probs >= threshold, zero_division=0) for threshold in candidates])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    choice = best[np.argmin(np.abs(candidates[best] - 0.5))]
    return float(candidates[choice])


def evaluate_probability_predictions(y_true, probabilities, threshold: float, *, ece_bins: int = 10) -> dict[str, float]:
    """Combine classification, probability quality, and calibration metrics."""
    return binary_metrics(y_true, probabilities, threshold) | {
        "ece": expected_calibration_error(y_true, probabilities, ece_bins)
    }
