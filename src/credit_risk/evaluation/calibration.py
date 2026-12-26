"""Probability calibration summaries and fixed-bin calibration tables."""

import numpy as np
import pandas as pd


def expected_calibration_error(y_true, probabilities, n_bins: int = 10) -> float:
    """Compute uniform-bin ECE: weighted absolute gap between confidence and frequency."""
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if n_bins < 1 or len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("Inputs must be aligned/non-empty and n_bins positive.")
    if not np.isin(truth, [0, 1]).all() or not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1].")
    bin_ids = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for index in range(n_bins):
        selected = bin_ids == index
        if selected.any():
            weight = float(selected.mean())
            ece += weight * abs(float(probs[selected].mean()) - float(truth[selected].mean()))
    return float(ece)


def calibration_table(y_true, probabilities, *, model_name: str, partition: str,
                      n_bins: int = 10) -> pd.DataFrame:
    """Return counts and observed/predicted positive rates per uniform bin."""
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(truth) == 0 or len(truth) != len(probs) or n_bins < 1:
        raise ValueError("Inputs must be aligned/non-empty and n_bins positive.")
    bin_ids = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    rows = []
    for index in range(n_bins):
        selected = bin_ids == index
        if selected.any():
            rows.append({
                "model": model_name, "partition": partition, "bin": index,
                "count": int(selected.sum()), "mean_predicted_probability": float(probs[selected].mean()),
                "observed_positive_fraction": float(truth[selected].mean()),
            })
    return pd.DataFrame(rows)
