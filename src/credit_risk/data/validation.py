"""Dataset checks and descriptive audit summaries."""

from collections.abc import Hashable

import pandas as pd


def validate_binary_target(frame: pd.DataFrame, target: str, positive_label: Hashable) -> pd.Series:
    """Return target encoded as 0/1, with the explicitly chosen positive label as 1."""
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not present.")
    observed = frame[target].dropna().unique().tolist()
    if frame[target].isna().any():
        raise ValueError("Target contains missing values; resolve these before supervised learning.")
    if len(observed) != 2:
        raise ValueError(f"Binary target must contain exactly two observed labels; found {observed!r}.")
    if positive_label not in observed:
        raise ValueError(f"Positive label {positive_label!r} is not observed; found {observed!r}.")
    return (frame[target] == positive_label).astype("int8").rename(target)


def audit_dataset(frame: pd.DataFrame, target: str | None = None) -> dict[str, object]:
    """Return non-mutating shape, missingness, duplicate, and class summaries."""
    summary: dict[str, object] = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_by_column": frame.isna().sum().astype(int).to_dict(),
        "dtypes": frame.dtypes.astype(str).to_dict(),
    }
    if target is not None:
        if target not in frame.columns:
            raise ValueError(f"Target column {target!r} is not present.")
        summary["target_counts"] = frame[target].value_counts(dropna=False).to_dict()
        summary["target_prevalence"] = frame[target].value_counts(normalize=True, dropna=False).to_dict()
    return summary


def remove_exact_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with exact duplicate rows removed (first occurrence kept)."""
    return frame.drop_duplicates(keep="first").reset_index(drop=True)
