"""Explicit, local-only CSV loading for research datasets."""

from pathlib import Path

import pandas as pd


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a header-bearing CSV, failing with a useful message if unavailable."""
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV dataset not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError(f"CSV dataset has no rows: {csv_path}")
    if frame.columns.has_duplicates:
        raise ValueError("CSV contains duplicate column names; rename them before loading.")
    return frame
