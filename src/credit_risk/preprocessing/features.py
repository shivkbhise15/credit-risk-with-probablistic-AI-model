"""Conservative feature engineering that requires explicit source mappings."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def add_ratios(frame: pd.DataFrame, definitions: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """Add named numerator/denominator ratios only from caller-declared columns.

    Zero denominators become missing values for downstream training-fitted
    imputation. Existing feature names are rejected to avoid silent overwrites.
    """
    result = frame.copy()
    for new_name, (numerator, denominator) in definitions.items():
        missing = [name for name in (numerator, denominator) if name not in result.columns]
        if missing:
            raise ValueError(f"Cannot derive {new_name!r}; source columns absent: {missing!r}.")
        if new_name in result.columns:
            raise ValueError(f"Engineered feature {new_name!r} already exists.")
        denom = pd.to_numeric(result[denominator], errors="raise").replace(0, np.nan)
        numer = pd.to_numeric(result[numerator], errors="raise")
        result[new_name] = numer / denom
    return result
