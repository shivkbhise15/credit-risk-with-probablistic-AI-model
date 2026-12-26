"""Scikit-learn preprocessing fitted only on the training partition."""

from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: Sequence[str], categorical_features: Sequence[str], *, one_hot_sparse: bool = True
) -> ColumnTransformer:
    """Build imputation/encoding/scaling transformations for tabular features."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=one_hot_sparse)),
    ])
    return ColumnTransformer(
        [("numeric", numeric, list(numeric_features)), ("categorical", categorical, list(categorical_features))],
        remainder="drop",
        verbose_feature_names_out=True,
        sparse_threshold=0.3 if one_hot_sparse else 0.0,
    )


def infer_feature_types(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Classify numeric dtypes as numeric and all remaining dtypes as categorical."""
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    return numeric, categorical
