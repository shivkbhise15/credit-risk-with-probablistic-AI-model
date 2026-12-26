"""Conventional baseline classifiers with a shared preprocessing contract."""

from collections.abc import Callable

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from credit_risk.preprocessing.pipeline import build_preprocessor, infer_feature_types


def build_classical_models(random_seed: int = 42) -> dict[str, Callable[[], object]]:
    """Return fresh, seeded instances for each conventional baseline.

    XGBoost is imported lazily so the other baselines remain usable when the
    optional package has not yet been installed.
    """
    def xgboost_factory():
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install xgboost (see requirements.txt) to use this baseline.") from exc
        return XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=1,
        )

    return {
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=random_seed),
        "decision_tree": lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=random_seed),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, random_state=random_seed, n_jobs=1
        ),
        "support_vector_machine": lambda: CalibratedClassifierCV(
            estimator=SVC(C=1.0, kernel="rbf", random_state=random_seed),
            method="sigmoid",
            cv=5,
            ensemble=False,
        ),
        "xgboost": xgboost_factory,
    }


def build_model_pipeline(name: str, estimator, feature_frame, random_seed: int = 42) -> Pipeline:
    """Create a fresh preprocessing + estimator pipeline for one model."""
    if len(feature_frame.columns) == 0:
        raise ValueError("At least one feature column is required.")
    numeric, categorical = infer_feature_types(feature_frame)
    preprocessor = build_preprocessor(numeric, categorical)
    return Pipeline([
        ("preprocess", preprocessor),
        ("classifier", estimator),
    ])
