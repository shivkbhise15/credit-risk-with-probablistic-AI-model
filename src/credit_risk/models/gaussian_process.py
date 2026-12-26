"""Gaussian Process Classifier baseline with a radial-basis-function kernel."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk.preprocessing.pipeline import build_preprocessor, infer_feature_types


class GaussianProcessClassifierModel:
    """RBF-kernel GPC with mixed-type preprocessing and Laplace approximation."""

    def __init__(self, random_seed: int = 42, max_iter_predict: int = 100) -> None:
        self.random_seed = random_seed
        self.max_iter_predict = max_iter_predict
        self.pipeline: Pipeline | None = None

    @property
    def classes_(self):
        if self.pipeline is None:
            raise RuntimeError("Call fit before reading classes_.")
        return self.pipeline.classes_

    def fit(self, features: pd.DataFrame, target) -> "GaussianProcessClassifierModel":
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF

        numeric, categorical = infer_feature_types(features)
        preprocessor = build_preprocessor(numeric, categorical, one_hot_sparse=False)
        classifier = GaussianProcessClassifier(
            kernel=1.0 * RBF(length_scale=1.0),
            n_restarts_optimizer=0,
            max_iter_predict=self.max_iter_predict,
            random_state=self.random_seed,
        )
        self.pipeline = Pipeline([("preprocess", preprocessor), ("classifier", classifier)])
        self.pipeline.fit(features, target)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Call fit before predict_proba.")
        return self.pipeline.predict_proba(features)
