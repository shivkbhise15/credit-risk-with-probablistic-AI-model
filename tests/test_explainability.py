import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.explainability.lime_explainer import explain_lime
from credit_risk.explainability.shap_explainer import explain_shap
from credit_risk.models.training import train_classical_models


class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(82)
        count = 80
        cls.features = pd.DataFrame({
            "income": rng.normal(45, 12, count),
            "duration": rng.integers(6, 55, count),
            "employment": rng.choice(["short", "medium", "long"], count),
        })
        cls.target = pd.Series(((cls.features["income"] < 45) | (cls.features["employment"] == "short")).astype(int))
        cls.models = train_classical_models(
            cls.features.iloc[:60], cls.target.iloc[:60], cls.features.iloc[60:], cls.target.iloc[60:],
            selected_models=["logistic_regression", "random_forest"], random_seed=9,
        )

    def test_tree_shap_returns_encoded_feature_attributions_and_global_importance(self):
        result = explain_shap(
            self.models["random_forest"].pipeline,
            self.features.iloc[:20], self.features.iloc[60:63], max_background=8,
        )
        self.assertEqual(result.explainer_type, "TreeExplainer")
        self.assertEqual(result.values.shape[0], 3)
        self.assertEqual(len(result.global_importance()), result.values.shape[1])

    def test_kernel_shap_handles_model_agnostic_pipeline(self):
        result = explain_shap(
            self.models["logistic_regression"].pipeline,
            self.features.iloc[:12], self.features.iloc[60:62], max_background=6,
            kernel_samples=80, random_seed=3,
        )
        self.assertEqual(result.explainer_type, "KernelExplainer")
        self.assertEqual(result.values.shape, (2, 3))

    def test_lime_returns_local_surrogate_and_signed_contributions(self):
        result = explain_lime(
            self.models["logistic_regression"].pipeline,
            self.features.iloc[:60], self.features.iloc[60],
            num_features=3, num_samples=300, random_seed=3,
        )
        self.assertGreaterEqual(result.local_score, -1.0)
        self.assertLessEqual(result.local_score, 1.0)
        self.assertEqual(len(result.model_probabilities), 2)
        self.assertGreater(len(result.contributions), 0)


if __name__ == "__main__":
    unittest.main()
