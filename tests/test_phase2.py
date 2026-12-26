import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.evaluation.metrics import binary_metrics
from credit_risk.models.classical import build_classical_models
from credit_risk.models.run_baselines import run
from credit_risk.models.training import metrics_table, save_model_artifacts, train_classical_models


class PhaseTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        count = 100
        income = rng.normal(50, 15, count)
        employment = rng.choice(["short", "medium", "long"], count)
        label = ((income < 47) | (employment == "short")).astype(int)
        cls.features = pd.DataFrame({"income": income, "employment": employment})
        cls.target = pd.Series(label)
        cls.X_train = cls.features.iloc[:70]
        cls.y_train = cls.target.iloc[:70]
        cls.X_validation = cls.features.iloc[70:]
        cls.y_validation = cls.target.iloc[70:]

    def test_registry_has_five_requested_baselines(self):
        self.assertEqual(set(build_classical_models()), {
            "logistic_regression", "decision_tree", "random_forest", "support_vector_machine", "xgboost"
        })

    def test_metrics_validate_inputs_and_calculate_probabilities(self):
        result = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["roc_auc"], 1.0)
        self.assertGreaterEqual(result["brier_score"], 0)
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [0.1, 1.2])

    def test_all_models_fit_shared_preprocessing_and_save(self):
        fitted = train_classical_models(
            self.X_train, self.y_train, self.X_validation, self.y_validation, random_seed=7
        )
        self.assertEqual(len(fitted), 5)
        self.assertTrue(all(0 <= model.metrics["roc_auc"] <= 1 for model in fitted.values()))
        self.assertEqual(len(metrics_table(fitted)), 5)
        with tempfile.TemporaryDirectory() as directory:
            save_model_artifacts(fitted, directory)
            self.assertTrue((Path(directory) / "logistic_regression.joblib").is_file())
            self.assertTrue((Path(directory) / "xgboost.json").is_file())

    def test_partition_schema_must_match(self):
        with self.assertRaises(ValueError):
            train_classical_models(
                self.X_train, self.y_train,
                self.X_validation.rename(columns={"income": "salary"}), self.y_validation,
                selected_models=["logistic_regression"],
            )

    def test_cli_runner_saves_validation_outputs_and_marks_test_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.csv"
            output = root / "artifacts"
            data = self.features.copy()
            data["risk"] = np.where(self.target == 1, "bad", "good")
            data.to_csv(source, index=False)
            table = run(str(source), "risk", "bad", seed=11, output_dir=str(output))
            self.assertEqual(len(table), 5)
            self.assertTrue((output / "results" / "run_metadata.json").is_file())
            self.assertTrue((output / "results" / "conventional_validation_metrics.csv").is_file())
            import json
            metadata = json.loads((output / "results" / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(metadata["test_evaluated"])
            self.assertEqual(metadata["train_rows"] + metadata["validation_rows"] + metadata["held_out_test_rows"], 100)


if __name__ == "__main__":
    unittest.main()
