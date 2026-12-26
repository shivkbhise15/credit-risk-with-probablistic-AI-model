import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.evaluation.calibration import calibration_table, expected_calibration_error
from credit_risk.evaluation.comparison import evaluate_probability_predictions, select_f1_threshold


class FinalEvaluationTests(unittest.TestCase):
    def test_ece_and_calibration_table(self):
        y = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(expected_calibration_error(y, probabilities, n_bins=2), 0.15)
        table = calibration_table(y, probabilities, model_name="fixture", partition="validation", n_bins=2)
        self.assertEqual(table["count"].tolist(), [2, 2])
        self.assertEqual(table["model"].unique().tolist(), ["fixture"])

    def test_threshold_selected_on_validation_f1(self):
        threshold = select_f1_threshold([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.8], candidates=[0.25, 0.5, 0.7])
        self.assertAlmostEqual(threshold, 0.5)
        metrics = evaluate_probability_predictions([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.8], threshold)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertIn("ece", metrics)

    def test_invalid_calibration_inputs_rejected(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([0, 1], [0.2, 1.2])
        with self.assertRaises(ValueError):
            select_f1_threshold([0, 1], [0.2, 0.8], candidates=[0.0, 0.5])


if __name__ == "__main__":
    unittest.main()
