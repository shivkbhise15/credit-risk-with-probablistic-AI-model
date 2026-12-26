import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.models.run_bayesian_nn import run as train_bnn
from credit_risk.models.run_uncertainty import run as estimate_uncertainty
from credit_risk.uncertainty.entropy import binary_entropy
from credit_risk.uncertainty.estimation import estimate_binary_uncertainty


class UncertaintyMathTests(unittest.TestCase):
    def test_binary_entropy_boundaries_and_maximum(self):
        entropy = binary_entropy([0.0, 0.5, 1.0])
        self.assertAlmostEqual(entropy[0], 0.0, places=10)
        self.assertAlmostEqual(entropy[1], np.log(2.0), places=10)
        self.assertAlmostEqual(entropy[2], 0.0, places=10)

    def test_variance_and_entropy_decomposition(self):
        draws = np.array([[0.1, 0.5], [0.9, 0.5]])
        result = estimate_binary_uncertainty(draws)
        self.assertAlmostEqual(result.default_probability[0], 0.5)
        self.assertAlmostEqual(result.predictive_variance[0], 0.16)
        self.assertGreater(result.epistemic_uncertainty[0], 0.3)
        self.assertAlmostEqual(result.epistemic_uncertainty[1], 0.0, places=10)
        self.assertTrue(np.all(result.predictive_entropy >= result.expected_entropy - 1e-12))
        self.assertEqual(len(result.to_records()), 2)

    def test_invalid_probability_samples_are_rejected(self):
        for invalid in (np.array([[0.5]]), np.array([[0.2], [np.nan]]), np.array([[0.2], [1.1]])):
            with self.assertRaises(ValueError):
                estimate_binary_uncertainty(invalid)
        with self.assertRaises(ValueError):
            binary_entropy([-0.1])


class UncertaintyIntegrationTests(unittest.TestCase):
    def test_mc_runner_saves_per_applicant_and_distribution_artifacts(self):
        rng = np.random.default_rng(13)
        count = 80
        frame = pd.DataFrame({
            "amount": rng.normal(50, 10, count),
            "employment": rng.choice(["short", "long"], count),
        })
        frame["risk"] = np.where((frame["amount"] < 50) | (frame["employment"] == "short"), 2, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "fixture.csv"
            artifact_dir = root / "artifacts"
            frame.to_csv(csv_path, index=False)
            train_bnn(str(csv_path), "risk", "2", seed=9, epochs=2, batch_size=16,
                      output_dir=str(artifact_dir))
            applicants, metrics = estimate_uncertainty(
                str(csv_path), str(artifact_dir / "models" / "bayesian_nn.pt"),
                "risk", "2", seed=9, n_samples=8, sample_seed=33, output_dir=str(artifact_dir),
            )
            self.assertEqual(len(applicants), 16)
            self.assertIn("roc_auc", metrics)
            self.assertTrue((artifact_dir / "results" / "bayesian_nn_mc_validation.csv").is_file())
            self.assertTrue((artifact_dir / "results" / "bayesian_nn_mc_probability_samples.npz").is_file())
            self.assertTrue(applicants["epistemic_uncertainty"].ge(0).all())


if __name__ == "__main__":
    unittest.main()
