import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.models.bayesian_network import BayesianNetworkClassifier, TreeAugmentedNaiveBayes
from credit_risk.models.probabilistic import CategoricalNaiveBayesClassifier
from credit_risk.models.run_probabilistic import run
from credit_risk.preprocessing.discrete import DiscreteFeatureEncoder


class BayesianNetworkTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({
            "amount": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
            "employment": ["short", "short", "long", "long"] * 3,
            "housing": ["rent", "own"] * 6,
        })
        self.target = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    def test_discrete_encoder_is_fit_on_train_and_handles_unknown_categories(self):
        encoder = DiscreteFeatureEncoder(n_numeric_bins=3).fit(self.features.iloc[:8])
        encoded = encoder.transform(pd.DataFrame({
            "amount": [25, 125], "employment": ["short", "new"], "housing": ["rent", "new"]
        }))
        self.assertEqual(encoded.shape, (2, 3))
        self.assertTrue((encoded >= 0).all())
        self.assertTrue((encoded < encoder.cardinalities_[None, :]).all())

    def test_tan_structure_and_probabilities_are_valid(self):
        encoder = DiscreteFeatureEncoder(3).fit(self.features)
        X = encoder.transform(self.features)
        network = TreeAugmentedNaiveBayes(alpha=1.0).fit(X, self.target, encoder.cardinalities_)
        probs = network.predict_proba(X[:4])
        self.assertEqual(probs.shape, (4, 2))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        self.assertEqual(np.sum(network.feature_parents_ < 0), 1)
        self.assertTrue(np.isfinite(network.conditional_mutual_information_).all())

    def test_nb_and_tan_dataframe_wrappers_return_positive_probabilities(self):
        for model in (CategoricalNaiveBayesClassifier(), BayesianNetworkClassifier()):
            model.fit(self.features, self.target)
            probabilities = model.predict_proba(self.features.iloc[:3])
            self.assertEqual(probabilities.shape, (3, 2))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_phase_five_runner_trains_three_models_and_saves_results(self):
        rng = np.random.default_rng(71)
        rows = 90
        frame = pd.DataFrame({
            "income": rng.normal(50, 14, rows),
            "duration": rng.integers(6, 60, rows),
            "employment": rng.choice(["short", "medium", "long"], rows),
            "risk": rng.integers(0, 2, rows),
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "fixture.csv"
            frame.to_csv(csv_path, index=False)
            results = run(str(csv_path), "risk", "1", seed=3, output_dir=str(root / "artifacts"))
            self.assertEqual(set(results), {"naive_bayes", "bayesian_network", "gaussian_process"})
            self.assertTrue((root / "artifacts" / "results" / "additional_probabilistic_validation_metrics.csv").is_file())
            self.assertTrue((root / "artifacts" / "models" / "bayesian_network.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
