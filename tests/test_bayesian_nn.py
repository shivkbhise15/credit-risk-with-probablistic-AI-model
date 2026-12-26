import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.models.bayesian_layers import BayesianLinear
from credit_risk.models.bayesian_nn import BayesianNeuralNetwork
from credit_risk.models.bayesian_training import BayesianNNConfig, BayesianNNTrainer, elbo_loss
from credit_risk.models.run_bayesian_nn import run


class BayesianLayerTests(unittest.TestCase):
    def test_reparameterized_layer_shape_sampling_and_gradients(self):
        torch.manual_seed(5)
        layer = BayesianLinear(3, 2)
        x = torch.ones(4, 3)
        sampled_one = layer(x, sample=True)
        sampled_two = layer(x, sample=True)
        posterior_mean = layer(x, sample=False)
        self.assertEqual(tuple(sampled_one.shape), (4, 2))
        self.assertFalse(torch.equal(sampled_one, sampled_two))
        self.assertTrue(torch.isfinite(posterior_mean).all())
        sampled_one.sum().backward()
        self.assertIsNotNone(layer.weight_mu.grad)
        self.assertIsNotNone(layer.weight_rho.grad)

    def test_analytic_kl_is_zero_when_posterior_equals_prior(self):
        layer = BayesianLinear(2, 2, prior_mu=0.0, prior_sigma=1.0)
        rho_for_unit_sigma = math.log(math.expm1(1.0))
        with torch.no_grad():
            layer.weight_mu.zero_()
            layer.bias_mu.zero_()
            layer.weight_rho.fill_(rho_for_unit_sigma)
            layer.bias_rho.fill_(rho_for_unit_sigma)
        self.assertAlmostEqual(layer.kl_divergence().item(), 0.0, places=5)
        with torch.no_grad():
            layer.weight_mu[0, 0] = 0.5
        self.assertGreater(layer.kl_divergence().item(), 0.0)

    def test_elbo_uses_total_training_size_for_kl_scaling(self):
        logits = torch.tensor([0.0, 1.0])
        target = torch.tensor([0.0, 1.0])
        kl = torch.tensor(10.0)
        expected_nll = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        self.assertAlmostEqual(elbo_loss(logits, target, kl, dataset_size=100).item(),
                               (expected_nll + 0.1).item(), places=6)
        with self.assertRaises(ValueError):
            elbo_loss(logits, target, kl, dataset_size=0)

    def test_configurable_network_returns_logits_and_summed_kl(self):
        net = BayesianNeuralNetwork(4, hidden_sizes=(5, 3), activation="tanh")
        output = net(torch.ones(7, 4), sample=False)
        self.assertEqual(tuple(output.shape), (7,))
        self.assertGreater(net.kl_divergence().item(), 0.0)
        with self.assertRaises(ValueError):
            BayesianNeuralNetwork(4, hidden_sizes=(0,))


class BayesianTrainingTests(unittest.TestCase):
    def test_training_preprocessing_prediction_and_checkpoint_round_trip(self):
        features = pd.DataFrame({
            "amount": np.linspace(10, 80, 48),
            "employment": ["short", "long"] * 24,
        })
        targets = np.array([0, 1] * 24, dtype=np.int64)
        config = BayesianNNConfig(hidden_sizes=(8,), batch_size=16, epochs=3, random_seed=17)
        trainer = BayesianNNTrainer(config).fit(features.iloc[:40], targets[:40])
        probabilities = trainer.predict_proba(features.iloc[40:])
        self.assertEqual(probabilities.shape, (8,))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertEqual(len(trainer.history), 3)
        mc_first = trainer.predict_mc(features.iloc[40:], n_samples=8, seed=22)
        mc_second = trainer.predict_mc(features.iloc[40:], n_samples=8, seed=22)
        np.testing.assert_allclose(mc_first.samples, mc_second.samples, atol=1e-7)
        self.assertTrue((mc_first.predictive_variance >= 0).all())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "bnn.pt"
            trainer.save(checkpoint)
            restored = BayesianNNTrainer.load(checkpoint)
            np.testing.assert_allclose(restored.predict_proba(features.iloc[40:]), probabilities, atol=1e-7)

    def test_csv_runner_reserves_test_partition_and_saves_outputs(self):
        features = pd.DataFrame({
            "amount": np.linspace(5, 100, 60),
            "employment": ["short", "long"] * 30,
        })
        targets = np.array([1, 2] * 30)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.csv"
            output = root / "artifacts"
            features["risk"] = targets
            features.to_csv(source, index=False)
            metrics = run(str(source), "risk", "2", seed=4, epochs=2, batch_size=16,
                          output_dir=str(output))
            self.assertIn("roc_auc", metrics)
            self.assertTrue((output / "models" / "bayesian_nn.pt").is_file())
            self.assertTrue((output / "results" / "bayesian_nn_validation_metrics.csv").is_file())
            import json
            metadata = json.loads((output / "results" / "bayesian_nn_run_metadata.json").read_text())
            self.assertFalse(metadata["test_evaluated"])
            self.assertEqual(metadata["train_rows"] + metadata["validation_rows"] + metadata["held_out_test_rows"], 60)


if __name__ == "__main__":
    unittest.main()
