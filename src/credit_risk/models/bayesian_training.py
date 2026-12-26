"""Variational ELBO training for the custom Bayesian neural network."""

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.pipeline import Pipeline
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from credit_risk.models.bayesian_nn import BayesianNeuralNetwork
from credit_risk.preprocessing.pipeline import build_preprocessor, infer_feature_types
from credit_risk.uncertainty.estimation import MonteCarloPrediction, estimate_binary_uncertainty


@dataclass(frozen=True)
class BayesianNNConfig:
    """Explicit reproducible architecture and optimization settings."""

    hidden_sizes: tuple[int, ...] = (32, 16)
    activation: str = "relu"
    prior_mu: float = 0.0
    prior_sigma: float = 1.0
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 100
    random_seed: int = 42


def elbo_loss(logits: Tensor, targets: Tensor, kl: Tensor, dataset_size: int) -> Tensor:
    """Return per-observation negative ELBO for minibatch stochastic optimization.

    BCE is averaged over the current minibatch. The full-data objective divided
    by N is mean negative log likelihood + KL/N. Therefore the KL denominator
    is total training-set size, not batch size.
    """
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive.")
    nll = F.binary_cross_entropy_with_logits(logits.reshape(-1), targets.reshape(-1), reduction="mean")
    return nll + kl / dataset_size


def _dense_float_array(values) -> np.ndarray:
    if sparse.issparse(values):
        values = values.toarray()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Features must be a finite 2D numeric matrix.")
    return array


class BayesianNNTrainer:
    """Train a custom BNN on DataFrame features with training-only preprocessing."""

    def __init__(self, config: BayesianNNConfig | None = None, device: str = "cpu") -> None:
        self.config = config or BayesianNNConfig()
        if self.config.epochs <= 0 or self.config.batch_size <= 0 or self.config.learning_rate <= 0:
            raise ValueError("epochs, batch_size, and learning_rate must be positive.")
        self.device = torch.device(device)
        self.preprocessor: Pipeline | None = None
        self.model: BayesianNeuralNetwork | None = None
        self.history: list[float] = []
        self.feature_columns: list[str] | None = None

    def _transform_fit(self, features) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            numeric, categorical = infer_feature_types(features)
            self.preprocessor = build_preprocessor(numeric, categorical)
            self.feature_columns = features.columns.tolist()
            return _dense_float_array(self.preprocessor.fit_transform(features))
        self.preprocessor = None
        self.feature_columns = None
        return _dense_float_array(features)

    def _transform(self, features) -> np.ndarray:
        if self.preprocessor is not None:
            if not isinstance(features, pd.DataFrame):
                raise TypeError("This trainer was fitted with a DataFrame; inference must also use a DataFrame.")
            if features.columns.tolist() != self.feature_columns:
                raise ValueError("Inference DataFrame columns must match training columns and order.")
            return _dense_float_array(self.preprocessor.transform(features))
        return _dense_float_array(features)

    def fit(self, features, targets) -> "BayesianNNTrainer":
        """Fit weights by minimizing minibatch Monte Carlo negative ELBO."""
        x_array = self._transform_fit(features)
        y_array = np.asarray(targets, dtype=np.float32).reshape(-1)
        if len(x_array) != len(y_array) or len(y_array) == 0:
            raise ValueError("Features and targets must have equal, non-zero row counts.")
        if not np.isfinite(y_array).all() or not np.isin(y_array, [0, 1]).all():
            raise ValueError("Targets must be finite binary values encoded as 0 and 1.")
        if np.unique(y_array).size != 2:
            raise ValueError("Training data must contain both binary classes.")

        torch.manual_seed(self.config.random_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.random_seed)
        self.model = BayesianNeuralNetwork(
            x_array.shape[1], self.config.hidden_sizes,
            activation=self.config.activation,
            prior_mu=self.config.prior_mu,
            prior_sigma=self.config.prior_sigma,
        ).to(self.device)
        generator = torch.Generator().manual_seed(self.config.random_seed)
        dataset = TensorDataset(torch.from_numpy(x_array), torch.from_numpy(y_array))
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True, generator=generator)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.history = []

        for _epoch in range(self.config.epochs):
            self.model.train()
            total_observation_loss = 0.0
            seen = 0
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(batch_x, sample=True)
                objective = elbo_loss(logits, batch_y, self.model.kl_divergence(), len(dataset))
                objective.backward()
                optimizer.step()
                total_observation_loss += objective.detach().item() * len(batch_y)
                seen += len(batch_y)
            self.history.append(total_observation_loss / seen)
        return self

    @torch.no_grad()
    def predict_proba(self, features) -> np.ndarray:
        """Return sigmoid of posterior-mean weights (not MC posterior prediction)."""
        if self.model is None:
            raise RuntimeError("Call fit before predict_proba.")
        x_array = self._transform(features)
        self.model.eval()
        logits = self.model(torch.from_numpy(x_array).to(self.device), sample=False)
        return torch.sigmoid(logits).cpu().numpy()

    @torch.no_grad()
    def predict_mc(self, features, *, n_samples: int = 100, seed: int | None = None) -> MonteCarloPrediction:
        """Sample posterior weights repeatedly and summarize binary predictions."""
        if self.model is None:
            raise RuntimeError("Call fit before predict_mc, or load a fitted checkpoint.")
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2 to estimate predictive variance.")
        x_array = self._transform(features)
        tensor = torch.from_numpy(x_array).to(self.device)
        self.model.eval()
        cuda_devices = []
        if self.device.type == "cuda":
            cuda_devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=cuda_devices):
            if seed is not None:
                torch.manual_seed(seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
            draw_probabilities = [torch.sigmoid(self.model(tensor, sample=True)) for _ in range(n_samples)]
        samples = torch.stack(draw_probabilities).cpu().numpy()
        return estimate_binary_uncertainty(samples)

    def save(self, path: str | Path) -> None:
        """Save weights/configuration and, when used, the fitted preprocessor."""
        if self.model is None:
            raise RuntimeError("Call fit before save.")
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "input_features": self.model.input_features,
            "state_dict": self.model.state_dict(),
            "feature_columns": self.feature_columns,
            "history": self.history,
        }
        torch.save(payload, checkpoint_path)
        if self.preprocessor is not None:
            joblib.dump(self.preprocessor, checkpoint_path.with_suffix(".preprocessor.joblib"))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "BayesianNNTrainer":
        """Load a checkpoint saved by this class."""
        checkpoint_path = Path(path)
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
        config_data = dict(payload["config"])
        config_data["hidden_sizes"] = tuple(config_data["hidden_sizes"])
        trainer = cls(BayesianNNConfig(**config_data), device=device)
        model = BayesianNeuralNetwork(
            payload["input_features"], trainer.config.hidden_sizes,
            activation=trainer.config.activation,
            prior_mu=trainer.config.prior_mu,
            prior_sigma=trainer.config.prior_sigma,
        ).to(trainer.device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        trainer.model = model
        trainer.feature_columns = payload["feature_columns"]
        trainer.history = list(payload["history"])
        preprocessor_path = checkpoint_path.with_suffix(".preprocessor.joblib")
        if preprocessor_path.exists():
            trainer.preprocessor = joblib.load(preprocessor_path)
        return trainer
