# Phase 3 learning notes: our Bayesian neural network

## Why put distributions on neural-network weights?

A conventional neural network learns one set of weights and then produces a probability using that fitted network. The probability can represent class ambiguity under the fitted model, but it does not show how uncertain the learned weights are. A Bayesian neural network (BNN) represents weights as distributions. It can later ask how predictions change over plausible weights. That Monte Carlo prediction and uncertainty calculation is Phase 4; this phase establishes the architecture and learning objective first.

## Neural network reminder

A linear layer maps an input vector `x` to `Wx + b`: `W` contains weights that multiply features, and `b` is a learned bias. Hidden layers apply a nonlinear activation such as ReLU, `max(0, z)`. The final layer emits one logit per applicant. A logit is an unconstrained score; sigmoid maps it to a number between zero and one. We train from logits with binary cross-entropy-with-logits because that implementation is numerically more stable than separately applying sigmoid and then taking logarithms.

## From one value to a distribution

For a Bayesian linear layer, every weight and bias has:

- A learnable posterior mean `mu`, the center of the approximate learned distribution.
- A learnable unconstrained scale parameter `rho`; its standard deviation is `sigma = softplus(rho)`, always positive.
- A fixed prior distribution. The current default is a zero-centered Gaussian with standard deviation 1.

The prior describes a starting preference before seeing the labels. The likelihood describes how well sampled weights explain labelled examples. Bayes' rule says `posterior ∝ likelihood × prior`. Computing the exact posterior for a neural network is generally infeasible, so this model uses variational inference: learn a manageable approximate posterior `q(w)` that is close to the true posterior.

The current approximation is fully factorized Gaussian. “Fully factorized” means each parameter has its own Gaussian and we ignore posterior correlations between different weights. This makes computation practical but is an assumption and a limitation.

## Reparameterization trick

To draw a posterior weight while keeping gradients available, the layer samples:

`epsilon ~ Normal(0, 1)`

`w = mu + sigma * epsilon`

Here `epsilon` is random noise, while `mu` and `sigma` are learnable. Gradients can flow through the deterministic expression from the loss to `mu` and `rho`. Sampling is implemented in `BayesianLinear.forward(sample=True)`. Setting `sample=False` uses the posterior means directly.

## ELBO and the KL penalty

The Evidence Lower Bound (ELBO) balances fitting the labels with keeping the approximate posterior near its prior. Maximizing it is equivalent to minimizing:

`expected negative log likelihood + KL(q(w) || p(w))`.

The first term asks whether sampled network weights predict the labels well. The KL divergence measures how much the learned posterior differs from the prior; a large change needs evidence from the data. For Gaussian posterior and prior distributions, the KL has a closed-form expression, implemented in `BayesianLinear._normal_kl` and summed across all weights and biases.

For a minibatch of `B` examples from `N` training rows, the code uses:

`mean_batch(negative log likelihood) + total_KL / N`.

Why divide by total dataset size? The full objective divided by `N` is the mean data loss plus `KL/N`. A shuffled minibatch mean estimates the average data loss. Thus the KL denominator remains `N`, independent of minibatch size. Dividing by `B` instead would change the strength of regularization whenever the batch size changed.

The likelihood expectation over weights is approximated with one sampled network per minibatch. More samples could reduce Monte Carlo noise but cost more compute; Phase 3 uses the simple one-sample estimator.

## Architecture and training flow

1. A DataFrame’s numeric and categorical columns are identified.
2. The Phase 1 `ColumnTransformer` is fit using training rows only. It imputes, scales, and one-hot encodes.
3. Sparse encoded values are converted to a dense float32 tensor for PyTorch.
4. `BayesianNeuralNetwork` creates configurable hidden Bayesian linear layers plus a Bayesian output layer.
5. For each minibatch, the network samples weights, produces logits, and computes BCE-with-logits plus total KL divided by `N`.
6. Adam updates posterior means and scale parameters by gradient descent.
7. The runner saves a checkpoint and the fitted preprocessor. The current validation score uses posterior-mean weights as a plug-in model.

The plug-in score is not the Bayesian posterior predictive mean. For a nonlinear network, `sigmoid(f(x; E[w]))` is generally different from `E_w[sigmoid(f(x; w))]`. Phase 4 will estimate the latter by drawing weights repeatedly, then compute variance, predictive entropy, expected entropy, and mutual information. Until then, do not call the Phase 3 plug-in output Bayesian model confidence or an uncertainty estimate.

## How this differs from the Phase 2 models

Logistic regression, tree models, and SVM are fitted as conventional estimators. They may return `P(class=1 | x)` for their fitted model. The BNN instead learns approximate distributions over neural weights and includes a KL term that ties those distributions to priors. This provides the machinery needed for posterior predictive uncertainty; it does not guarantee better validation performance.

## Files, command, and outputs

- `models/bayesian_layers.py`: Gaussian posterior parameters, weight sampling, and analytic KL.
- `models/bayesian_nn.py`: configurable Bayesian multilayer perceptron returning logits.
- `models/bayesian_training.py`: ELBO objective, preprocessing, optimization, predictions, and checkpoints.
- `models/run_bayesian_nn.py`: CSV runner using the same seeded train/validation/test partition as the conventional models.
- `tests/test_bayesian_nn.py`: checks KL, reparameterization gradients, ELBO scaling, model shapes, checkpoint round-trip, and runner outputs.

Run using the project's virtual environment:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_bayesian_nn --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2 --seed 42 --epochs 50 --batch-size 64
```

For the recorded German Credit run, validation accuracy was 0.705 and ROC-AUC was 0.7135 from posterior-mean-weight plug-in probabilities. Training used 600 rows; validation used 200. The final 200-row test partition was not evaluated. The checkpoint is `artifacts/models/bayesian_nn.pt`; the preprocessing transformer is `artifacts/models/bayesian_nn.preprocessor.joblib`; metrics and run metadata are under `artifacts/results/`.

## Verification, limits, and takeaways

The Phase 3 test verifies that the KL is zero when posterior and prior match, becomes positive when their means differ, gradients reach posterior means and scales, minibatch KL uses `N`, and save/load preserves predictions. The full project suite passes 17 checks in the developer `.venv` with PyTorch 2.16.0 CPU.

The approximate posterior ignores parameter correlations. One sampled network per training minibatch adds Monte Carlo noise. The 50-epoch run is a baseline configuration rather than tuned training. The German dataset is small and historical, and no test-set conclusions have been drawn. Most importantly, the current displayed BNN probability is a posterior-mean-weight plug-in estimate, while explicit uncertainty awaits Phase 4.
