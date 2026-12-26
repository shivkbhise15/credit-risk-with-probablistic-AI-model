# Phase 4 learning notes: Monte Carlo uncertainty

## Why make repeated predictions?

The Phase 3 BNN learns a distribution of plausible weights, but its simple `predict_proba` method used only the posterior means. That gave one plug-in prediction and discarded the variation across plausible parameter values. Phase 4 samples weights repeatedly and observes the resulting probability distribution for each applicant.

## Monte Carlo posterior predictive distribution

For the same applicant feature vector `x`, draw weights `w_1, ..., w_S` from the learned approximate posterior `q(w)`. Each network draw gives:

`p_s = sigmoid(f(x; w_s))`.

The posterior predictive default probability is approximated by:

`p_bar = (1/S) * sum_s p_s`.

Here `S` is the number of posterior samples. With finite `S`, this is a Monte Carlo estimate of the expectation over weights. More samples generally reduce Monte Carlo sampling error at additional compute cost; the saved draw seed makes this calculation repeatable.

## Five outputs and what they mean

### Default probability

`default_probability` is `p_bar`, the posterior predictive mean probability for class 1 (the source dataset's bad-risk label). It is a probability output, not a model confidence score.

### Predictive variance

`predictive_variance` is the population variance of `p_s` across posterior draws. It measures how much the predicted default probability changes as model weights are sampled. Here that is an epistemic variation measure under the learned approximate posterior; it is not the variance of a binary 0/1 outcome.

### Predictive entropy

For a Bernoulli probability `p`, entropy is:

`H(p) = -p log(p) - (1-p) log(1-p)`.

`predictive_entropy` is `H(p_bar)`. It is total predictive uncertainty: it can be high because outcomes are intrinsically ambiguous under the model, because plausible weights disagree, or both. Entropy is measured in nats because natural logarithms are used. It is zero near probabilities 0 and 1 and largest at 0.5, where it equals `log(2)`.

### Expected entropy

`expected_entropy` is the average entropy over sampled networks:

`(1/S) * sum_s H(p_s)`.

It is the conditional Bernoulli uncertainty expected under the parameter posterior, often interpreted as an aleatoric component: even with one sampled model fixed, the binary outcome can remain uncertain. It is not a direct measurement of every real-world source of noise, since the likelihood and dataset may omit such sources.

### Mutual information / epistemic uncertainty

`epistemic_uncertainty` is mutual information between the unknown outcome and the model weights:

`H(p_bar) - (1/S) * sum_s H(p_s)`.

This is how much predictive entropy is added by uncertainty over weights. If posterior samples all predict the same probability, mutual information is zero even when that common probability is 0.5 and expected entropy is high. If sampled models disagree, mutual information increases. Tiny negative values from floating-point error are clipped to zero.

This decomposition makes the distinction clear: predictive entropy is total; expected entropy is the conditional/aleatoric part; mutual information is epistemic. SHAP or LIME explanations, when later added, will explain feature contributions and will not estimate these uncertainty quantities.

## Internal workflow

1. `run_uncertainty.py` reloads the CSV and reconstructs the same stratified train/validation/test partition by split seed.
2. `BayesianNNTrainer.load` restores the checkpoint and its training-fitted transformer.
3. `predict_mc` transforms validation features once and makes `S` stochastic forward passes with sampled Bayesian weights.
4. `estimate_binary_uncertainty` checks the draw matrix shape/range and computes per-applicant mean, variance, entropy, expected entropy, and mutual information.
5. The runner scores validation labels using the posterior predictive mean, writes per-applicant values to CSV, and writes all probability samples to a compressed NPZ file.
6. The final test partition is not passed to prediction or metrics.

## Reproducible German Credit run

The Phase 4 run used 100 weight samples per each of 200 validation applicants, with posterior sample seed 2026. Validation ROC-AUC was 0.7131 and Brier score 0.2074. Average predictive variance was 0.000695; mean predictive entropy was 0.389392 nats; mean expected entropy was 0.387526 nats; mean mutual information was 0.001866 nats. The entropy identity is visible approximately: `0.387526 + 0.001866 = 0.389392`.

The small mutual information in this run says the sampled approximate posterior produced little average probability variation for these validation cases. It does not prove the model knows its limits, that its posterior is correct, or that uncertainty is calibrated. It is one dataset, one split, one fitted posterior, and a finite sample estimate.

## Files and execution

- `uncertainty/entropy.py`: stable Bernoulli entropy.
- `uncertainty/estimation.py`: structured MC results and decomposition.
- `models/bayesian_training.py`: repeated stochastic forward passes in `predict_mc`.
- `models/run_uncertainty.py`: same-split CLI and result persistence.
- `tests/test_uncertainty.py`: entropy limits, variance and MI decomposition, invalid inputs, and end-to-end outputs.

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_uncertainty --csv data/raw/german_credit.csv --checkpoint artifacts/models/bayesian_nn.pt --target credit_risk_source --positive-label 2 --seed 42 --n-samples 100 --sample-seed 2026
```

Outputs: `artifacts/results/bayesian_nn_mc_validation.csv`, raw draws in `bayesian_nn_mc_probability_samples.npz`, and run interpretation/configuration in `bayesian_nn_mc_run_metadata.json`.

## Verification and limits

All 21 project tests passed under `.venv`. Tests check entropy boundaries, maximum entropy at 0.5, nonnegative variance, mutual-information decomposition, repeatable draws, and the output artifacts. Monte Carlo summaries depend on posterior approximation quality and sample count. More samples address sampling noise, not model misspecification. No test-set results were produced.
