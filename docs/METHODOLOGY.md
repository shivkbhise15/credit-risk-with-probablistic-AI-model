# Methodology (Phase 1)

The input data must have known provenance and an explicit binary target. For the German Credit source, `bad` is mapped to positive class 1 only after an explicit label mapping; the historical good/bad label is not silently renamed as observed default.

Exact duplicates may be reported and removed before splitting. Missing target labels are rejected. Missing feature values are handled inside the preprocessing pipeline: numeric medians and categorical modes are learned from training rows, categorical values are one-hot encoded, and numeric values are standardized. Unknown categories at inference are ignored by the encoder. Feature engineering is opt-in and caller-mapped; a zero denominator becomes missing and is imputed only after the split.

The split is stratified and seeded to preserve class proportions and reproducibility. Any fitted transformation must be fitted on training data only. There are no empirical performance results in Phase 1.

## Conventional baseline comparison (Phase 2)

The command-line runner uses one seeded, stratified 60/20/20 training/validation/final-test partition. Each baseline receives identical feature columns and training rows. Each model is a scikit-learn pipeline with its own preprocessing object fit only on the training partition. Validation metrics are used for comparison and future selection. The final test rows are held out and not scored by this runner.

The probability threshold is initially 0.5 for threshold-dependent metrics; it is a convention, not an optimized or bank policy threshold. ROC-AUC evaluates ranking across thresholds. PR-AUC emphasizes performance on the positive class. Log loss and Brier score measure probability quality, with lower values better. Accuracy, precision, recall, F1, and balanced accuracy summarize thresholded labels. These are predictive-performance metrics, not uncertainty measures.

Logistic regression models log-odds as a linear function of inputs and estimates class probabilities. A decision tree learns feature-based partitions. Random forest averages many bootstrapped trees with randomized feature selection. An RBF support vector machine learns a separating margin in a kernel-defined feature space; its probability output is an additional calibration estimate. XGBoost builds trees sequentially to reduce a regularized loss. None of these outputs by itself gives a posterior distribution over model parameters, so their class probabilities are not labelled Bayesian uncertainty.

The runner stores fitted preprocessing and estimator pipelines under `artifacts/models/` and validation metrics and run configuration under `artifacts/results/`. Results from synthetic unit-test fixtures are software checks only and must never be reported as research findings.

## Custom Bayesian neural network (Phase 3)

The custom BNN uses a fully factorized Gaussian variational posterior for every weight and bias and a fixed isotropic Gaussian prior. A layer parameterizes each posterior scale with `softplus(rho)`, and draws weights using `w = mu + softplus(rho) * epsilon`, `epsilon ~ N(0,1)`. The logit likelihood is Bernoulli, evaluated stably with binary cross-entropy with logits.

The minimized objective per training example is `mean_batch(negative log likelihood) + KL(q || p) / N`, where `N` is the total number of training observations. With shuffled minibatches, the batch mean estimates the data-average NLL; scaling the summed KL by `N`, rather than the minibatch size, keeps the objective consistent across batch sizes. One weight sample per minibatch gives a Monte Carlo estimate of the expectation in the ELBO.

The BNN is trained on the same seeded 600 training rows and evaluated on the same 200 validation rows as the conventional baselines. Its Phase 3 plug-in probability applies sigmoid to the network evaluated at posterior-mean parameters. Because the network is nonlinear, this is generally not equal to the posterior predictive mean `E_q[w][sigmoid(f_w(x))]`. Phase 4 will estimate that expectation with repeated posterior weight samples and derive uncertainty summaries. BNN validation results are therefore not directly labelled posterior predictive uncertainty results.

## Monte Carlo predictive uncertainty (Phase 4)

For each validation applicant, the trained variational posterior is sampled `S` times. Each sampled network gives `p_s = P(y=1 | x,w_s)`. The posterior predictive mean is estimated as `p_bar = (1/S) sum_s p_s`; predictive variance is the population variance across these sampled probabilities. Predictive entropy is `H(p_bar) = -p_bar log(p_bar) - (1-p_bar) log(1-p_bar)`. Expected entropy is `(1/S) sum_s H(p_s)`. Mutual information is `H(p_bar) - (1/S) sum_s H(p_s)` and is used as the epistemic uncertainty estimate. Entropy is in nats. Expected entropy describes conditional Bernoulli uncertainty (often called an aleatoric component); predictive entropy is total uncertainty. `mutual information` and weight-sample variance capture epistemic variation under the learned approximate posterior.

The estimates are Monte Carlo approximations, depend on the approximate posterior quality, and can vary with draw count and seed. They are not guaranteed calibrated measures of real-world risk. The runner records sample count and sample seed, saves every draw, evaluates classification/probability metrics on the posterior predictive mean, and leaves the held-out test partition untouched.

## Additional probabilistic comparison models (Phase 5)

Naive Bayes uses `CategoricalNB` because the mixed source fields are discretized. Numeric bins use training-only quantile cut points; category codes use a training-only vocabulary, with a reserved unseen-category state. It applies the conditional-independence assumption `P(x | y) = product_i P(x_i | y)` and add-one smoothing.

The Bayesian Network is a Tree-Augmented Naive Bayes (TAN) model. Its graph has the class as a parent of every feature and a maximum-spanning tree over feature pairs as one additional parent relationship. Edge weights are conditional mutual information `I(X_i; X_j | Y)` calculated from training rows. A root feature has `P(X_i | Y)`; each other feature has `P(X_i | Y, parent_i)`. Conditional probability tables use symmetric Dirichlet add-one smoothing. This is a discrete Bayesian network with a learned restricted graph; it is not the neural network and it does not marginalize uncertainty over alternative graph structures.

The Gaussian Process Classifier uses an RBF kernel over standardized numeric and one-hot categorical features. A GP places a prior over latent functions; binary class labels use a non-Gaussian likelihood, so scikit-learn approximates the latent-function posterior with a Laplace approximation and returns class probabilities. It is computationally more expensive than the two discrete models. Its length-scale optimizer reached the configured upper bound in the current run, and its 0.5 threshold predicted no positive validation cases; this warning and behavior must be examined before drawing conclusions.

All three models train on the same 600 rows and score the same 200 validation rows. The final 200 test rows remain unused. Their probabilities are class probability estimates under each fitted probabilistic model; the current runner compares probabilities and predictive metrics, not a common uncertainty scale.

## Explainability (Phase 6)

SHAP explanations target positive-class probability. Compatible fitted tree pipelines use TreeExplainer on their transformed feature matrix with an interventional training background. Other estimators use KernelExplainer on raw input columns through a prediction wrapper. Global importance is mean absolute SHAP contribution across the selected validation examples; local signed contributions show whether a feature moved the model output up or down relative to the selected background baseline. One-hot levels remain separate encoded features for tree SHAP.

LIME creates a perturbed neighborhood around one applicant, queries the saved model, then fits a distance-weighted local linear surrogate. Its local score records surrogate fit quality; its coefficients are local approximations and can change with random seed, neighborhood sampling, feature representation, and kernel width. Neither SHAP nor LIME proves causality or estimates predictive uncertainty.

For the BNN, an adapter supplies deterministic Monte Carlo posterior predictive mean probabilities (fixed posterior sample count and seed) as the explained function. The attributions explain that mean output only. They do not explain the epistemic uncertainty measures from Phase 4. Global importance from a finite selected validation subset is descriptive for that subset, not a population-wide conclusion.

## Final model comparison and calibration (Phase 7)

Expected Calibration Error (ECE) uses ten fixed-width bins on `[0,1]`. For each non-empty bin, it computes the absolute difference between mean predicted probability and observed positive fraction, weighted by that bin's share of examples. ECE is a summary that depends on bin count and is noisy for small samples; the full calibration-bin table and reliability plot are also stored. Brier score and log loss complement calibration plots.

For each model, the runner selects a threshold from 0.05 to 0.95 on validation data by maximizing F1; ties favor a threshold nearest 0.5. These per-model thresholds are frozen before final testing. The held-out 200-row test partition is then evaluated once for classification metrics at the frozen threshold and for probability metrics on raw probabilities. This test evaluation is final for the current saved models/configuration. Subsequent model changes must not use these test numbers as another tuning signal.

The final evaluation includes five conventional models, three Phase 5 probabilistic models, and the BNN posterior predictive mean. Each uses the same split and saved fitted model artifacts. The BNN uses 100 MC weight samples with seed 2026 for validation threshold selection and seed 2027 for the test probability mean. The test set contains 60 positive and 140 negative cases. Results are exploratory and specific to this historical dataset and single split.

## Dashboard workflow (Phase 8)

The Streamlit interface is a user-facing wrapper around the methods above. It reads the dataset path and positive label from configuration or accepts a user-uploaded CSV. Dashboard training creates a separate timestamped experiment directory, uses the training partition for fitting and validation partition for metrics, and does not persist or score the corresponding test partition. Model assessment uses the saved model pipeline and displays its positive-class probability; BNN-specific uncertainty is displayed only when posterior draws are actually generated. SHAP/LIME and final-evaluation pages read saved artifacts. Risk categories are adjustable display bands and must not be presented as validated lending policy.

## Integration boundaries and limitations (Phase 9)

The integration checks verify software behavior and artifact wiring, not generalization or deployment readiness. All performance figures in this repository are from one 1,000-row German Credit dataset and one fixed split. The final test report was evaluated once and is now frozen. Dashboard-created experiments are separate validation-only results. Synthetic fixtures used by unit tests are not research findings. Dataset provenance, historical labels, single-split uncertainty, compute cost, and limited external validity remain research limitations.
