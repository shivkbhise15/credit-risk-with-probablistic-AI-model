# Phase 2 learning notes: conventional classifiers

## The task in plain language

Each row describes an applicant using the same eligible financial and categorical fields. The target is encoded as 1 for the explicitly selected bad/default-risk outcome and 0 for the other class. A classifier learns a rule from labelled training examples, then estimates how likely the positive class is for new rows. These are conventional estimators: they learn fixed parameters or tree structures. A returned probability is useful, but it is not automatically a probability distribution over the model's parameters.

## Five model ideas

### Logistic regression

It solves binary classification by making a linear score from features and converting the score into a probability with the sigmoid function:

`p(y=1 | x) = 1 / (1 + exp(-(w·x + b)))`.

Here `x` is the encoded applicant feature vector, `w` is a learned coefficient for each feature, and `b` is an intercept. It learns coefficients by minimizing binary cross-entropy (log loss), with regularization to discourage overly large coefficients. For example, a score of 0 gives probability 0.5; a score of about 2 gives probability about 0.88. Coefficients can be useful to inspect, but correlated and encoded inputs complicate causal interpretations.

### Decision tree

A tree repeatedly asks questions such as “is an installment-rate feature below this value?” Each split is chosen to make child groups purer in their labels, commonly measured by Gini impurity or entropy. A leaf predicts its observed class proportion, which becomes a probability estimate. Trees capture nonlinear interactions and are easy to visualize, but a deep tree can memorize training cases. This baseline limits depth and requires a minimum number of rows per leaf.

### Random forest

A forest trains many trees on bootstrap samples (samples drawn with replacement) and considers random subsets of features at splits. It averages tree probabilities. This reduces the instability of a single tree and can model nonlinear relationships. It is still a conventional ensemble; variation among trees is not automatically a calibrated posterior distribution over plausible models.

### Support vector machine

An SVM chooses a boundary with a wide margin between classes. The radial basis function (RBF) kernel allows a curved boundary by comparing examples in an implicit transformed space. The `C` setting trades training errors against a narrower margin. SVMs naturally focus on the boundary rather than probabilities; `CalibratedClassifierCV` fits sigmoid calibration using folds from the training partition. That probability estimate is not Bayesian parameter uncertainty and calibration requires extra fitting.

### XGBoost

XGBoost builds small trees one after another. Each new tree is fitted to reduce the current loss, with shrinkage (learning rate), sampling, depth limits, and regularization controlling complexity. For binary classification it optimizes logistic loss and returns a sigmoid-transformed score. It often captures complex interactions, but small credit datasets can make aggressive tuning overfit. The registered settings are restrained starting values, not a claim of optimality.

## Same data and leakage control

The CLI creates stratified partitions: 60% train, 20% validation, and 20% final test. Stratification keeps the class balance approximately similar. A fixed random seed makes the split repeatable. Each model gets the same training rows and columns. Its preprocessing is inside a scikit-learn pipeline, so medians, modes, scaling statistics, and category vocabulary are fit only on the training partition. Validation is then transformed using those already fitted rules.

Validation results can guide comparison and future selection. Repeatedly looking at test results while changing a model gradually turns the test set into another validation set. The runner therefore does not send final test examples to its training/evaluation function.

## Scores: labels and probabilities answer different questions

At the default 0.5 threshold, a probability at least 0.5 becomes predicted class 1. This is a convenient initial convention, not an optimized threshold or a real lending policy.

- Accuracy is the fraction of correct labels; it can hide poor minority-class recall.
- Precision asks what fraction of predicted positive cases were positive.
- Recall asks what fraction of actual positive cases were found.
- F1 is the harmonic mean of precision and recall.
- Balanced accuracy averages recall across classes.
- ROC-AUC measures ranking over possible thresholds.
- PR-AUC summarizes the precision-recall curve and is useful when the positive class is less common.
- Log loss penalizes incorrect probabilities, particularly confident wrong predictions.
- Brier score is mean squared probability error: average `(p - y)^2`.

Classification metrics and probability metrics are different evidence. Calibration plots and expected calibration error are planned for the evaluation phase. The current threshold is not tuned.

## What is and is not uncertainty

An estimated `p(default | applicant)` describes class probability under the fitted model. For these baselines, training produces one fitted model. Their probability output does not integrate over a posterior distribution of model parameters. We therefore store a metadata note making this distinction explicit. Later Bayesian neural network inference will sample model weights and produce a posterior predictive distribution; that is the point where epistemic uncertainty measures become available.

## Files and execution

- `models/classical.py`: seeded estimator factories and common pipeline construction.
- `models/training.py`: train/validation loop, positive-class probability extraction, metrics table, and artifact saving.
- `evaluation/metrics.py`: validated classification and probability metrics.
- `models/run_baselines.py`: CSV CLI and stratified 60/20/20 workflow.
- `tests/test_phase2.py`: checks the registry, metrics, training, artifact output, and feature schema validation.

After installing requirements and preparing a documented CSV:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_baselines --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2
```

Artifacts are written to `artifacts/models/` and `artifacts/results/`. The fixture used in tests is randomly generated only to validate software execution. It has no credit-risk meaning and no metric from it is a research finding.

## Phase 2 limits and learning takeaway

There is no real dataset, so this phase has no empirical conclusion about which model is better. The implementation uses fixed baseline settings, a fixed 0.5 threshold, no resampling, and no hyperparameter search. SVM probability calibration and validation estimates can be noisy for small samples. Phase 3 introduces distributions over neural-network weights, which requires learning priors, likelihoods, variational inference, and the ELBO before implementation.
