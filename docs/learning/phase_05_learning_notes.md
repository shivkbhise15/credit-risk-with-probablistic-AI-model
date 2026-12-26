# Phase 5 learning notes: additional probabilistic models

## Three different probability stories

This phase adds three model families beyond the custom BNN. Naive Bayes is a generative classifier with a strong conditional-independence assumption. The Bayesian Network makes conditional dependencies explicit in a directed acyclic graph. A Gaussian Process Classifier puts a prior over latent functions and approximates a posterior for binary classification. All return class probabilities, but they make different assumptions and do not expose identical uncertainty quantities.

## Naive Bayes

Bayes' rule gives `P(y | x) ∝ P(y) P(x | y)`. Naive Bayes simplifies the feature likelihood by assuming features are conditionally independent once the class is known:

`P(y | x_1,...,x_d) ∝ P(y) * product_i P(x_i | y)`.

`y` is the good/bad target; `x_i` is one applicant feature. The model estimates a class prior and a class-conditional distribution for each feature. The “naive” assumption is often imperfect for credit data because fields like duration and amount may depend on one another, but the model remains a valuable simple probabilistic baseline.

Our inputs are discrete, so the implementation uses scikit-learn `CategoricalNB`. Numeric fields are assigned to quantile bins learned from training rows. The ordinal category encoder is also fitted on training rows; a reserved state catches categories first seen in validation or inference. Add-one (Laplace) smoothing avoids zero likelihood for an unobserved feature/class combination. The library describes CategoricalNB as a discrete-feature model and documents its additive smoothing parameter. [CategoricalNB documentation](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.CategoricalNB.html)

## Bayesian Network and TAN structure

A Bayesian Network is a directed acyclic graph whose nodes are random variables. Each node has a conditional probability table (CPT) given its parents. The graph encodes the factorization of the joint distribution. For this project we use Tree-Augmented Naive Bayes (TAN): every feature has the class as a parent, and it may also have one feature parent. Thus:

`P(y, x_1,...,x_d) = P(y) * product_i P(x_i | y, x_parent(i))`.

One feature is the tree root and has no feature parent, so its CPT is only conditioned on the class. This captures one additional dependency per feature compared with Naive Bayes, while keeping exact inference manageable.

To select the feature tree, the implementation computes conditional mutual information from training data:

`I(X_i; X_j | Y) = sum_y,x_i,x_j P(y,x_i,x_j) log( P(x_i,x_j | y) / (P(x_i | y) P(x_j | y)) )`.

In words, a large value means the pair of fields remains informative about one another after the class is known. A maximum spanning tree connects feature pairs with the largest total conditional mutual information. The undirected tree is rooted at the first deterministically ordered feature and its edges are oriented outward. This deterministic structure is fit only on training data.

Each CPT uses symmetric Dirichlet add-one smoothing. For a parent configuration with counts `n_k` across `K` child states, the estimated probability is `(n_k + alpha) / (sum_j n_j + alpha*K)`. Here `alpha=1`; it prevents a never-seen state from making a case's entire posterior class probability exactly zero. This is a smoothed estimate under a Dirichlet prior, not a claim that graph structure itself has been averaged over a posterior.

## Gaussian Process Classifier

A Gaussian Process (GP) defines a distribution over functions. Instead of learning one fixed coefficient vector, it specifies how similar inputs should have similar latent scores through a kernel. This implementation uses the radial basis function (RBF) kernel:

`k(x,x') = exp(-||x-x'||^2 / (2*l^2))` (up to a signal-scale factor).

The length scale `l` controls how quickly function values can change as applicant features move. A short length scale allows more local variation; a long one favors smoother functions. The binary label likelihood is Bernoulli, so the posterior over the latent function is not Gaussian. Scikit-learn uses a Laplace approximation and supplies class probability predictions. [Gaussian Process user guide](https://scikit-learn.org/stable/modules/gaussian_process.html)

GP classification can be computationally expensive because calculations scale steeply with training-set size, so it is more practical here than on a very large lender dataset. In the observed German Credit run, the RBF length-scale optimizer reached its upper bound. At the fixed 0.5 threshold the model predicted no bad-risk cases on validation (precision and recall were both zero), despite ROC-AUC 0.697. This is a concrete warning that ranking and thresholded classification can tell different stories. Later validation-based threshold analysis and kernel diagnostics should investigate it; do not hide the warning or treat this baseline as tuned.

## Same partition, results, and interpretation

All three models use the seed-42 60/20/20 split: 600 train, 200 validation, and 200 held-out test. All preprocessing is fitted on training rows only. On validation:

| Model | Accuracy | Recall | ROC-AUC | PR-AUC | Brier score |
|---|---:|---:|---:|---:|---:|
| Categorical Naive Bayes | 0.715 | 0.450 | 0.7605 | 0.5276 | 0.1901 |
| TAN Bayesian Network | 0.670 | 0.300 | 0.6887 | 0.4634 | 0.2173 |
| Gaussian Process Classifier | 0.700 | 0.000 | 0.6970 | 0.4784 | 0.2100 |

These are one validation split, not final test results. The Naive Bayes ROC-AUC is the highest of these three here, but this does not establish superiority on other samples or populations. The held-out test data remains unused.

## Files and execution

- `models/probabilistic.py`: CategoricalNB wrapper and additional-model factory.
- `models/bayesian_network.py`: TAN structure, conditional mutual information, CPT fitting and exact class inference.
- `models/gaussian_process.py`: GPC wrapper and fitted preprocessing.
- `preprocessing/discrete.py`: train-fitted quantile cut points, imputation, category encoding, unknown-category handling.
- `models/run_probabilistic.py`: common seeded comparison and artifact writing.
- `tests/test_probabilistic_models.py`: encoding, graph, probability normalization, runner and persistence checks.

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_probabilistic --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2 --seed 42
```

The validation table is saved to `artifacts/results/additional_probabilistic_validation_metrics.csv`. Fitted model objects and their JSON metadata are saved under `artifacts/models/`.

## Verification and learning takeaway

The Phase 5 tests check that unseen categories map to valid reserved states, TAN produces one tree root and normalized probabilities, wrappers return both class probabilities, and all three models can train/save through the same runner. They use generated small fixtures for software verification only. Gaussian Process boundary behavior on the real dataset is recorded as a limitation, not repaired by looking at the final test data.

The main takeaway is that “probabilistic model” covers several mathematical ideas: class-conditional probability tables, graphical factorization, and posterior functions. They can all emit probabilities, while their assumptions, inference methods, and uncertainty capabilities differ.
