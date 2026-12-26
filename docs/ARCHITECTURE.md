# Architecture (through Phase 9)

```text
CSV on disk
    -> data.loader.load_csv
    -> data.validation.audit_dataset / validate_binary_target
    -> optional preprocessing.features.add_ratios (explicit source mappings only)
    -> run_baselines creates stratified train/validation/final-test partitions
    -> models.training fits five pipelines on training rows
       -> preprocessing.pipeline is fit inside each pipeline on training rows only
    -> evaluation.metrics scores validation probabilities and thresholded classes
    -> models.training saves fitted pipeline and metadata
```

The BNN path uses the same raw training partition and feature schema:

```text
CSV -> same seeded split -> BayesianNNTrainer.fit(training rows)
  -> training-only ColumnTransformer -> dense float tensors
  -> BayesianLinear layers sample weights with reparameterization
  -> minibatch BCE + total KL / number of training rows
  -> checkpoint and fitted preprocessing saved
  -> Phase 3 plug-in validation prediction uses posterior means
  -> run_uncertainty loads checkpoint and draws posterior weights repeatedly
  -> uncertainty.estimation summarizes predictive mean, variance, entropy and mutual information
  -> per-applicant summaries and probability draws are persisted
```

Phase 5 adds three validation paths sharing the same split: CategoricalNB uses
training-fitted quantile bins and category codes; the TAN Bayesian Network uses
those codes plus a conditional-mutual-information maximum spanning tree and
smoothed conditional probability tables; the Gaussian Process Classifier uses
training-fitted scaling/one-hot features, an RBF kernel, and Laplace inference.

Phase 6 uses TreeExplainer for saved tree pipelines and model-agnostic
KernelExplainer for other model prediction functions. LIME perturbs one
applicant in a raw mixed-type representation and fits a local weighted linear
surrogate. The BNN explanation wrapper returns a fixed-seed MC posterior
predictive mean; uncertainty values are not explanation targets.

Phase 7 reconstructs the seeded partitions, tunes threshold by validation F1,
then evaluates the held-out test once. It writes classification/probability
metrics, ECE/calibration bins, confusion matrices, ROC/PR points, and plots.

The Streamlit app in `app.py` reads the configured dataset (or an explicitly
uploaded CSV), discovers saved model/result artifacts, and calls the existing
training/inference modules. Dashboard training writes to a new
`artifacts/experiments/run_<timestamp>/` folder and reports validation metrics;
it does not overwrite the frozen Phase 7 test report. Existing SHAP/LIME and
BNN uncertainty outputs are read from result files rather than recomputed on
the test set. Model families share the documented feature schema and seeded
partition. Preprocessing remains saved with each model for consistent inference.
