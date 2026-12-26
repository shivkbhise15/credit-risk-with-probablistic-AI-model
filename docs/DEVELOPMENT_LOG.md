# Development log

## Phase 1 — data foundation (completed)

- Workspace inspection: empty directory; no pre-existing source, dependency manifest, dataset, or Git repository found.
- Decision: use UCI Statlog German Credit as a documented candidate; do not auto-download or commit a dataset.
- Added local CSV loader, binary target mapping, data audit, exact duplicate removal, explicit-mapping ratio engineering, mixed-type preprocessing, and seeded stratified splitting.
- Added project setup, data contract, architecture, methodology, and phase learning notes.
- Verification: six standard-library unittest checks; see phase 1 notes and completion report.
- Technologies: Python, pandas, NumPy, scikit-learn, PyYAML dependency declaration.
- Known limits: no dataset has been supplied; no exploration plots/model training; German raw whitespace file needs deliberate conversion to documented header-bearing CSV; no ratios are derived without semantically appropriate columns.
- Phase 1 foundations are retained and used by all later phases.

## Phase 2 — conventional baselines (implementation completed)

- Added Logistic Regression, Decision Tree, Random Forest, RBF SVM with probability estimates, and XGBoost under a common train/validation interface.
- Every model receives identical training rows/features and its own training-fitted preprocessing pipeline.
- Added classification and probability-quality metrics, model persistence, metadata, and a CLI using stratified 60/20/20 train/validation/test partitions. The CLI leaves final test rows unevaluated.
- Added five Phase 2 checks, including CLI output and partition metadata. Full suite: 11 passed using small synthetic fixtures; these are not empirical results.
- Initial implementation verification used synthetic fixtures only; those metrics were not research findings.
- Phase 3 followed after the developer explicitly requested it.

### German Credit validation run

- Dataset: local `data/raw/german_credit.csv`, 1,000 rows and 20 predictors; target `credit_risk_source`, positive class `2` (source label bad risk). Seed 42; 600 train / 200 validation / 200 held-out test rows. Test set was not evaluated.
- Latest `.venv` validation ROC-AUC: Logistic Regression 0.7264, Decision Tree 0.6760, Random Forest 0.7419, SVM 0.7276, XGBoost 0.7249.
- Validation Brier score: Logistic Regression 0.1959, Decision Tree 0.2212, Random Forest 0.1786, SVM 0.1857, XGBoost 0.1849.
- Full metric table and fitted models are stored under `artifacts/results/` and `artifacts/models/`. These are validation results from this one fixed split, not final test performance or evidence of general production performance.
- Developer's `.venv` uses Python 3.12.10, scikit-learn 1.10.0, XGBoost 3.4.1, pandas 3.1.2, and NumPy 2.5.5. The XGBoost validation accuracy on that environment was 0.720 (the earlier system Python run gave 0.705), reinforcing why package versions are now included in run metadata.
- Replaced deprecated `SVC(probability=True)` with `CalibratedClassifierCV(SVC(), method="sigmoid", cv=5, ensemble=False)`. Re-run completed without the SVC deprecation warning; validation SVM accuracy was 0.725. All 11 checks passed under `.venv`.

## Phase 3 — in-house Bayesian neural network (completed)

- Added custom PyTorch BayesianLinear layers with Gaussian posterior means/scales, Gaussian priors, reparameterized samples, and analytic summed KL.
- Added configurable Bayesian MLP with ReLU/tanh and binary logits. Training uses sampled weights, BCE-with-logits and KL divided by total training set size.
- Added training-only preprocessing, checkpoint save/load, and a runner using the same seed 42 60/20/20 partitions as the conventional baseline.
- Added five mathematical and integration tests; the complete suite now has 17 passing tests under the project `.venv`.
- Installed PyTorch 2.16.0 CPU wheel in `.venv`. Environment: Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0.
- German Credit BNN run: 50 epochs, batch size 64, seed 42; 600 training / 200 validation / 200 untouched test rows. Validation accuracy 0.705, ROC-AUC 0.7135, PR-AUC 0.5465, Brier 0.2077; training took about 9.27 seconds. Current values are posterior-mean-weight plug-in probabilities, not MC posterior predictive estimates.
- Saved checkpoint/preprocessor and validation records to `artifacts/models/bayesian_nn.*` and `artifacts/results/bayesian_nn_*`.
- Limitation: no Monte Carlo uncertainty summaries in this phase; those are Phase 4. No result demonstrates that Bayesian modelling outperforms baselines.

## Phase 4 — Monte Carlo posterior predictive uncertainty (completed)

- Added stable Bernoulli entropy and a structured MonteCarloPrediction result.
- Added repeatable posterior weight sampling, predictive mean/variance, predictive entropy, expected entropy, and mutual information (epistemic uncertainty) to the BNN trainer.
- Added a runner that reloads the Phase 3 checkpoint, recreates its split, scores validation mean probabilities, leaves test rows untouched, and saves applicant summaries plus raw posterior draws.
- Added four Phase 4 test cases. Full suite: 21 passing checks.
- German Credit validation analysis used 100 posterior draws, sample seed 2026, for 200 cases. Accuracy 0.700, ROC-AUC 0.7131, PR-AUC 0.5476, Brier 0.2074. Mean predictive variance 0.000695; mean predictive entropy 0.389392 nats; mean expected entropy 0.387526 nats; mean mutual information 0.001866 nats.
- This is one exploratory validation run from a variational posterior, not a production confidence estimate or evidence the BNN outperforms conventional models. The held-out test set remains unused.

## Phase 5 — additional probabilistic models (completed)

- Added categorical Naive Bayes with train-fitted quantile bins/ordinal categories, a custom discrete TAN Bayesian Network with conditional-mutual-information tree learning and Dirichlet-smoothed conditional probability tables, and an RBF Gaussian Process Classifier using scikit-learn's Laplace approximation.
- Added a common validation runner and artifact persistence. All use the same seed-42 split: 600 train / 200 validation / 200 held-out test rows.
- Added four Phase 5 tests; the full suite now has 25 passing checks under `.venv`.
- German Credit validation: Naive Bayes accuracy 0.715, ROC-AUC 0.7605, Brier 0.1901; TAN Bayesian Network accuracy 0.670, ROC-AUC 0.6887, Brier 0.2173; Gaussian Process accuracy 0.700, ROC-AUC 0.6970, Brier 0.2100.
- GP kernel length-scale optimization reached its upper bound; at threshold 0.5 it predicted no validation positives. This warning is retained and documented, not hidden.
- Metrics saved to `artifacts/results/additional_probabilistic_validation_metrics.csv`; fitted models saved in `artifacts/models/`.
- No model superiority claim is made; final test data remains untouched. Next phase is SHAP/LIME explanations.

## Phase 7 — calibration and final evaluation (completed)

- Added ECE, per-bin calibration tables, validation-F1 threshold selection, ROC/PR curve data, test confusion matrices, and Matplotlib reports for ROC, PR, calibration, Brier score, and confusion matrices.
- Evaluated all nine saved models on the 200-row final test split once. Per-model thresholds were selected on the 200-row validation split and frozen before testing.
- Added three Phase 7 math/selection tests. Complete suite now has 31 passing tests under `.venv`.
- Highest test ROC-AUC: Random Forest 0.785, SVM 0.784. Lowest Brier: SVM 0.164, Random Forest 0.165. Highest test F1 under validation-selected thresholds: Random Forest 0.607; Naive Bayes 0.600; Bayesian Network 0.598; BNN 0.587.
- GP was assigned validation threshold 0.300 and predicted all test cases positive (recall 1.0, precision 0.3); its test accuracy was 0.300. This behavior and the Phase 5 kernel-bound warning are recorded.
- Final metrics and plots are under `artifacts/results/final_evaluation/`. The test set must not be revisited for model/threshold tuning. Dashboard and documentation work may display the locked report.
- Next phase: Streamlit research dashboard. No model performance conclusions extend beyond this one split/data source.

## Phase 6 — SHAP and LIME explainability (completed)

- Added TreeExplainer for compatible tree pipelines and KernelExplainer for model-agnostic raw-feature predictions, including the BNN posterior predictive mean wrapper.
- Added LIME tabular local explanations for mixed numeric/categorical features, including local surrogate score and model probability metadata.
- Installed SHAP 0.54.1 and LIME 0.2.0.1 in the project `.venv` and added dependency ranges.
- Added three Phase 6 tests covering tree SHAP, Kernel SHAP, and LIME. Full project suite count is now 28 passing tests.
- Generated German Credit validation explanations: Random Forest global mean-absolute SHAP values across 50 validation applicants; local SHAP outputs for 50 RF cases and 2 BNN posterior-predictive cases; LIME local explanations for one Logistic Regression and one BNN applicant.
- Explanation files are in `artifacts/results/`; no SHAP/LIME output is described as uncertainty or causality.

## Phase 8 — Streamlit research dashboard (completed)

- Added `app.py` with Project Overview, Dataset Explorer, Model Training, Model Comparison, Credit Risk Assessment, Explainability, Uncertainty Analysis, and Research Results sections.
- Dashboard training writes independent validation-only experiments under `artifacts/experiments/run_<timestamp>/`; it does not overwrite or re-score the locked Phase 7 test report.
- Added Streamlit and Plotly dependency ranges and documented the local launch command.
- Verification: Streamlit AppTest rendered all eight sections without exceptions. A Logistic Regression training interaction completed and saved a validation-only run. The bare-mode ScriptRunContext warning is expected in AppTest.
- No final test-set evaluation was repeated. Dashboard inference, explanations, and uncertainty are explicitly distinct; risk bands are configurable display conventions.
- Added `docs/learning/phase_08_learning_notes.md` and updated architecture, methodology, and README.

## Phase 9 — integration verification and project handoff (completed)

- Ran `python -m unittest discover -s tests -v`: all 31 tests passed. Ran `python -m compileall -q app.py src tests`: no syntax errors.
- Confirmed the saved final comparison CSV contains nine model rows and the final-evaluation plot directory exists. The report was read-only checked, not regenerated.
- Added the Phase 9 learning notes and completed README, architecture, and methodology instructions. Added explicit SciPy and Matplotlib dependency ranges to match the project’s stated stack.
- Existing final test outputs remain unchanged; Phase 9 is documentation and software verification, not another model-selection cycle.
- Current known limitations: small single-source dataset and single split; exploratory thresholds; GP optimizer bound behavior; BNN approximate posterior and small MC variance; dashboard not validated for production use or every malformed upload.
- Final verification results and exact commands are recorded in the project handoff report.
