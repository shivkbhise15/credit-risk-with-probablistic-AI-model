# Phase 7 learning notes: calibration and final evaluation

## Why the probability itself matters

A classifier can rank applicants well but assign probabilities that do not match observed outcome rates. If applicants receiving probability near 0.2 default about 20% of the time, those predictions are calibrated in that region. Calibration is different from discrimination: ROC-AUC asks whether positive cases tend to rank above negative cases, while calibration asks whether numerical probabilities match frequencies.

## Calibration summaries

For a set of probabilities `p_i`, ECE divides `[0,1]` into `M` fixed-width bins. For bin `b`, let `conf(b)` be mean predicted probability and `acc(b)` be observed positive fraction. Then:

`ECE = sum_b (n_b / N) * abs(acc(b) - conf(b))`.

`n_b` is the number of examples in bin `b`, and `N` is the total count. The code uses ten bins. ECE is easy to summarize but changes with bin count and can be noisy when a small dataset leaves bins empty. That is why this project also saves a calibration-bin table and reliability plot. Lower ECE and Brier are generally better, but neither is proof of good calibration on a future population.

The Brier score is mean squared probability error, `mean((p_i-y_i)^2)`. Log loss strongly penalizes confident incorrect probabilities. ROC-AUC and PR-AUC assess ranking across thresholds, while accuracy, precision, recall, F1, and balanced accuracy depend on a chosen threshold.

## Threshold tuning without test leakage

The score threshold turns a probability into a class prediction: `p >= threshold` becomes predicted positive. A threshold of 0.5 is only a convention. A lower threshold generally finds more positives (higher recall) while increasing false positives.

For this final report, each model's threshold was chosen on the validation partition by maximizing F1 over candidates from 0.05 to 0.95. F1 balances precision and recall. If thresholds tied, the selection favored one nearer 0.5. Then those thresholds were fixed, and all models were evaluated on the held-out test partition once.

The test set had 200 rows (60 positive/bad-risk and 140 negative/good-risk). Since it has now been used for the final report, it must not be used to tune models or thresholds. Any substantial model change needs another untouched test set to support a new final estimate. This distinction protects the final test estimate from silently becoming another validation score.

## Final test results

| Model | Validation-selected threshold | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.135 | 0.570 | 0.402 | 0.883 | 0.552 | 0.782 | 0.614 | 0.166 | 0.075 |
| Decision Tree | 0.225 | 0.565 | 0.387 | 0.767 | 0.514 | 0.689 | 0.468 | 0.212 | 0.132 |
| Random Forest | 0.330 | 0.715 | 0.518 | 0.733 | 0.607 | 0.785 | 0.613 | 0.165 | 0.061 |
| SVM | 0.270 | 0.660 | 0.460 | 0.767 | 0.575 | 0.784 | 0.639 | 0.164 | 0.048 |
| XGBoost | 0.160 | 0.615 | 0.431 | 0.883 | 0.579 | 0.775 | 0.597 | 0.169 | 0.064 |
| Naive Bayes | 0.170 | 0.660 | 0.464 | 0.850 | 0.600 | 0.778 | 0.588 | 0.176 | 0.099 |
| TAN Bayesian Network | 0.165 | 0.670 | 0.471 | 0.817 | 0.598 | 0.749 | 0.546 | 0.191 | 0.126 |
| Gaussian Process | 0.300 | 0.300 | 0.300 | 1.000 | 0.462 | 0.757 | 0.585 | 0.210 | 0.002 |
| Bayesian Neural Network | 0.270 | 0.690 | 0.489 | 0.733 | 0.587 | 0.779 | 0.638 | 0.176 | 0.117 |

Random Forest had the largest ROC-AUC in this test run, while SVM had the lowest Brier and ECE among these outputs. Naive Bayes and TAN had similar F1 values after validation threshold selection. The GP threshold led it to predict all cases positive; its recall was 1.0 but its precision and accuracy were 0.3. These rankings are descriptive of this one split only and do not establish which approach is generally best.

## Files and outputs

- `evaluation/calibration.py`: ECE and per-bin reliability data.
- `evaluation/comparison.py`: validation F1 threshold selection and combined metrics.
- `evaluation/visualization.py`: ROC, PR, calibration, Brier, and confusion plots.
- `evaluation/run_final_evaluation.py`: saved model inference, one final test evaluation, CSV outputs, and run metadata.
- `tests/test_final_evaluation.py`: ECE, bin-table, threshold selection, and invalid-input checks.

The final table is `artifacts/results/final_evaluation/final_model_comparison.csv`. Other saved artifacts include `calibration_bins.csv`, `test_confusion_matrices.csv`, per-model ROC/PR curve CSVs, plots, and `run_metadata.json`.

## Verification and limitations

All 31 project tests pass under the `.venv`. They cover the metric formulas and software behavior; they do not add more empirical evidence. Validation-selected thresholds can overfit the validation sample, which is why the locked test estimate matters. ECE uses only 200 test cases and ten bins, so it is a rough summary. The data is a small historical German Credit dataset, not a current lending population. The GPC's threshold behavior and Phase 5 convergence warning remain visible in the results.
