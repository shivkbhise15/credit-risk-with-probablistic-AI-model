# Phase 1 learning notes: data foundations

## Why data handling is part of the model

A model learns patterns from the table it receives. If a target is mapped backwards, a row is duplicated, a category is encoded inconsistently, or information from the test set influences preprocessing, model scores can be misleading. Phase 1 makes those choices visible before training begins.

## Dataset and target

The proposed UCI Statlog German Credit dataset describes 1,000 historical credit cases with 20 attributes and a good/bad credit-risk outcome. It is a small historical classification dataset, not a modern population-wide definition of default. Its `good` and `bad` categories are the source labels. In our binary convention, the researcher explicitly chooses the `bad` source label as positive class 1. This is why `validate_binary_target` takes `positive_label` as an argument instead of guessing.

## Missing values, categories, and scaling

Many algorithms require numbers. A categorical value such as employment class cannot be treated as a meaningful measurement just because it has an integer code, so one-hot encoding creates an indicator for each observed category. Missing numeric fields are replaced by the training median; missing categories by the training mode. Numeric columns are standardized as `(x - mean) / standard deviation`, with mean and deviation learned on training rows. Scaling helps distance- and gradient-based models compare features on similar numerical ranges.

The scikit-learn `Pipeline` and `ColumnTransformer` keep these learned operations together. The correct workflow is:

```python
preprocessor.fit(X_train)
X_train_ready = preprocessor.transform(X_train)
X_test_ready = preprocessor.transform(X_test)
```

Calling `fit` on all rows would let test-set statistics influence training. That is data leakage. `handle_unknown="ignore"` lets the fitted encoder safely process a category first seen after training.

## Audit and duplicates

`audit_dataset` reports row/column counts, exact duplicate count, per-column missing counts and dtypes, and (when requested) target counts/prevalence. It reports rather than silently altering the input. `remove_exact_duplicates` is explicit and keeps the first identical row. Whether duplicates represent accidental repeats or legitimate repeated observations should be checked against dataset documentation before removal.

## Feature engineering

A financial ratio is meaningful only when its operands exist and mean what the formula assumes. `add_ratios` therefore requires a mapping such as `{"debt_income": ("debt_amount", "income_amount")}`. It does not infer that unrelated German Credit fields are income or debt. A zero denominator becomes missing rather than infinity, so the training-fitted imputer can handle it consistently.

## Stratification and reproducibility

Credit outcomes can be imbalanced. A stratified split approximately preserves each class's share in both partitions. A fixed random seed makes the partition repeatable. Model selection and threshold tuning will later use validation data; the held-out test partition should be reserved for final assessment.

## Technologies introduced

- **Python** organizes the reusable project modules and tests.
- **pandas** reads and manipulates labelled tables, making it suitable for CSV and data audits. Alternatives include Polars and direct NumPy arrays, but they provide less convenient labelled-column handling for this stage.
- **NumPy** supports numerical operations; here it is used only for safe ratio handling. Alternatives include Python arithmetic and other array libraries.
- **scikit-learn** supplies composable preprocessing and stratified splitting. Its pipelines prevent fit/transform steps from being scattered across training code. Later it will also provide conventional estimators and metrics.
- **PyYAML** is declared for human-readable configuration in later phases; Phase 1's functions accept explicit arguments and do not yet load configuration automatically.

The present environment is Python 3.13.3, although the project targets Python 3.11/3.12. The code is kept within standard language features compatible with all three. No neural-network or Bayesian package is introduced in this phase.

## Current limits and next learning step

There is no local dataset yet, so no real distribution plots, class imbalance report for German Credit, model, or result can be shown. Phase 2 will introduce supervised classification objectives and teach how linear logits, decision rules, tree ensembles, and SVM margins differ. Standard probability outputs from some estimators will be distinguished from Bayesian posterior uncertainty.
