# Credit Risk Assessment Research Framework

An academic research prototype for comparing conventional classification with probabilistic AI in credit risk assessment. It is a decision-support and learning project, not a production banking or automated loan-approval system.

## Current status

Phases 1–9 establish data handling, conventional and probabilistic models, BNN Monte Carlo uncertainty, SHAP/LIME explanations, calibration analysis, one final held-out test comparison, and the Streamlit research dashboard. Findings are exploratory and specific to one historical dataset and split.

The local German Credit data, fitted models, and generated research outputs are intentionally excluded from Git. A fresh clone starts with the source and documentation; provide a provenance-checked CSV before using Dataset Explorer or model training. Saved result views remain empty until their artifacts are generated locally.

## Setup

Use Python 3.11 or 3.12 (the initial dependencies are also compatible with Python 3.13):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the Phase 1 verification checks:

```powershell
python -m unittest discover -s tests -v
```

Train the five conventional baselines after placing and documenting a suitable CSV:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_baselines --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2
```

The command makes a reproducible 60/20/20 train/validation/final-test split, fits preprocessing and models on training rows, and reports metrics on validation rows only. It writes model pipelines to `artifacts/models/` and validation metrics plus run metadata to `artifacts/results/`. It does not evaluate the held-out test partition.

Train the custom Bayesian neural network with the same split and label mapping:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_bayesian_nn --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2 --seed 42 --epochs 50 --batch-size 64
```

Its checkpoint and fitted preprocessor are saved to `artifacts/models/`; validation metrics and training metadata go to `artifacts/results/`. Current predictions use sigmoid of posterior-mean weights as a plug-in prediction. They are not the posterior predictive mean; Monte Carlo posterior prediction is Phase 4.

Estimate Phase 4 uncertainty using the saved checkpoint and the matching split seed:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_uncertainty --csv data/raw/german_credit.csv --checkpoint artifacts/models/bayesian_nn.pt --target credit_risk_source --positive-label 2 --seed 42 --n-samples 100 --sample-seed 2026
```

The runner saves per-applicant uncertainty summaries and raw probability draws under `artifacts/results/`. It still does not evaluate the final test partition.

Train the additional probabilistic baselines on the same split:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.models.run_probabilistic --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2 --seed 42
```

This saves fitted models in `artifacts/models/` and validation comparisons in `artifacts/results/additional_probabilistic_validation_metrics.csv`.

Generate global SHAP and individual SHAP/LIME explanations from the saved baseline and BNN models:

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.explainability.run_explanations --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2 --seed 42
```

Explanation tables and LIME fidelity metadata are saved in `artifacts/results/`. SHAP and LIME explain model outputs; neither calculates predictive uncertainty.

The final evaluation is recorded under `artifacts/results/final_evaluation/`. It selects thresholds on validation F1, then evaluates each model on the held-out test set once. Do not rerun this analysis after making model or threshold changes and continue to call the result a final test estimate; any changed model requires a new untouched test set for a fresh final estimate.

The data utilities can be imported from `src` in a Python session by adding `src` to `PYTHONPATH`, or by installing the project once packaging is added in a later phase.

## Run the dashboard

```powershell
$env:PYTHONPATH = "src"
streamlit run app.py
```

The dashboard can inspect the configured local CSV or an uploaded CSV, train selected models into a separate validation-only experiment folder, and display the saved final evaluation and explanation artifacts. Training in the dashboard does not overwrite the frozen final test report. If expected artifacts are absent, the dashboard reports that they are unavailable instead of showing invented results.

On a fresh checkout, place a documented CSV at `data/raw/german_credit.csv`, or upload it using the dashboard sidebar. Confirm `data.path`, `data.target_column`, and `data.positive_label` in `config/config.yaml` before training. The included config expects the German Credit target field `credit_risk_source` and positive label `2`.

## Data

See [data/README.md](data/README.md) for the intended German Credit source, license, target interpretation, and CSV requirements. Put a user-obtained, documented CSV in `data/raw/`; Git ignores raw and processed data by default. The loader requires an explicit target column and positive-class label so the meaning of `1` (default/bad risk) is not guessed.

## Git handoff

`.gitignore` excludes local datasets, virtual environments, fitted models, generated results, dashboard experiments, and Streamlit secrets. This avoids committing large or locally generated files by accident. The `.gitkeep` files preserve the expected empty data and artifact folders. Review the staged file list before committing; configure a remote only after choosing the intended Git hosting repository.

## Research principles

- Fit all imputers, encoders, and scalers on training data through a scikit-learn pipeline.
- Use one fixed, stratified split and a recorded seed when comparing models.
- Do not treat ordinary class probabilities as Bayesian parameter uncertainty.
- Do not derive financial ratios unless their source columns exist and their meaning is documented.
- Keep test data for final evaluation after model selection.

## Roadmap

1. Data loading, audit, exploration foundations, and preprocessing (complete).
2. Conventional baselines: logistic regression, decision tree, random forest, SVM, XGBoost (complete).
3. In-house PyTorch Bayesian neural network and variational training (complete).
4. Monte Carlo predictive uncertainty (complete).
5. Naive Bayes, Bayesian network, and Gaussian process comparisons (complete).
6. SHAP and LIME explanations (complete).
7. Calibration and evaluation reports (complete).
8. Streamlit research dashboard (complete).
9. Integration checks and final documentation (complete).

Each phase has a gate: its implementation, verification, and learning report are completed before the next phase begins.
