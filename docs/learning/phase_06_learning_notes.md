# Phase 6 learning notes: SHAP and LIME

## What needs explaining?

A model may estimate a probability, but a user may also ask which input fields pushed the prediction toward the bad-risk class. Feature attribution methods explain a fitted model's output by assigning contributions to input features. They answer a different question from Phase 4: predictive uncertainty asks how variable predictions are over plausible models; SHAP/LIME asks how the chosen model output changes with features. An explanation is not a causal effect and is not a confidence interval.

## SHAP intuition

SHAP is based on Shapley values from cooperative game theory. Imagine features as players that jointly produce the model prediction. A feature's contribution is its average marginal change in prediction across possible coalitions of other features, relative to a background reference. In simplified form:

`model_output(x) = base_value + sum_i phi_i(x)`.

`base_value` is the expected model output under the selected background data; `phi_i` is the signed contribution for feature `i`. Positive values move the explained output toward the positive class; negative values move it away. The precise output scale depends on the explainer configuration. This project uses probability output for tree SHAP and identity-linked positive-class probability for Kernel SHAP. SHAP's KernelExplainer supports a general prediction function and estimates values from perturbed coalitions. [KernelExplainer documentation](https://shap.readthedocs.io/en/stable/generated/shap.KernelExplainer.html)

### Explainer selection in this project

- **TreeExplainer** is used for fitted Random Forest, Decision Tree, or XGBoost pipelines. The saved preprocessing transforms the raw DataFrame first. SHAP values are then reported for transformed numeric columns and individual one-hot category indicators.
- **KernelExplainer** is used for model APIs without a compatible specialized tree route. It receives the raw DataFrame and calls the model's positive-class probability function. This supports Logistic Regression and the BNN adapter, but costs more model evaluations.
- The BNN adapter calls the Phase 4 Monte Carlo predictor with a fixed draw count and seed, then exposes only the posterior predictive mean probability. SHAP does not receive variance, entropy, or mutual information.

Global importance in this phase is mean absolute SHAP value across a selected sample of validation applicants. It loses direction by taking absolute values. Local SHAP values retain signs for each applicant. Background choice, encoded feature granularity, correlated attributes, and finite Kernel SHAP sampling affect the values.

## LIME intuition

LIME stands for Local Interpretable Model-Agnostic Explanations. It creates perturbed rows near one applicant, asks the fitted model for class probabilities, and fits a simple weighted linear surrogate. Perturbations closer to the applicant receive higher weight. The surrogate is intended to approximate the complex model locally, not to replace it globally.

The `local_score` records how well that local surrogate fits the sampled neighborhood. A high score means it approximated the model locally for those perturbations; it does not mean the original model is correct. Feature weights are signed: positive contributions push toward bad risk under this local approximation, negative contributions push away. They may vary when the random seed, sample count, representation, or neighborhood changes.

Because the raw credit table mixes numbers and strings, the adapter presents LIME with a numeric matrix and declares categorical columns. It maps perturbed codes back into a raw DataFrame before calling the saved pipeline. Unseen categories are mapped to a reserved unknown value and then handled by the pipeline's unknown-category behavior.

## What the German Credit explanations showed

For the Random Forest, mean absolute Tree SHAP values were computed across 50 validation applicants using 30 background training rows. The largest values in that subset were checking-account status `A14` (~0.0595), checking-account status `A11` (~0.0459), and duration in months (~0.0361). These values describe contributions to that model's positive-class probability for this validation subset. They are not statements that those fields cause credit outcomes or that the same ranking will hold in another sample.

The generated LIME explanations are local to one validation applicant each. Logistic Regression and BNN local lists contain both positive and negative contributions; their different coefficients or terms reflect different fitted models. The BNN's LIME and Kernel SHAP calls explain a fixed-seed Monte Carlo posterior predictive mean; this remains distinct from the BNN's uncertainty measures.

## Files and execution

- `explainability/shap_explainer.py`: result structure, TreeExplainer/KernelExplainer selection, local values, and global aggregation.
- `explainability/lime_explainer.py`: mixed-feature adapter and local LIME result.
- `explainability/predictors.py`: deterministic posterior predictive probability adapter for the BNN.
- `explainability/run_explanations.py`: reloads saved artifacts, reconstructs the split, and writes tables.
- `tests/test_explainability.py`: tree SHAP, Kernel SHAP, and LIME checks.

```powershell
$env:PYTHONPATH = "src"
python -m credit_risk.explainability.run_explanations --csv data/raw/german_credit.csv --target credit_risk_source --positive-label 2 --seed 42 --background-rows 30 --explained-rows 50 --kernel-samples 120 --lime-samples 500 --bnn-samples 12
```

The runner writes global/local SHAP CSVs, LIME contribution CSVs, and LIME fidelity/prediction metadata under `artifacts/results/`. Its BNN explanation uses a fixed 12 posterior draws per query in this recorded run.

## Verification and limitations

All 28 project tests pass. Tree SHAP, Kernel SHAP, and LIME have each been executed against saved fitted pipelines. The real-data explanation run used a subset of validation applicants for global importance and two applicants for the BNN SHAP local output. Kernel SHAP and LIME are sampling methods; outputs can vary with settings and runtime. Correlated features can share or redistribute attribution. Neither method estimates uncertainty, identifies causes, or validates model fairness.
