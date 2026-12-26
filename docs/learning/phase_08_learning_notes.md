# Phase 8 learning notes: Streamlit research dashboard

## A. What did we accomplish?

We added a browser-based research interface to help inspect the supplied German Credit data, train a selected set of models for a separate validation experiment, compare saved results, inspect applicant predictions, and view the explanation and uncertainty artifacts already produced by earlier phases. The application is decision support for an academic project. It does not approve or reject loans.

The dashboard makes the research workflow easier to demonstrate, while keeping the model calculations and saved evidence visible. Missing artifacts are reported as missing; the app does not invent charts or metrics.

## B. Technologies and libraries

- **Streamlit** turns a Python script into an interactive web application. We chose it because the project is already Python-based and it supports forms, tables, charts, file upload, and interactive controls without a separate frontend. Alternatives include Dash, Panel, and a custom web frontend. Here it provides navigation and user input, while the model implementation remains in `src/credit_risk`.
- **Plotly** renders interactive distributions, correlations, metric comparisons, and uncertainty charts. Matplotlib remains useful for the saved static Phase 7 research plots. Alternatives include Altair and Bokeh.
- **Pandas and NumPy** load and summarize tabular data and calculate the displayed numeric values.
- **scikit-learn, XGBoost, and PyTorch** are reused by the training and prediction paths. The dashboard does not replace their model APIs.
- **PyYAML** reads dataset and label settings from `config/config.yaml`, avoiding a hardcoded target name in each page.

Dependency ranges for the dashboard are `streamlit>=1.40,<2.0` and `plotly>=5.24,<7.0` in `requirements.txt`.

## C. What exactly did we implement?

`app.py` provides eight navigable sections:

1. **Project Overview** summarizes the study and the difference between conventional probabilities and explicit posterior uncertainty.
2. **Dataset Explorer** reads the configured CSV or an uploaded CSV; it shows row/column information, target counts, missingness, numeric feature distributions, and correlations.
3. **Model Training** trains selected supported models on the training partition and reports validation metrics. Each run is placed in a new `artifacts/experiments/run_<timestamp>/` directory.
4. **Model Comparison** displays the locked Phase 7 final report and any separate experiment validation summaries.
5. **Credit Risk Assessment** loads a saved model, accepts feature values, and shows a positive-class probability and risk band. BNN models additionally show MC uncertainty fields when the matching checkpoint can be loaded.
6. **Explainability** displays saved SHAP and LIME records when available.
7. **Uncertainty Analysis** displays saved BNN MC predictive summaries and their distributions.
8. **Research Results** shows the saved comparison table and Phase 7 plots.

The app reads target and positive-label settings from the YAML config. Dataset upload is parsed from in-memory bytes. Page-specific artifacts are discovered under `artifacts/models`, `artifacts/experiments`, and `artifacts/results`.

The training page creates its own train/validation/test partition but only uses train rows to fit and validation rows to score. It intentionally discards test rows in this flow. A run writes its own model and validation metrics; it does not edit the final evaluation report.

## D. Where is it implemented?

```text
app.py
requirements.txt
README.md
config/config.yaml
artifacts/
  models/                  # saved fitted research models
  experiments/             # dashboard-created validation-only runs
  results/
    final_evaluation/      # frozen Phase 7 report and plots
docs/
  ARCHITECTURE.md
  DEVELOPMENT_LOG.md
  METHODOLOGY.md
  learning/phase_08_learning_notes.md
```

The page selection and view rendering live in `app.py`. `_load_default_dataset` and `_read_csv_bytes` load/cache data; `_partition` reproduces the stratified partition; `_train_selected` handles train-only fitting and validation scoring; `_experiment_models` discovers saved model files. Inference delegates positive-probability extraction to `credit_risk.models.training.positive_probabilities` and preprocessing remains bundled with saved pipelines or the BNN checkpoint.

## E. How does it work internally?

The main flow is:

```text
configured CSV or uploaded CSV
    -> audit and target mapping
    -> select a dashboard section
    -> display data / load saved artifact / train isolated experiment
    -> render only values that exist in data or saved result files
```

For dashboard training, the target is mapped to 0/1 using the configured positive label. A seeded stratified split creates 60% training, 20% validation, and 20% test rows. Preprocessing and model fitting use only the 60% training portion. Metrics use validation predictions. The test portion is not inspected or scored by this training interface.

For applicant assessment, the submitted row is passed to the saved fitted pipeline. If the model supports probabilities, the displayed number is its estimated positive-class probability. It is not automatically a confidence or uncertainty estimate. The custom BNN can sample posterior weight distributions repeatedly; the resulting probability draws support predictive variance, predictive entropy, expected entropy, and mutual information. As in Phase 4, mutual information is the epistemic uncertainty estimate and predictive entropy is total predictive uncertainty.

User-adjustable risk bands are interface conventions for this research demonstration. They are not trained thresholds, institutional policy, or validated decision rules.

## F. Practical execution

From the project root, with `.venv` activated:

```powershell
$env:PYTHONPATH = "src"
streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Select a page from the sidebar. For an initial check, open Dataset Explorer, then Research Results. Model Training creates a new folder under `artifacts/experiments/`; saved models and validation metric CSVs are inside that run. Existing evaluation and explanation artifacts remain under `artifacts/results/`.

## G. Verification and testing

The Streamlit `AppTest` harness rendered all eight pages without exceptions. A separate interaction check selected Logistic Regression, started a training run against the configured CSV, and confirmed a success message and saved validation result. The expected bare-mode `ScriptRunContext` warning appears in AppTest and is not an app exception.

These checks establish that the UI renders and its basic training interaction completes in this environment. They do not validate model quality, all possible malformed uploads, every file-system permission scenario, or browser appearance on every platform. The final test-set report was not recomputed during dashboard work.

## H. What have we learned?

- A dashboard is a view and workflow layer around the model modules, not a new model family.
- Training, validation selection, final testing, explanation, and uncertainty remain distinct activities.
- Persisting preprocessing with a model keeps inference consistent with training.
- Streamlit reruns scripts after UI changes, so durable results belong in explicit artifact files rather than in transient variables.
- A positive-class probability can support a risk display without being described as Bayesian uncertainty.

The next and final phase is integration verification: run the complete unit suite, check project imports and dashboard entry points, review artifact/document consistency, and record any remaining limitations.
