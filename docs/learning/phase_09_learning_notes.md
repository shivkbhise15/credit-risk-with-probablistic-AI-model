# Phase 9 learning notes: integration and handoff

## A. What did we accomplish?

We checked that the project modules work together after all implementation phases. This phase focused on catching integration defects and making the research state understandable to the next person who opens the project. It did not change model definitions or use the final test split to choose models.

## B. Technologies and tools

- **Python `unittest`** runs the project’s automated checks. It is included with Python, so no separate test framework is required. `pytest` is a common alternative, but the existing suite uses standard-library unittest.
- **Python `compileall`** checks that source files can be compiled, catching syntax errors across the application, source package, and tests.
- **Pandas** was used in a read-only consistency check to confirm the saved final comparison contains nine model rows.
- **Streamlit AppTest** was used in Phase 8 to exercise page rendering and a model-training action without manually operating a browser.

## C. What exactly did we verify?

The full unit suite covers data validation and preprocessing, conventional model registry and runners, BNN layer/ELBO/training behavior, Monte Carlo uncertainty, additional probabilistic models, explanation wrappers, calibration and threshold selection. Some integration tests create small synthetic fixtures. They verify software behavior and are not experimental evidence.

The dashboard check rendered all eight sections and exercised a Logistic Regression training interaction. This saved a separate validation experiment under `artifacts/experiments/`. It did not overwrite the Phase 7 results. The final report remains the saved nine-model CSV in `artifacts/results/final_evaluation/`.

## D. Relevant files

```text
app.py
src/credit_risk/                 # implementation modules from Phases 1–7
tests/                            # focused unit/integration checks
artifacts/results/final_evaluation/
artifacts/experiments/            # dashboard-created validation runs
docs/ARCHITECTURE.md
docs/METHODOLOGY.md
docs/DEVELOPMENT_LOG.md
docs/learning/phase_09_learning_notes.md
```

The detailed responsibilities of source files are documented in [ARCHITECTURE.md](../ARCHITECTURE.md). Methods and assumptions are documented in [METHODOLOGY.md](../METHODOLOGY.md).

## E. Verification workflow

```text
compile project files
    -> run all unit tests
    -> exercise dashboard pages and training action
    -> check saved final result files and row count
    -> document research limitations and next steps
```

The final report was only read to verify that it exists and contains nine rows. It was not regenerated, rescored, or used to modify thresholds.

## F. Commands

From the project root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m compileall -q app.py src tests
python -m unittest discover -s tests -v
streamlit run app.py
```

The test command completed with 31 passing tests. Compilation completed without errors. The dashboard’s AppTest page and training interaction checks completed without app exceptions. Saved experiment results are in timestamped experiment directories; the locked final evaluation remains in `artifacts/results/final_evaluation/`.

## G. Limitations and unresolved issues

Passing tests establish expected software behavior on covered cases; they do not establish scientific validity or production readiness. The data is a small, historical, single-source dataset with one split. The GP optimizer warning and all-model-positive test predictions are documented. The BNN’s uncertainty depends on a mean-field variational approximation and finite Monte Carlo draws. The UI’s configurable risk bands are illustrative display rules.

## H. What have we learned?

- Unit checks, UI checks, and research evaluation answer different questions.
- A saved test result should remain fixed after it has informed a final report.
- Separate experiment folders make dashboard work traceable without confusing a new validation run with the locked final comparison.
- Results from a single dataset and split should be presented as exploratory evidence, not a universal model ranking.

The implementation phases are complete. A future research extension should use a newly sourced and documented dataset or a newly reserved evaluation set before testing changed models.
