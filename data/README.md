# Data provenance and CSV contract

## Intended initial dataset

The proposed starting point is the [UCI Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), donated in 1994. UCI describes 1,000 cases, 20 attributes, and a binary classification of good versus bad credit risk. UCI lists the dataset under the Creative Commons Attribution 4.0 International license. Cite the UCI dataset page and original dataset authors in project reports.

The source includes symbolic and numeric variants. The original `german.data` is whitespace-delimited and has no header; this project does not silently fetch it or assume a locally supplied CSV has already been correctly parsed. Convert it to a header-bearing CSV deliberately, retaining documented feature names and category meanings. The binary target uses source codes `1 = good`, `2 = bad`; this project treats bad as the positive/default-risk class only when explicitly mapped by the user. The dataset target is a historical good/bad credit-risk label, not a measured universal definition of loan default.

The source does not provide the income and debt amounts needed for a defensible debt-to-income ratio. Do not derive that ratio from unrelated fields. Add engineered features only when source attributes and their semantics support the calculation.

## CSV contract

- One header row and one record per applicant/credit.
- One explicit target column configured by name.
- Target values must have exactly two observed classes for this binary project. Configure which observed label means bad/default risk; it is encoded as `1`.
- Features can be numeric or categorical. Missing values are permitted and are imputed in the training-fitted preprocessing pipeline.
- Do not include post-outcome information, identifiers that reveal the target, or columns unavailable at decision time.
- Keep source attribution and any conversion/mapping script with your research records.

Place local source files in `data/raw/`. The directory is ignored by Git to avoid committing data without reviewing its license and provenance. No result in this repository should be described as an empirical finding until real, provenance-checked data has been used.

## Local file in the original development workspace

The original development workspace contains `data/raw/german_credit.csv`, a 1,000-row, 21-column header-bearing conversion of the original symbolic source. Its 20 predictors use documented attribute names and source category codes; `credit_risk_source` contains the original numeric class labels (`1 = good`, `2 = bad`). Configure the target column as `credit_risk_source` and positive label as `2`. The raw files and conversion are excluded from Git, so a fresh checkout must obtain and prepare the data separately. The CSV has 0 missing cells and 0 exact duplicate rows on inspection. Do not call its bad-risk class observed future default; it is the dataset's historical good/bad classification.
