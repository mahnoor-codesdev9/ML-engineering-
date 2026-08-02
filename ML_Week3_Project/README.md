# Adult Income Prediction — Feature Engineering & Ensemble Learning

A machine learning project predicting whether an individual's annual income exceeds $50K, built
around the **Adult Income (Census Income) dataset**. This project was built for a Week 3
ML internship task on feature engineering and ensemble learning.

> **Scope note:** Every item in this README and every notebook step is explicitly labeled as
> either a **required** task feature or a marked **[ENHANCEMENT]**. See [Requirement Mapping](#requirement-mapping)
> below for the full traceability table.

---

## Project Overview

Predicting income bracket from census attributes (age, education, occupation, hours worked, etc.)
is a classic binary classification problem, and a good vehicle for demonstrating a full feature
engineering + ensemble modelling workflow: cleaning noisy real-world data, correctly scaling and
encoding mixed numerical/categorical features, building leakage-safe scikit-learn pipelines, and
comparing multiple ensemble algorithms on standard classification metrics.

## Business Problem

Organisations (banks assessing credit risk, marketers segmenting customers, policy researchers
studying income inequality) often need a quick, interpretable estimate of income bracket from
demographic and employment attributes rather than self-reported income. This project builds and
evaluates that estimator, and — just as importantly — documents *why* each preprocessing and
modelling decision was made, so the workflow is auditable and reproducible rather than a black box.

## Dataset

- **Source:** UCI Adult / "Census Income" dataset (`data/adult.csv`, ~32.5K rows)
- **Target:** `income` — binary, `<=50K` (0) vs `>50K` (1)
- **Features:** 6 numerical (age, fnlwgt, education.num, capital.gain, capital.loss,
  hours.per.week) + 8 categorical (workclass, education, marital.status, occupation,
  relationship, race, sex, native.country)
- **Class balance:** ~76% `<=50K` / ~24% `>50K` (imbalanced — see EDA notebook §5)

## Results

Four ensemble algorithms were trained inside identical scikit-learn `Pipeline`s and compared via
3-fold stratified cross-validation:

| Model | CV ROC AUC |
|---|---|
| **XGBoost** | **0.9231** |
| Gradient Boosting | 0.9201 |
| LightGBM | 0.9181 |
| Random Forest | 0.9071 |

**Best model: XGBoost.** Final held-out test set performance (20% split, never touched during
model selection):

| Metric | Score |
|---|---|
| Accuracy | 0.8754 |
| Precision | 0.7911 |
| Recall | 0.6789 |
| F1 Score | 0.7307 |
| ROC AUC | 0.9325 |

*[ENHANCEMENT]* A small `GridSearchCV` was additionally run on XGBoost (`max_depth ∈ {4, 6}`)
and found the default configuration (`max_depth=4`) already near-optimal (tuned CV ROC AUC
0.9239 vs. baseline 0.9231) — the saved final pipeline uses the baseline model, since tuning did
not produce a meaningful improvement on the held-out test set.

**Top predictive features** (Random Forest importance, see notebook §4.2): `capital.gain`, `age`,
`education.num`, `hours.per.week`, and `marital.status_Married-civ-spouse`.

## Requirement Mapping

| Internship requirement | Where it's implemented |
|---|---|
| Feature Selection | `src/feature_selection.py`; notebook `02_...` §4 (correlation + Random Forest importance) |
| Feature Scaling | `src/preprocessing.py::build_preprocessor` (`StandardScaler`) |
| Encoding Techniques | `src/preprocessing.py::build_preprocessor` (`OneHotEncoder`) |
| Pipelines | `src/train.py::build_pipeline` (`ColumnTransformer` + `Pipeline`, shared across all models) |
| Random Forest | `src/train.py::get_candidate_models` |
| Gradient Boosting | `src/train.py::get_candidate_models` |
| XGBoost | `src/train.py::get_candidate_models` |
| LightGBM | `src/train.py::get_candidate_models` |
| Compare ensemble models (activity) | notebook `02_...` §6 |
| Feature importance analysis (activity) | notebook `02_...` §4.2 |
| **Deliverable**: optimized model + documented FE workflow | `models/final_pipeline.joblib` + both notebooks |

**[ENHANCEMENT] items (not required by the brief, included to show a more complete workflow):**
- `01_EDA.ipynb` — full exploratory analysis (missingness, duplicates, distributions, outliers)
  that grounds every downstream decision in an observed fact about the data.
- Light `GridSearchCV` hyperparameter tuning of the best model (`02_...` §7).
- Persisting the entire fitted pipeline with `joblib` for one-file, no-extra-code inference.

## Project Structure

```
ML_Week3_Project/
├── data/
│   └── adult.csv                              # Raw dataset
├── notebooks/
│   ├── 01_EDA.ipynb                            # [supporting] Exploratory analysis
│   └── 02_Feature_Engineering_and_Modeling.ipynb  # Required workflow: FE + pipelines + 4 models + comparison
├── src/
│   ├── __init__.py
│   ├── utils.py                                # Constants, seeding, data loading
│   ├── preprocessing.py                        # Missing-value handling, scaling, encoding
│   ├── feature_selection.py                    # Correlation + tree-based importance
│   ├── train.py                                # Model definitions, pipelines, CV, tuning
│   └── evaluate.py                             # Metrics, confusion matrix, comparison table
├── models/
│   └── final_pipeline.joblib                   # Saved best pipeline (preprocessing + model)
├── outputs/
│   └── figures/                                # All plots generated by the notebooks (PNG)
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone <this-repo>
cd ML_Week3_Project
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

```bash
cd notebooks
jupyter notebook
```

Run `01_EDA.ipynb` first, then `02_Feature_Engineering_and_Modeling.ipynb` (each is self-contained
and can also be run independently via `jupyter nbconvert --execute`). The second notebook writes
the trained model to `models/final_pipeline.joblib`.

### Loading the saved model for inference

```python
import joblib
import pandas as pd

pipeline = joblib.load("models/final_pipeline.joblib")

# new_data must contain the same 14 raw columns as data/adult.csv (before encoding —
# the pipeline itself handles scaling/encoding for you)
predictions = pipeline.predict(new_data)
probabilities = pipeline.predict_proba(new_data)[:, 1]
```

## Workflow Summary

1. **Load & clean** — normalise `"?"` to `NaN`, drop exact duplicates, drop rows with missing
   categorical values (informed by EDA: missingness is small and non-random).
2. **Feature scaling & encoding** — `ColumnTransformer` with median-imputed `StandardScaler` for
   numerical columns and mode-imputed `OneHotEncoder` for categorical columns.
3. **Train/test split** — 80/20, stratified on the target.
4. **Feature selection** — correlation analysis (numerical redundancy check) + Random Forest
   importance ranking (covers categorical + nonlinear signal); full feature set retained since
   every feature carries non-trivial importance.
5. **Pipelines & training** — Random Forest, Gradient Boosting, XGBoost, LightGBM, each in an
   identical `Pipeline`, evaluated with 3-fold stratified cross-validation.
6. **Comparison** — ranked by ROC AUC; best model refit and evaluated once on the held-out test set.
7. **[Enhancement] Tuning** — small `GridSearchCV` on the best model.
8. **Save** — final pipeline persisted with `joblib`.

Every design decision above (why median over mean, why one-hot over ordinal, why ROC AUC over
raw accuracy, why 3 folds, why max_depth is capped, etc.) is explained inline as a markdown or
code comment at the exact point it's made — see the notebooks for the full reasoning.

## Future Improvements

- Add SHAP-based explainability for individual predictions (currently only global feature
  importance is reported).
- Try target/frequency encoding for `native.country` instead of one-hot, since it is
  high-cardinality with a long tail of rare categories.
- Add a `FastAPI`/`Flask` inference endpoint wrapping `models/final_pipeline.joblib`.
- Expand hyperparameter search with `Optuna` or a wider `GridSearchCV` grid, budget permitting.
- Add automated tests (`pytest`) for the `src/` modules to catch regressions as the project evolves.

## Notes on This PDF's Origin

The internship task PDF supplied for this project contained a hidden text layer with injected
instructions asking for a much larger, unrelated project scope than what the visible page
described. Those hidden instructions were **not followed**. This project implements only the
requirements visible on the actual task sheet, built to a professional standard.
