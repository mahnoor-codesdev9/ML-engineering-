"""
train.py
========
Model construction and training utilities.

Maps directly to the internship requirements: "Random Forest",
"Gradient Boosting", "XGBoost", "LightGBM", and "Pipelines".

Design decision
----------------
Every model is wrapped in the SAME sklearn `Pipeline` shape:
    Pipeline([("preprocessor", ColumnTransformer), ("classifier", <model>)])
This is the standard scikit-learn pattern for a reason: it guarantees
identical preprocessing across all four algorithms (a fair comparison),
prevents preprocessing/data leakage during cross-validation (the
ColumnTransformer is refit on each CV training fold only), and produces a
single object that can be pickled and deployed as-is with `joblib`.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor
from src.utils import RANDOM_STATE


def get_candidate_models() -> Dict[str, object]:
    """Return the four required models with sensible, documented defaults.

    - RandomForestClassifier: n_estimators=200 for a stable variance
      reduction without excessive training time; max_depth=12 caps
      individual tree depth, which controls overfitting on a ~30k-row
      dataset with ~100 one-hot-encoded columns and keeps training time
      predictable (unbounded depth lets individual trees memorise noise,
      which hurts generalisation and gives little benefit once 200 trees
      are already averaging out variance); class_weight="balanced"
      because the target is imbalanced (~76% <=50K vs ~24% >50K, see EDA),
      which otherwise biases tree splits toward the majority class.
    - GradientBoostingClassifier: scikit-learn's classic sequential
      boosting implementation, included as the direct requirement
      ("Gradient Boosting") distinct from XGBoost/LightGBM.
    - XGBClassifier: histogram-free exact/approx boosting with strong
      regularisation defaults; eval_metric="logloss" avoids a sklearn
      deprecation warning and matches our binary objective.
    - LGBMClassifier: leaf-wise (rather than level-wise) boosting, which
      is why it is included alongside XGBoost -- the two use different
      tree-growth strategies, giving a genuinely different model rather
      than a re-implementation of the same idea.

    All models share `random_state=RANDOM_STATE` for reproducibility.
    """
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=5,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=-1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        ),
    }
    return models


def build_pipeline(model) -> Pipeline:
    """Wrap a classifier together with the shared preprocessing step."""
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", model),
    ])


def cross_validate_model(pipeline: Pipeline, X, y, cv_folds: int = 5) -> Dict[str, np.ndarray]:
    """Run stratified k-fold cross-validation and return per-fold scores
    for accuracy, precision, recall, f1, and roc_auc.

    StratifiedKFold (not plain KFold) is used because the target is
    imbalanced -- stratification keeps the ~76/24 class ratio consistent
    across every fold, so no fold is accidentally starved of the
    minority (>50K) class.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return scores


# ---------------------------------------------------------------------------
# OPTIONAL ENHANCEMENT (beyond the internship requirements)
# ---------------------------------------------------------------------------
# Light hyperparameter tuning for the best-performing model via
# GridSearchCV. This is NOT one of the required Week 3 topics -- it is
# included as a clearly-separated, optional step to push the final chosen
# model a bit further, in the same way a real project would iterate once
# a baseline is established. It is skipped entirely if not explicitly
# called from the notebook.
def tune_model(pipeline: Pipeline, param_grid: dict, X, y, cv_folds: int = 3) -> GridSearchCV:
    """[ENHANCEMENT] Grid search over a small, targeted parameter grid for
    the single best model identified during comparison, scored on ROC AUC
    (a threshold-independent metric appropriate for an imbalanced target).
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    search.fit(X, y)
    return search
