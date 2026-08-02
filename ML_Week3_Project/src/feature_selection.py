"""
feature_selection.py
=====================
Feature selection utilities. Maps directly to the internship requirement
"Feature Selection".

Two complementary techniques are implemented:

1. Correlation-based filtering (numerical features only) -- fast, model
   -agnostic, and useful for spotting redundant numeric features before
   any model is trained.
2. Tree-based feature importance (post-hoc, using a fitted Random Forest)
   -- captures nonlinear relationships and interactions that a linear
   correlation coefficient cannot see, and works naturally on the
   one-hot-encoded feature space.

Design decision: both methods are used for REPORTING / INSIGHT rather than
to silently drop columns before modelling. The final production Pipeline
(see train.py) still receives all original features -- pruning is a
transparent, documented decision made in the notebook after reviewing
these outputs, not a hidden step baked into the pipeline. This keeps the
pipeline honest and reproducible: what you see in the notebook is what
the model actually used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def correlation_with_target(df: pd.DataFrame, numerical_features: list[str],
                             target: pd.Series) -> pd.Series:
    """Point-biserial-style correlation of each numeric feature with the
    (binary) target, sorted by absolute strength.

    Since the target is binary (0/1), Pearson correlation between a
    numeric feature and the target is equivalent to the point-biserial
    correlation coefficient, which is the standard, well-understood tool
    for this exact situation.
    """
    corr = df[numerical_features].apply(lambda col: col.corr(target))
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def numerical_correlation_matrix(df: pd.DataFrame, numerical_features: list[str]) -> pd.DataFrame:
    """Pairwise correlation matrix among numerical features, used to spot
    redundant / highly collinear features."""
    return df[numerical_features].corr()


def get_tree_based_importance(fitted_model, feature_names: np.ndarray) -> pd.DataFrame:
    """Extract and sort feature importances from a fitted tree-based
    estimator (RandomForest, GradientBoosting, XGBoost, LightGBM all
    expose `.feature_importances_` after fitting).

    Parameters
    ----------
    fitted_model : a fitted estimator with a `feature_importances_` attribute
    feature_names : names of the features AFTER preprocessing (i.e. after
        one-hot encoding), typically obtained via
        `preprocessor.get_feature_names_out()`.
    """
    importances = fitted_model.feature_importances_
    result = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return result
