"""
preprocessing.py
=================
Missing-value handling and the scikit-learn ColumnTransformer that performs
feature scaling + encoding.

Maps directly to the internship requirements: "Feature Scaling" and
"Encoding Techniques".

Design decisions
-----------------
1. We build ONE ColumnTransformer and reuse it inside every model's
   Pipeline (see train.py) rather than pre-transforming the data once and
   reusing the transformed array. Fitting the transformer *inside* each
   model's Pipeline means every model sees exactly the same preprocessing
   logic and, critically, the transformer is fit ONLY on the training fold
   during cross-validation -- avoiding data leakage from the validation/
   test fold into the scaler's mean/std or the encoder's category list.

2. StandardScaler for numerical features: several of our candidate models
   (Logistic-Regression-style linear boundaries are not used here, but
   distance/gradient-based sensitivity still matters for regularised trees
   and for consistent, comparable feature importances) benefit from
   standardised inputs, and it costs nothing for the tree-based models we
   do use (RF, Gradient Boosting, XGBoost, LightGBM are scale-invariant,
   so scaling numeric features is "free" here and keeps the pipeline
   general enough to drop in a linear model later without modification).

3. OneHotEncoder for categorical features: all of our categorical columns
   (workclass, education, marital status, occupation, relationship, race,
   sex, native country) are NOMINAL -- they have no inherent order -- so
   one-hot encoding is the correct choice (an ordinal/label encoding would
   incorrectly imply e.g. "Divorced" > "Married" numerically). We use
   handle_unknown="ignore" so the pipeline does not crash if the model is
   later served a category value it never saw during training.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values in key categorical columns.

    The Adult dataset's missingness is concentrated in `workclass`,
    `occupation`, and `native.country` (all originally encoded as "?").
    Missingness here is not random noise -- it typically corresponds to
    people who were unemployed / never worked, so a bare mode-imputation
    would quietly misrepresent that group. Given missing rows are a small
    fraction of the ~32.5k total (see EDA notebook), we drop them for a
    clean, leakage-free target-independent cleaning step and document the
    row-count impact explicitly in the notebook.

    Any *remaining* missingness inside the modelling pipeline itself (e.g.
    if this function is skipped, or on future unseen data) is still safely
    handled by the SimpleImputer inside `build_preprocessor`.
    """
    before = len(df)
    df = df.dropna(subset=CATEGORICAL_FEATURES).reset_index(drop=True)
    after = len(df)
    print(f"Dropped {before - after} rows with missing categorical values "
          f"({(before - after) / before:.2%} of dataset). Remaining rows: {after}")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer used inside every model Pipeline.

    Numerical branch : median imputation -> StandardScaler
    Categorical branch: most-frequent imputation -> OneHotEncoder

    Median (not mean) imputation is used for numerical features because
    columns like `capital.gain` / `capital.loss` are extremely
    right-skewed (see EDA notebook), and the median is robust to that
    skew whereas the mean would be pulled toward outliers.
    """
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def encode_target(series: pd.Series) -> pd.Series:
    """Encode the target income column to binary 0/1.

    '<=50K' -> 0, '>50K' -> 1. Values are stripped of whitespace and any
    trailing period first, since the raw Adult dataset inconsistently uses
    both "'>50K'" and "'>50K.'" depending on source split.
    """
    cleaned = series.astype(str).str.strip().str.rstrip(".")
    return cleaned.map({"<=50K": 0, ">50K": 1}).astype(int)
