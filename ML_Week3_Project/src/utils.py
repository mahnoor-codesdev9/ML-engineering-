"""
utils.py
========
Shared constants and small helper functions used across the project.

Design decision
----------------
Column lists (numerical vs. categorical) and the random seed are defined
ONCE here and imported everywhere else (EDA notebook, feature engineering
notebook, src.preprocessing, src.train). This avoids the classic notebook
bug where a column list is silently redefined in two places and drifts out
of sync as the project grows.
"""

from __future__ import annotations

import random
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Seed every RNG the project touches (python, numpy).

    Called once at the top of every notebook so that train/test splits,
    model initialisation, and any stochastic step are reproducible run
    to run -- a baseline expectation for a portfolio-quality project.
    """
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Dataset schema (Adult Income / "Census Income" dataset)
# ---------------------------------------------------------------------------
TARGET_COLUMN = "income"

# Raw column names as they appear in adult.csv
NUMERICAL_FEATURES = [
    "age",
    "fnlwgt",
    "education.num",
    "capital.gain",
    "capital.loss",
    "hours.per.week",
]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital.status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native.country",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# The dataset encodes missing values as the string "?" rather than NaN.
MISSING_TOKEN = "?"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_data(path: str) -> pd.DataFrame:
    """Load adult.csv and normalise missing-value markers to NaN.

    Why here and not inline in every notebook: the "?" -> NaN conversion
    is a data-cleaning decision that must be applied identically every
    time the file is read, otherwise EDA and modelling notebooks could
    end up seeing a different number of missing values.
    """
    df = pd.read_csv(path)
    df = df.replace(MISSING_TOKEN, np.nan)
    return df


def print_section(title: str) -> None:
    """Print a consistent section divider for readable notebook output."""
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")
