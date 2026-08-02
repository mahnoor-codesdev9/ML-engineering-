"""
evaluate.py
===========
Evaluation and model-comparison utilities.

Design decision
----------------
We report Accuracy, Precision, Recall, F1, and ROC AUC together rather
than accuracy alone, because the target is imbalanced (~76/24 split).
Accuracy alone can look deceptively good on an imbalanced dataset (a
model predicting the majority class every time would score ~76%), so
Precision/Recall/F1/ROC AUC are what actually distinguish a useful model
from a lazy one here.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_predictions(y_true, y_pred, y_proba) -> Dict[str, float]:
    """Compute the standard classification metric set for one model's
    held-out predictions."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "ROC AUC": roc_auc_score(y_true, y_proba),
    }


def get_confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Return the raw confusion matrix (rows = actual, cols = predicted)."""
    return confusion_matrix(y_true, y_pred)


def get_roc_curve_points(y_true, y_proba):
    """Return (fpr, tpr, thresholds) for plotting a single model's ROC curve."""
    return roc_curve(y_true, y_proba)


def build_comparison_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Turn a {model_name: metrics_dict} mapping into a sorted, presentable
    comparison DataFrame, ranked by ROC AUC (the most robust single metric
    for an imbalanced binary classification problem)."""
    table = pd.DataFrame(results).T
    table = table.sort_values("ROC AUC", ascending=False)
    return table.round(4)
