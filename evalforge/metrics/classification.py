"""Classification metrics: accuracy, precision, recall, F1, AUC-ROC."""

from __future__ import annotations

import numpy as np

from evalforge.core.registry import metric
from evalforge.metrics.base import validate_inputs


@metric("accuracy")
def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = validate_inputs(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


@metric("precision")
def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged precision across all classes."""
    y_true, y_pred = validate_inputs(y_true, y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    precisions = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        precisions.append(p)
    return float(np.mean(precisions))


@metric("recall")
def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged recall across all classes."""
    y_true, y_pred = validate_inputs(y_true, y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    recalls = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recalls.append(r)
    return float(np.mean(recalls))


@metric("f1")
def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged F1 score."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return float(2 * p * r / (p + r))


@metric("auc_roc")
def auc_roc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """AUC-ROC for binary classification via trapezoidal integration.

    Expects y_scores as continuous probabilities, y_true as binary labels.
    """
    y_true, y_scores = validate_inputs(y_true, y_scores)

    desc_indices = np.argsort(y_scores)[::-1]
    y_true_sorted = y_true[desc_indices]

    num_pos = np.sum(y_true == 1)
    num_neg = np.sum(y_true == 0)
    if num_pos == 0 or num_neg == 0:
        return 0.0

    tp = 0
    fp = 0
    tpr_prev = 0.0
    fpr_prev = 0.0
    auc = 0.0

    for label in y_true_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / num_pos
        fpr = fp / num_neg
        auc += (fpr - fpr_prev) * (tpr + tpr_prev) / 2
        tpr_prev = tpr
        fpr_prev = fpr

    return float(auc)
