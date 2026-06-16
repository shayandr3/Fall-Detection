"""
Shared evaluation metrics.

All three trainers funnel their predictions through :func:`evaluate` so the
numbers logged to MLflow are computed identically and are directly comparable
across Random Forest, GRU, and Transformer.

For a fall-detector the headline metric is **recall on the fall class** — a
missed fall is far worse than a false alarm — so it is surfaced explicitly
alongside accuracy / precision / F1 and the confusion matrix.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

from core import constants as C


def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
             y_prob: np.ndarray | None = None) -> dict:
    """Compute a standard metric bundle.

    ``y_prob`` (probability of the positive/fall class) is optional and only
    used for ROC-AUC. Returns a flat dict of floats / lists suitable for
    ``mlflow.log_metrics`` (after dropping the list-valued confusion matrix).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = accuracy_score(y_true, y_pred)

    # Per-class precision/recall/f1; index C.LABEL_FALL is the fall class.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[C.LABEL_NO_FALL, C.LABEL_FALL], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[C.LABEL_NO_FALL, C.LABEL_FALL])

    metrics = {
        "accuracy": float(acc),
        "fall_precision": float(precision[C.LABEL_FALL]),
        "fall_recall": float(recall[C.LABEL_FALL]),
        "fall_f1": float(f1[C.LABEL_FALL]),
        "no_fall_precision": float(precision[C.LABEL_NO_FALL]),
        "no_fall_recall": float(recall[C.LABEL_NO_FALL]),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": cm.tolist(),
    }

    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["roc_auc"] = float("nan")

    return metrics


def pretty_print(metrics: dict, title: str = "") -> None:
    """Human-readable dump for notebook / console output."""
    if title:
        print(f"\n=== {title} ===")
    print(f"  accuracy        : {metrics['accuracy']:.4f}")
    print(f"  fall recall     : {metrics['fall_recall']:.4f}   <-- key metric")
    print(f"  fall precision  : {metrics['fall_precision']:.4f}")
    print(f"  fall F1         : {metrics['fall_f1']:.4f}")
    print(f"  macro F1        : {metrics['macro_f1']:.4f}")
    if "roc_auc" in metrics:
        print(f"  ROC-AUC         : {metrics['roc_auc']:.4f}")
    cm = metrics["confusion_matrix"]
    print("  confusion matrix [rows=true, cols=pred] (no_fall, fall):")
    print(f"      {cm[0]}")
    print(f"      {cm[1]}")


def metrics_for_mlflow(metrics: dict) -> dict:
    """Strip non-scalar entries so the dict is safe for ``log_metrics``."""
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
