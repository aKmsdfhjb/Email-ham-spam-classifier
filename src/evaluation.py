"""Evaluation helpers shared by training, tests and reporting."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import POSITIVE_LABEL

__all__ = ["compute_metrics", "format_report"]


def compute_metrics(y_true, y_pred) -> Dict:
    """Compute the full metric suite used throughout the project.

    All values are plain Python floats/lists so they can be serialised to
    JSON without trouble.  ``binary_*`` metrics treat SPAM as the positive
    class — spam detection performance is what matters here.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = [0, 1]  # 0 = ham, 1 = spam

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "binary_metrics_positive_class": POSITIVE_LABEL,
        "precision_ham": float(report["0"]["precision"]),
        "recall_ham": float(report["0"]["recall"]),
        "f1_ham": float(report["0"]["f1-score"]),
        "precision_spam": float(report["1"]["precision"]),
        "recall_spam": float(report["1"]["recall"]),
        "f1_spam": float(report["1"]["f1-score"]),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "classification_report": report,
        "n_samples": int(len(y_true)),
    }


def format_report(name: str, metrics: Dict) -> str:
    """Pretty one-block summary for console output."""
    cm = metrics["confusion_matrix"]
    return (
        f"\n=== {name} ===\n"
        f"  accuracy : {metrics['accuracy']:.4f}\n"
        f"  precision: {metrics['precision']:.4f}  (spam class)\n"
        f"  recall   : {metrics['recall']:.4f}  (spam class)\n"
        f"  f1       : {metrics['f1']:.4f}  (spam class)\n"
        f"  f1 (macro): {metrics['f1_macro']:.4f}\n"
        f"  confusion matrix [[TN, FP], [FN, TP]]: {cm}\n"
    )
