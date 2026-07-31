from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve


def evaluate_membership(labels: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape:
        raise ValueError("labels and scores must be one-dimensional arrays with equal length.")
    if np.unique(y).size != 2:
        raise ValueError("labels must contain both membership classes.")

    fpr, tpr, roc_thresholds = roc_curve(y, s)

    def tpr_at(limit: float) -> float:
        valid = tpr[fpr <= limit]
        return float(valid.max()) if valid.size else 0.0

    if threshold is None:
        index = int(np.argmax(tpr - fpr))
        threshold = float(roc_thresholds[index])
    predictions = (s >= threshold).astype(np.int64)
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "accuracy": float(accuracy_score(y, predictions)),
        "threshold": float(threshold),
        "tpr_at_1pct_fpr": tpr_at(0.01),
        "tpr_at_0_1pct_fpr": tpr_at(0.001),
    }
