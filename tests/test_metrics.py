import numpy as np

from bical.metrics import evaluate_membership


def test_membership_metrics_separate_ordered_scores():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    result = evaluate_membership(labels, scores)
    assert result["roc_auc"] == 1.0
    assert result["accuracy"] == 1.0
