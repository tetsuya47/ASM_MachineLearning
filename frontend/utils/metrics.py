"""Unified binary classification metrics calculator (single source of truth)."""

from __future__ import annotations

from typing import Any


def compute_binary_metrics(
    y_true: list[int],
    y_prob: list[float] | None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1 (binary pos=1), Confusion Matrix, and ROC/AUC.

    Confusion Matrix layout: [[TN, FP], [FN, TP]] where rows=actual (0,1), cols=predicted (0,1).
    ROC-AUC is computed strictly from (y_true, y_prob), never from the confusion matrix.
    """
    n = len(y_true)
    if n == 0 or y_prob is None or len(y_prob) != n:
        return {
            "sample_count": n,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "roc_auc": None,
            "confusion_matrix": None,
            "roc_curve": None,
        }

    y_pred = [1 if float(p) >= threshold else 0 for p in y_prob]
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    roc_curve, roc_auc = _compute_roc_auc(y_true, y_prob)

    return {
        "sample_count": n,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "roc_auc": roc_auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": roc_curve,
    }


def _compute_roc_auc(y_true: list[int], y_prob: list[float]) -> tuple[dict[str, Any] | None, float | None]:
    pos_total = sum(1 for y in y_true if y == 1)
    neg_total = sum(1 for y in y_true if y == 0)
    if pos_total == 0 or neg_total == 0:
        return None, None

    pairs = sorted(zip(y_prob, y_true), key=lambda x: x[0], reverse=True)
    fpr_list = [0.0]
    tpr_list = [0.0]
    tp = 0
    fp = 0
    prev_score = None

    for score, label in pairs:
        if prev_score is not None and score != prev_score:
            fpr_list.append(fp / neg_total)
            tpr_list.append(tp / pos_total)
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score

    fpr_list.append(fp / neg_total)
    tpr_list.append(tp / pos_total)

    auc = 0.0
    for i in range(1, len(fpr_list)):
        auc += (fpr_list[i] - fpr_list[i - 1]) * (tpr_list[i] + tpr_list[i - 1]) / 2.0

    return {"fpr": fpr_list, "tpr": tpr_list, "roc_auc": auc}, auc
