"""Classification and calibration metrics for multimodal industrial state evaluation."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over maximum predicted confidence."""
    if len(y_true) == 0:
        return 0.0
    conf = np.max(y_prob, axis=1)
    pred = np.argmax(y_prob, axis=1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / total) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 2,
    modality_weights: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute Acc, Macro-F1, Precision, Recall, AUROC, ECE, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "auroc": None,
            "ece": 0.0,
            "confusion_matrix": [],
        }

    y_pred = np.argmax(y_prob, axis=1)
    labels: List[int] = list(range(num_classes))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    ece = compute_ece(y_true, y_prob)

    auroc: Optional[float] = None
    unique_cls = np.unique(y_true)
    if len(unique_cls) >= 2:
        try:
            if num_classes == 2:
                auroc = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            auroc = None

    result: Dict[str, object] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "precision": prec,
        "recall": rec,
        "auroc": auroc,
        "ece": ece,
        "confusion_matrix": cm,
    }
    if modality_weights is not None and len(modality_weights) > 0:
        mw = np.asarray(modality_weights, dtype=np.float64)
        result["mean_modality_weights"] = [float(x) for x in mw.mean(axis=0)]
    return result
