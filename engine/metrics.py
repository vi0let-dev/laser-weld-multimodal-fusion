"""Classification, probability calibration, threshold search, and temporal smoothing metrics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with optional temperature scaling."""
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    arr = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(arr)
    denom = np.maximum(np.sum(exp, axis=-1, keepdims=True), 1e-12)
    return exp / denom


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    t_min: float = 0.25,
    t_max: float = 5.0,
) -> float:
    """Fit scalar temperature ``T`` minimizing validation NLL via coarse-to-fine grid search."""
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    if len(y_true) == 0 or logits.ndim != 2 or logits.shape[0] != len(y_true):
        return 1.0

    def _nll(temp: float) -> float:
        probs = softmax_numpy(logits, temperature=temp)
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    coarse = np.logspace(np.log10(t_min), np.log10(t_max), 96)
    best_t = float(min(coarse, key=_nll))

    lo = max(t_min, best_t * 0.75)
    hi = min(t_max, best_t * 1.25)
    fine = np.linspace(lo, hi, 41)
    best_t = float(min(fine, key=_nll))
    return best_t


def find_optimal_binary_threshold(
    y_true: np.ndarray,
    p_pos: np.ndarray,
    t_min: float = 0.15,
    t_max: float = 0.85,
    step: float = 0.01,
) -> Tuple[float, float]:
    """Search validation binary threshold maximizing Macro-F1 (tie-break closest to 0.5)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    p_pos = np.asarray(p_pos, dtype=np.float64)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5, 0.0

    thresholds = np.arange(float(t_min), float(t_max) + 1e-9, float(step))
    best_thr = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        y_pred = (p_pos >= thr).astype(np.int64)
        score = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))
        if (score > best_f1 + 1e-12) or (
            abs(score - best_f1) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)
        ):
            best_f1 = score
            best_thr = float(round(float(thr), 4))
    return best_thr, best_f1


def apply_temporal_smoothing(probs: np.ndarray, window: int = 3) -> np.ndarray:
    """Apply edge-padded rolling median smoothing over time axis ``0`` and re-normalize."""
    arr = np.asarray(probs, dtype=np.float64)
    w = int(window)
    if arr.ndim != 2 or w < 3 or arr.shape[0] < w:
        return arr.copy()
    if w % 2 == 0:
        w += 1
    half = w // 2
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        out[i] = np.median(padded[i : i + w], axis=0)
    row_sums = np.sum(out, axis=1, keepdims=True)
    valid = row_sums[:, 0] > 1e-12
    out[valid] = out[valid] / row_sums[valid]
    return out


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
    decision_threshold: Optional[float] = None,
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

    if num_classes == 2 and decision_threshold is not None:
        y_pred = (y_prob[:, 1] >= float(decision_threshold)).astype(np.int64)
    else:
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
    if decision_threshold is not None and num_classes == 2:
        result["decision_threshold"] = float(decision_threshold)
    if modality_weights is not None and len(modality_weights) > 0:
        mw = np.asarray(modality_weights, dtype=np.float64)
        result["mean_modality_weights"] = [float(x) for x in mw.mean(axis=0)]
    return result
