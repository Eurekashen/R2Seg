"""Pixel-wise segmentation metrics aligned with metrics_reference."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

EPSILON = 1e-6


def _as_bool(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)
    if arr.dtype == bool:
        return arr
    return arr.astype(bool)


def _as_float(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)


def _safe_div(numerator: float, denominator: float, empty_value: float = 0.0) -> float:
    if denominator == 0:
        return empty_value
    return float(numerator) / float(denominator)


def confusion_counts(pred: np.ndarray, gt: np.ndarray) -> Dict[str, int]:
    pred_bool = _as_bool(pred)
    gt_bool = _as_bool(gt)

    tp = int(np.logical_and(pred_bool, gt_bool).sum())
    tn = int(np.logical_and(np.logical_not(pred_bool), np.logical_not(gt_bool)).sum())
    fp = int(np.logical_and(pred_bool, np.logical_not(gt_bool)).sum())
    fn = int(np.logical_and(np.logical_not(pred_bool), gt_bool).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    counts = confusion_counts(pred, gt)
    numerator = 2 * counts["tp"]
    denominator = numerator + counts["fp"] + counts["fn"]
    empty = 1.0 if denominator == 0 else 0.0
    return _safe_div(numerator, denominator, empty_value=empty)


def soft_dice(pred: np.ndarray, gt: np.ndarray, epsilon: float = EPSILON) -> float:
    pred_float = _as_float(pred).flatten()
    gt_float = _as_float(gt).flatten()
    intersection = float(np.sum(pred_float * gt_float))
    union = float(np.sum(pred_float) + np.sum(gt_float))
    if union == 0:
        return 1.0
    return (2 * intersection + epsilon) / (union + epsilon)


def accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    counts = confusion_counts(pred, gt)
    total = counts["tp"] + counts["tn"] + counts["fp"] + counts["fn"]
    empty = 1.0 if total == 0 else 0.0
    return _safe_div(counts["tp"] + counts["tn"], total, empty_value=empty)


def f1_score(pred: np.ndarray, gt: np.ndarray) -> float:
    counts = confusion_counts(pred, gt)
    numerator = 2 * counts["tp"]
    denominator = numerator + counts["fp"] + counts["fn"]
    empty = 1.0 if denominator == 0 else 0.0
    return _safe_div(numerator, denominator, empty_value=empty)


def sensitivity(pred: np.ndarray, gt: np.ndarray) -> float:
    counts = confusion_counts(pred, gt)
    return _safe_div(counts["tp"], counts["tp"] + counts["fn"])


def specificity(pred: np.ndarray, gt: np.ndarray) -> float:
    counts = confusion_counts(pred, gt)
    return _safe_div(counts["tn"], counts["tn"] + counts["fp"])


def class_average_accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    counts = confusion_counts(pred, gt)
    positives = counts["tp"] + counts["fn"]
    negatives = counts["tn"] + counts["fp"]
    pos_acc = _safe_div(counts["tp"], positives, empty_value=1.0 if positives == 0 else 0.0)
    neg_acc = _safe_div(counts["tn"], negatives, empty_value=1.0 if negatives == 0 else 0.0)
    return 0.5 * (pos_acc + neg_acc)


def compute_all_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Return metrics aligned with metrics_reference."""
    pred_bool = _as_bool(pred)
    gt_bool = _as_bool(gt)

    metrics = {
        "accuracy": accuracy(pred_bool, gt_bool),
        "f1_score": f1_score(pred_bool, gt_bool),
        "sensitivity": sensitivity(pred_bool, gt_bool),
        "specificity": specificity(pred_bool, gt_bool),
        "dice": dice_score(pred_bool, gt_bool),
        "soft_dice": soft_dice(pred, gt),
        "ca": class_average_accuracy(pred_bool, gt_bool),
    }
    return metrics


def average_metrics(records: Iterable[Dict[str, float]]) -> Dict[str, float]:
    records = list(records)
    if not records:
        return {}
    keys = records[0].keys()
    means = {}
    for key in keys:
        means[key] = float(sum(record.get(key, 0.0) for record in records)) / len(records)
    return means


__all__ = [
    "confusion_counts",
    "dice_score",
    "soft_dice",
    "accuracy",
    "f1_score",
    "sensitivity",
    "specificity",
    "class_average_accuracy",
    "compute_all_metrics",
    "average_metrics",
]
