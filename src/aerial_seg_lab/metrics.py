"""Pure-numpy segmentation metrics.

These operate on confusion matrices / label arrays only, with no torch
dependency, so they can be unit-tested and reused by both the legacy torch
pipeline and the framework smoke test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def confusion_matrix(
    target: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """Count pixels of each true class predicted as each predicted class.

    ``cm[true, pred]`` increments by one for every valid (non-ignore) pixel.
    Shapes of ``target`` and ``prediction`` must match.
    """

    target = np.asarray(target)
    prediction = np.asarray(prediction)
    if target.shape != prediction.shape:
        raise ValueError(
            f"target and prediction shapes differ: {target.shape} vs {prediction.shape}"
        )
    if not 0 <= num_classes:
        raise ValueError("num_classes must be non-negative")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid = (target != ignore_index) & (prediction != ignore_index)
    valid &= (target >= 0) & (target < num_classes) & (prediction >= 0) & (prediction < num_classes)
    if not valid.any():
        return cm

    flat_true = target[valid].ravel()
    flat_pred = prediction[valid].ravel()
    counts = np.bincount(flat_true * num_classes + flat_pred, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def per_class_iou(
    target: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """Per-class Intersection-over-Union, with 0.0 for empty (absent) classes."""

    cm = confusion_matrix(target, prediction, num_classes, ignore_index)
    intersection = np.diag(cm)
    union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
    iou = np.zeros(num_classes, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    return iou


def mean_iou(
    target: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> float:
    """Macro mean IoU over classes present in the target (union > 0)."""

    cm = confusion_matrix(target, prediction, num_classes, ignore_index)
    intersection = np.diag(cm)
    union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
    present = union > 0
    if not present.any():
        return 0.0
    return float((intersection[present] / union[present]).mean())


@dataclass(frozen=True)
class SegmentationReport:
    """Aggregate of the core segmentation metrics for one evaluation run."""

    num_classes: int
    pixel_accuracy: float
    mean_iou: float
    per_class_iou: Mapping[int, float]


def segment_report(
    target: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> SegmentationReport:
    """Compute pixel accuracy, macro mIoU, and per-class IoU in one pass."""

    cm = confusion_matrix(target, prediction, num_classes, ignore_index)
    total_valid = int(cm.sum())
    pixel_accuracy = float(np.trace(cm) / total_valid) if total_valid else 0.0

    intersection = np.diag(cm)
    union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
    iou = np.zeros(num_classes, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    present = union > 0
    macro_miou = float(iou[present].mean()) if present.any() else 0.0
    per_class = {int(i): float(iou[i]) for i in range(num_classes)}

    return SegmentationReport(
        num_classes=num_classes,
        pixel_accuracy=pixel_accuracy,
        mean_iou=macro_miou,
        per_class_iou=per_class,
    )
