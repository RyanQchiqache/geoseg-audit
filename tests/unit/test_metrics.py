"""Hand-computed tests for the pure-numpy segmentation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_seg_lab.metrics import (
    confusion_matrix,
    mean_iou,
    per_class_iou,
    segment_report,
)


def test_confusion_matrix_counts_per_class() -> None:
    target = np.array([[0, 1], [1, 2]])
    prediction = np.array([[0, 1], [2, 2]])
    cm = confusion_matrix(target, prediction, num_classes=3)
    # cm[true, pred]: (0->0)=1, (1->1)=1, (1->2)=1, (2->2)=1
    assert cm.tolist() == [
        [1, 0, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]


def test_confusion_matrix_ignores_ignore_index() -> None:
    target = np.array([[0, 255], [1, 255]])
    prediction = np.array([[1, 255], [1, 255]])
    cm = confusion_matrix(target, prediction, num_classes=2, ignore_index=255)
    # valid pixels only: (0->1) and (1->1); ignore-index cells excluded
    assert cm.tolist() == [[0, 1], [0, 1]]


def test_per_class_iou_and_mean_iou() -> None:
    target = np.array([0, 0, 1, 1])
    prediction = np.array([0, 0, 0, 1])
    # class 0: TP=2, FN=0, FP=2 -> IoU=2/(2+2)=2/3 ; class 1: TP=1, FN=1, FP=0 -> 1/2
    iou = per_class_iou(target, prediction, num_classes=2)
    assert iou[0] == pytest.approx(2 / 3)
    assert iou[1] == pytest.approx(0.5)
    assert mean_iou(target, prediction, num_classes=2) == pytest.approx((2 / 3 + 0.5) / 2)


def test_absent_class_iou_is_zero_and_excluded_from_mean() -> None:
    target = np.array([[0, 0], [0, 0]])
    prediction = np.array([[0, 0], [0, 0]])
    iou = per_class_iou(target, prediction, num_classes=2)
    assert iou.tolist() == [1.0, 0.0]
    # macro mIoU only over present classes -> 1.0
    assert mean_iou(target, prediction, num_classes=2) == pytest.approx(1.0)


def test_pixel_accuracy_and_report_shape() -> None:
    target = np.array([[0, 1], [1, 1]])
    prediction = np.array([[0, 1], [0, 1]])  # 3/4 correct
    report = segment_report(target, prediction, num_classes=2)
    assert report.pixel_accuracy == pytest.approx(0.75)
    assert report.num_classes == 2
    assert set(report.per_class_iou) == {0, 1}


def test_mismatched_shapes_raise() -> None:
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2), dtype=np.int64), np.zeros((3, 3), dtype=np.int64), num_classes=2)
