"""Regression tests for run_shared_eval's handling of unmapped predictions.

An unmapped native prediction (one whose native train ID has no entry in the
shared mapping) previously produced label 255, which overflowed the 3x3 shared
confusion matrix and crashed .reshape(num_shared, num_shared). The correct
behaviour is to treat that pixel as a *false negative for its true (retained)
shared class*: it still counts in the denominator, drives the true class's IoU
to zero, and adds no false positives to any other shared class.
"""

import pytest
import torch

from legacy.models.run_domain_shift_cka import NUM_SHARED_CLASSES, run_shared_eval


class _FixedLogitsModel(torch.nn.Module):
    """Return a fixed logit tensor regardless of input (SMP-style output)."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self._logits = logits

    def forward(self, x):
        return self._logits


def test_one_pixel_unmapped_prediction_counts_as_false_negative():
    # One pixel, true shared class 0. The native prediction is FLAIR train-1,
    # which is unmapped, so it must land on shared 255 (unmapped).
    logits = torch.zeros(1, 12, 1, 1)
    logits[0, 1, 0, 0] = 10.0  # argmax -> native 1 (unmapped)
    model = _FixedLogitsModel(logits)
    # Ground truth is batched [B, H, W], as the real DataLoader yields it.
    dataloader = [(torch.zeros(1, 3, 1, 1), torch.tensor([[[0]]]))]

    result = run_shared_eval(
        model=model,
        dataloader_shared=dataloader,
        num_shared_classes=NUM_SHARED_CLASSES,
        device=torch.device("cpu"),
        source_domain="FLAIR",
    )

    # The pixel still counts: one lost pixel attributed to true class 0.
    assert result["lost_pixels_by_class"] == [1, 0, 0]
    # True class 0 was missed -> IoU exactly 0.0 (not dropped, not arbitrary).
    assert result["per_class_iou"][0] == 0.0
    # Macro mIoU over the single present class is 0.0.
    assert result["mIoU_macro"] == 0.0


def test_mixed_unmapped_pixels_do_not_distort_other_class_iou():
    # Pixel 0: true shared 0, predicted as native 0 (maps to shared 0) -> correct.
    # Pixel 1: true shared 1, predicted as native 1 (unmapped) -> lost for class 1.
    # Pixel 2: true shared 1, predicted as native 3 (unmapped) -> lost for class 1.
    # Pixel 3: ignored GT (255) -> contributes to neither the matrix nor the lost count.
    logits = torch.zeros(1, 12, 1, 4)
    logits[0, 0, 0, 0] = 10.0  # pixel 0 -> native 0 (maps to shared 0)
    logits[0, 1, 0, 1] = 10.0  # pixel 1 -> native 1 (unmapped -> lost)
    logits[0, 3, 0, 2] = 10.0  # pixel 2 -> native 3 (unmapped -> lost)
    logits[0, 0, 0, 3] = 10.0  # pixel 3 -> native 0, but GT is ignored
    model = _FixedLogitsModel(logits)
    dataloader = [(torch.zeros(1, 3, 1, 4), torch.tensor([[[0, 1, 1, 255]]]))]

    result = run_shared_eval(
        model=model,
        dataloader_shared=dataloader,
        num_shared_classes=NUM_SHARED_CLASSES,
        device=torch.device("cpu"),
        source_domain="FLAIR",
    )

    # Two lost pixels, both on true class 1; the ignored pixel is excluded.
    assert result["lost_pixels_by_class"] == [0, 2, 0]
    # Class 0 predicted correctly -> IoU 1.0, unaffected by class 1's lost pixels.
    assert result["per_class_iou"][0] == 1.0
    # Class 1 missed (two false negatives) -> IoU 0.0.
    assert result["per_class_iou"][1] == 0.0
    # Class 2 absent -> IoU is nan, and macro mIoU is the mean over present classes.
    assert result["per_class_iou"][2] != result["per_class_iou"][2]
    assert result["mIoU_macro"] == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
