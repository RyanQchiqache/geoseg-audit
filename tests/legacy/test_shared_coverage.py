"""Regression tests for shared_coverage in models/eval_cross_domain.

The native validation dataset already yields masks in the model's *native
train* space (raw -> train applied exactly once during preprocessing).
``shared_coverage`` must therefore treat the masks as train IDs and only apply
the train -> shared mapping. Counting a second raw-ID conversion on top
(double-remap) collapses legitimate classes to ignore and reports 0.0 where
the split is fully covered.
"""

import numpy as np
import pytest

from aerial_seg_lab.data.mappings import FLAIR_12_TO_SHARED_AERIAL_3
from legacy.models.eval_cross_domain import shared_coverage


def _one(sample):
    # shared_coverage indexes the dataset and reads sample[1] as the mask.
    return [None, sample]


def test_flair_building_train_zero_is_fully_retained():
    # A single FLAIR building pixel, already encoded as train ID 0 (building).
    # FLAIR 0 maps to shared 0, so this pixel is retained -> coverage 1.0.
    dataset = [_one(np.array([[0]], dtype=np.int64))]

    assert shared_coverage(dataset, FLAIR_12_TO_SHARED_AERIAL_3) == 1.0


def test_unequal_masks_one_retained_three_excluded_ignores_invalid():
    # Unequal-sized masks. Mask A: one valid pixel retained (train 0 -> shared 0).
    # Mask B: three valid pixels excluded by the mapping (train 1, pervious
    # surface, has no shared entry -> shared 255), plus one ignored (255) that
    # must not enter the denominator.
    mask_a = np.array([[0]], dtype=np.int64)
    mask_b = np.array([[1, 1, 1, 255]], dtype=np.int64)
    dataset = [_one(mask_a), _one(mask_b)]

    # retained = 1, valid = 4 (3 in mask B; ignored excluded) -> 1/4.
    assert shared_coverage(dataset, FLAIR_12_TO_SHARED_AERIAL_3) == pytest.approx(1 / 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
