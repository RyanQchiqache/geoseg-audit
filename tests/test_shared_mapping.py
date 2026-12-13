import unittest

import numpy as np

from aerial_seg_lab.data.mappings import (
    FLAIR_12_TO_SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
)


class SharedMappingTests(unittest.TestCase):
    def test_flair_raw_and_train_paths_are_distinct_but_equivalent(self):
        raw = np.array([[1, 3, 6, 13]], dtype=np.uint8)
        train = np.array([[0, 2, 5, 255]], dtype=np.int64)
        expected = np.array([[0, 1, 2, 255]], dtype=np.int64)

        np.testing.assert_array_equal(
            FLAIR_12_TO_SHARED_AERIAL_3.remap_raw_mask(raw), expected
        )
        np.testing.assert_array_equal(
            FLAIR_12_TO_SHARED_AERIAL_3.remap_train_mask(train), expected
        )

    def test_skyscapes_raw_and_train_paths_are_distinct_but_equivalent(self):
        raw = np.array([[11, 2, 1, 12]], dtype=np.uint8)
        train = np.array([[10, 1, 0, 11]], dtype=np.int64)
        expected = np.array([[0, 1, 2, 255]], dtype=np.int64)

        np.testing.assert_array_equal(
            SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3.remap_raw_mask(raw), expected
        )
        np.testing.assert_array_equal(
            SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3.remap_train_mask(train), expected
        )

    def test_skyscapes_raw_nine_is_artificial_not_bare_soil(self):
        actual = SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3.remap_raw_mask(
            np.array([[9]], dtype=np.uint8)
        )
        np.testing.assert_array_equal(actual, np.array([[1]], dtype=np.int64))

    def test_unmapped_native_classes_are_ignored_and_coverage_is_reported(self):
        native_train = np.array([[0, 1, 2, 255]], dtype=np.int64)

        shared = FLAIR_12_TO_SHARED_AERIAL_3.remap_train_mask(native_train)

        np.testing.assert_array_equal(shared, np.array([[0, 255, 1, 255]], dtype=np.int64))
        self.assertAlmostEqual(FLAIR_12_TO_SHARED_AERIAL_3.coverage(native_train), 2 / 3)


if __name__ == "__main__":
    unittest.main()

