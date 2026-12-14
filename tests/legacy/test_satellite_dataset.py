import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from legacy.datasets.satellite_data import (
    SPLIT_ROLE_LABELED,
    SPLIT_ROLE_PREDICTION,
    SatelliteDataset,
)


class SatelliteDatasetContractTests(unittest.TestCase):
    def test_rejects_empty_image_collection(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            SatelliteDataset([], [])

    def test_rejects_image_mask_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            SatelliteDataset([np.zeros((2, 2, 3))], [])

    def test_opencv_image_path_is_returned_as_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "sample.png"
            bgr_pixel = np.array([[[30, 20, 10]]], dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), bgr_pixel))
            dataset = SatelliteDataset([str(image_path)], masks=None, is_test=True)

            image = dataset[0]

            np.testing.assert_array_equal(
                image.numpy(),
                np.array([[[10 / 255]], [[20 / 255]], [[30 / 255]]], dtype=np.float32),
            )


class SplitRoleTests(unittest.TestCase):
    def _labeled(self) -> SatelliteDataset:
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        mask = np.zeros((2, 2), dtype=np.uint8)
        return SatelliteDataset([image], [mask])

    def test_labeled_split_declares_evaluation_role(self):
        dataset = self._labeled()

        self.assertTrue(dataset.has_labels)
        self.assertEqual(dataset.split_role, SPLIT_ROLE_LABELED)
        dataset.require_labels()  # must not raise

    def test_prediction_split_refuses_evaluation(self):
        dataset = SatelliteDataset([np.zeros((2, 2, 3), dtype=np.uint8)], masks=None)

        self.assertFalse(dataset.has_labels)
        self.assertEqual(dataset.split_role, SPLIT_ROLE_PREDICTION)
        with self.assertRaisesRegex(ValueError, "split_role"):
            dataset.require_labels()


if __name__ == "__main__":
    unittest.main()

