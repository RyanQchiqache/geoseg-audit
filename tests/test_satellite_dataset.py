import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from datasets.satellite_data import SatelliteDataset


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


if __name__ == "__main__":
    unittest.main()

