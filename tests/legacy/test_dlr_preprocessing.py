import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from legacy.preprocessing.dlr_preprocessing import _paired_image_mask_paths, load_folder


class DlrFilePairingTests(unittest.TestCase):
    def _write_image(self, path: Path) -> None:
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(path), image))

    def _write_mask(self, path: Path) -> None:
        mask = np.ones((2, 2), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(path), mask))

    def test_pairs_by_identifier_in_deterministic_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            for sample_id in ("scene-b", "scene-a"):
                self._write_image(images / f"{sample_id}.jpg")
                self._write_mask(masks / f"{sample_id}.png")

            pairs = _paired_image_mask_paths(images, masks)

            self.assertEqual([Path(image).stem for image, _ in pairs], ["scene-a", "scene-b"])
            self.assertEqual([Path(mask).stem for _, mask in pairs], ["scene-a", "scene-b"])

    def test_rejects_missing_mask_instead_of_truncating_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            self._write_image(images / "present.jpg")
            self._write_image(images / "missing.jpg")
            self._write_mask(masks / "present.png")

            with self.assertRaisesRegex(ValueError, "Missing masks"):
                _paired_image_mask_paths(images, masks)

    def test_unlabeled_images_are_loaded_as_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            images = Path(directory) / "images"
            images.mkdir()
            bgr_pixel = np.array([[[30, 20, 10]]], dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(images / "scene.png"), bgr_pixel))

            loaded = load_folder(images, mask_dir=None, patchify_enabled=False)

            np.testing.assert_array_equal(loaded[0], np.array([[[10, 20, 30]]], dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()

