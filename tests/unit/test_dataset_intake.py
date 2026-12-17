"""Tests for the dataset intake / inspection API (Milestone 1).

These tests exercise :func:`aerial_seg_lab.data.intake.inspect_dataset` against
synthetic folder datasets written to ``tmp_path``. They verify:

* a valid ``train``/``val``/``test`` dataset is inspected correctly;
* an optional ``test`` split (absent) is simply not reported;
* a prediction-only split (images without a masks dir) is preserved;
* missing image/mask pairs, unmatched files, and duplicate IDs are detected;
* dimension mismatches between image and mask are detected;
* image channels, formats, and dimensions are discovered;
* unique raw mask IDs are reported for labeled splits only;
* the report is deterministic and JSON-serializable.

All fixtures are synthetic PNG/JPEG images and single-channel masks. Only
Pillow and NumPy are used (no torch/cv2/rasterio), and the inspector is
ontology-free: it discovers raw IDs but never validates or names them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.data import (
    DatasetInspectionReport,
    SplitInspection,
    inspect_dataset,
    write_inspection_report,
)
from aerial_seg_lab.data.intake import INTAKE_SCHEMA_VERSION

H, W = 4, 5


def _write_image(
    path: Path,
    *,
    h: int = H,
    w: int = W,
    fmt: str = "PNG",
    mode: str = "RGB",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "RGB":
        array = np.zeros((h, w, 3), dtype=np.uint8)
    elif mode == "RGBA":
        array = np.zeros((h, w, 4), dtype=np.uint8)
    elif mode in ("L", "I", "F"):
        array = np.zeros((h, w), dtype=np.uint8)
    elif mode == "P":
        # Palette (indexed) image: build a small L image and quantise to P.
        palette = Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L").convert("P")
        palette.save(path, format=fmt.upper())
        return
    else:
        raise ValueError(f"unsupported test mode {mode}")
    Image.fromarray(array, mode=mode).save(path, format=fmt.upper())


def _write_mask(
    path: Path,
    *,
    h: int = H,
    w: int = W,
    raw_ids: tuple[int, ...] = (1, 2, 255),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fill with the first id (background) so the set of values present in the
    # mask is *exactly* the requested raw ids -- no stray 0 background pixels.
    values = list(dict.fromkeys(raw_ids)) or [0]
    array = np.full((h, w), values[0], dtype=np.uint8)
    for index, value in enumerate(values[1:], start=1):
        array[index % h, index % w] = value
    Image.fromarray(array, mode="L").save(path, format="PNG")


def _write_sample(
    root: Path,
    split: str,
    sample_id: str,
    *,
    image: bool = True,
    mask: bool = False,
    image_ext: str = ".png",
    mask_ext: str = ".png",
    image_fmt: str = "PNG",
    image_mode: str = "RGB",
    mask_h: int = H,
    mask_w: int = W,
    raw_ids: tuple[int, ...] = (1, 2, 255),
) -> None:
    """Write one sample's image and optional mask under ``root`` for ``split``."""

    if image:
        _write_image(
            root / "images" / split / f"{sample_id}{image_ext}",
            fmt=image_fmt,
            mode=image_mode,
        )
    if mask:
        _write_mask(
            root / "masks" / split / f"{sample_id}{mask_ext}",
            h=mask_h,
            w=mask_w,
            raw_ids=raw_ids,
        )


class TestValidDataset:
    def test_train_val_test_all_labeled(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "train", "sub/b", mask=True)  # nested
        _write_sample(root, "val", "c", mask=True)
        _write_sample(root, "test", "d", mask=True)

        report = inspect_dataset(root)

        assert isinstance(report, DatasetInspectionReport)
        assert report.split_names == ("test", "train", "val")  # sorted
        assert report.ok is True
        for name in ("train", "val", "test"):
            split = report.split(name)
            assert split.exists is True
            assert split.role == "labeled"
            assert split.is_labeled is True
            assert split.is_prediction_only is False
            assert split.ok is True

    def test_test_split_is_optional(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "val", "b", mask=True)
        # no test split

        report = inspect_dataset(root)

        assert report.split_names == ("train", "val")
        assert "test" not in report.split_names
        with pytest.raises(KeyError):
            report.split("test")


class TestPredictionOnly:
    def test_split_without_masks_dir_is_prediction_only(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "val", "b")  # images only

        val = inspect_dataset(root).split("val")

        assert val.exists is True
        assert val.role == "prediction"
        assert val.is_prediction_only is True
        assert val.num_images == 1
        assert val.num_masks == 0
        assert val.raw_mask_ids == ()
        # Prediction splits have no expected masks, so nothing is "missing".
        assert val.missing_images == ()
        assert val.missing_masks == ()
        assert val.ok is True

    def test_prediction_split_images_still_reported(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "val", "b")

        val = inspect_dataset(root).split("val")

        assert val.num_images == 1
        assert "PNG" in val.image_formats
        assert (H, W) in val.image_dimensions


class TestMissingPairs:
    def test_image_without_mask_in_labeled_split(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "train", "b")  # image, no mask

        train = inspect_dataset(root).split("train")

        assert train.role == "labeled"
        assert "b" in train.missing_masks
        assert "b" in [item["id"] for item in train.unmatched_files if item["type"] == "image"]
        assert train.ok is False

    def test_mask_without_image_in_labeled_split(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "train", "c", image=False, mask=True)  # mask, no image

        train = inspect_dataset(root).split("train")

        assert "c" in train.missing_images
        assert "c" in [item["id"] for item in train.unmatched_files if item["type"] == "mask"]
        assert train.ok is False


class TestDuplicates:
    def test_duplicate_image_id_is_detected(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", image=True, mask=False)
        # same sample id, different extension
        _write_sample(root, "train", "a", image=True, mask=False, image_ext=".jpg")
        _write_sample(root, "train", "a", mask=True)

        train = inspect_dataset(root).split("train")

        assert "a" in train.duplicate_ids
        assert train.ok is False


class TestDimensionMismatch:
    def test_mask_image_dimension_mismatch(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        # mask is larger than the image
        _write_sample(root, "train", "b", mask=True, mask_h=8, mask_w=10)

        train = inspect_dataset(root).split("train")

        assert "b" in train.dimension_mismatches
        assert "a" not in train.dimension_mismatches
        assert train.ok is False


class TestImageProperties:
    def test_channels_and_formats_discovered(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, image_fmt="PNG")
        _write_sample(root, "train", "b", mask=True, image_fmt="JPEG")

        train = inspect_dataset(root).split("train")

        assert train.image_channels == (3,)
        assert "JPEG" in train.image_formats
        assert "PNG" in train.image_formats

    def test_unique_dimensions_reported(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)  # 4x5
        # image only, different size (no mask so it is not a dim mismatch)
        _write_image(root / "images" / "train" / "b.png", h=6, w=7)

        train = inspect_dataset(root).split("train")

        assert (H, W) in train.image_dimensions
        assert (6, 7) in train.image_dimensions


class TestChannelDetection:
    """Channel counts must reflect the *original* image mode, not RGB-converted."""

    def test_grayscale_image_is_one_channel(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, image_mode="L")

        train = inspect_dataset(root).split("train")

        assert train.image_channels == (1,)

    def test_rgb_image_is_three_channels(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, image_mode="RGB")

        train = inspect_dataset(root).split("train")

        assert train.image_channels == (3,)

    def test_rgba_image_is_four_channels(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, image_mode="RGBA")

        train = inspect_dataset(root).split("train")

        assert train.image_channels == (4,)

    def test_palette_image_is_one_indexed_channel(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, image_mode="P")

        train = inspect_dataset(root).split("train")

        # Palette (P) images are common in segmentation datasets and count as
        # one indexed channel.
        assert train.image_channels == (1,)
        assert train.image_modes == ("P",)

    def test_original_mode_preserved_in_report(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, image_mode="RGB")
        _write_sample(root, "train", "b", mask=True, image_mode="RGBA")

        train = inspect_dataset(root).split("train")

        # Modes are sorted lexicographically: "RGB" < "RGBA".
        assert train.image_modes == ("RGB", "RGBA")
        # Mixed-channel split is allowed; each image keeps its own channel count.
        assert train.image_channels == (3, 4)

    def test_unsupported_mode_is_rejected(self, tmp_path):
        root = tmp_path / "ds"
        path = root / "images" / "train" / "la.png"
        path.parent.mkdir(parents=True)
        # LA (grayscale + alpha) is not in the supported channel map.
        Image.new("LA", (W, H), (128, 255)).save(path, format="PNG")

        with pytest.raises(ValueError, match="Unsupported image mode"):
            inspect_dataset(root)


class TestRawMaskIds:
    def test_unique_raw_ids_for_labeled_split(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, raw_ids=(1, 2, 255))
        _write_sample(root, "train", "b", mask=True, raw_ids=(3, 4, 255))

        train = inspect_dataset(root).split("train")

        assert train.raw_mask_ids == (1, 2, 3, 4, 255)

    def test_no_raw_ids_for_prediction_split(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "val", "a")

        assert inspect_dataset(root).split("val").raw_mask_ids == ()


class TestExplicitSplits:
    def test_requested_absent_split_is_reported_as_not_existing(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)

        report = inspect_dataset(root, splits=("train", "test"))

        assert report.split_names == ("train", "test")
        assert report.split("test").exists is False
        assert report.split("test").ok is False
        assert report.ok is False


class TestErrors:
    def test_missing_root_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            inspect_dataset(tmp_path / "does-not-exist")

    def test_root_must_be_a_directory(self, tmp_path):
        file = tmp_path / "afile.txt"
        file.write_text("not a dir")
        with pytest.raises(NotADirectoryError):
            inspect_dataset(file)


class TestSerialization:
    def test_to_dict_is_json_serializable(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "val", "b")

        payload = inspect_dataset(root).to_dict()
        text = json.dumps(payload, sort_keys=True)  # must not raise
        assert json.loads(text) == payload

    def test_report_fields_present(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True, raw_ids=(1, 255))

        payload = inspect_dataset(root).to_dict()

        assert payload["schema_version"] == INTAKE_SCHEMA_VERSION
        assert payload["ok"] is True
        assert payload["split_names"] == ["train"]
        train = payload["splits"][0]
        for key in (
            "name",
            "exists",
            "role",
            "labeled",
            "prediction_only",
            "num_images",
            "num_masks",
            "matched_pairs",
            "missing_images",
            "missing_masks",
            "unmatched_files",
            "duplicate_ids",
            "dimension_mismatches",
            "image_channels",
            "image_formats",
            "image_modes",
            "image_dimensions",
            "raw_mask_ids",
        ):
            assert key in train

    def test_write_inspection_report_round_trips(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)

        out = write_inspection_report(inspect_dataset(root), root / "report.json")
        assert out.is_file()
        assert json.loads(out.read_text(encoding="utf-8")) == inspect_dataset(root).to_dict()


class TestDeterminism:
    def test_inspection_is_deterministic(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "a", mask=True)
        _write_sample(root, "train", "b", mask=True, raw_ids=(5, 255))
        _write_sample(root, "val", "c")

        first = json.dumps(inspect_dataset(root).to_dict(), sort_keys=True)
        second = json.dumps(inspect_dataset(root).to_dict(), sort_keys=True)
        assert first == second

    def test_split_ids_and_raw_ids_are_sorted(self, tmp_path):
        root = tmp_path / "ds"
        _write_sample(root, "train", "z", mask=True, raw_ids=(9, 1, 255))
        _write_sample(root, "train", "a", mask=True, raw_ids=(3, 255))

        train = inspect_dataset(root).split("train")

        assert train.matched_pairs == ("a", "z")
        assert train.raw_mask_ids == (1, 3, 9, 255)
