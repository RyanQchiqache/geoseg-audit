"""Tests for the folder dataset adapter.

The adapter reads ``images/{train,val}`` / ``masks/{train,val}`` layouts and
pairs samples by *relative sample ID* (extension removed), supports nested
sub-directories, and validates missing images/masks, duplicate IDs, unmatched
pairs, dimension mismatches, and invalid mask values.

All fixtures are synthetic PNGs written to a ``tmp_path``. The tests exercise
validation and deterministic iteration only (no torch, no model loading), and
preserve the built-in FLAIR/SkyScapes ontologies (FLAIR_12 is used throughout,
whose raw IDs are 1-12 and ignore index is 255).
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.data import (
    FLAIR_12,
    FolderAdapter,
    FolderAdapterError,
    FolderReport,
    SplitReport,
    SPLIT_ROLE_LABELED,
    SPLIT_ROLE_PREDICTION,
    validate_folder,
)
from aerial_seg_lab.data.folder import FolderSample

H, W = 4, 5


def _rng_image() -> np.ndarray:
    """A deterministic RGB image (H x W x 3)."""

    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)


def _write_image(path, arr=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr if arr is not None else _rng_image(), mode="RGB").save(path, format="PNG")


def _write_mask(path, values) -> None:
    """Write a single-channel mask, preserving the array's own shape."""

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _write(root, split, image_id, image=None, mask=None, image_ext=".png", mask_ext=".png"):
    """Write a sample's image and optional mask under ``root`` for ``split``."""

    _write_image(root / "images" / split / f"{image_id}{image_ext}", image)
    if mask is not None:
        _write_mask(root / "masks" / split / f"{image_id}{mask_ext}", mask)


def _valid_masks():
    """Two valid FLAIR masks (raw IDs in 1-12 plus 255)."""

    m1 = np.zeros((H, W), dtype=np.uint8)
    m1[:2] = 1  # building (raw 1)
    m1[2:] = 2  # pervious (raw 2)
    m2 = np.full((H, W), 255, dtype=np.uint8)
    m2[0, :3] = 6  # coniferous (raw 6)
    return m1, m2


# ---------------------------------------------------------------------------
# Happy path: train+val, paired by ID, nested paths, deterministic iteration.
# ---------------------------------------------------------------------------
class TestHappyPath:
    def test_labeled_split_is_valid(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "train", "sub/b", mask=m2)  # nested
        _write(root, "val", "c", mask=m2)

        adapter = FolderAdapter(root, FLAIR_12)
        report = adapter.report()

        assert isinstance(report, FolderReport)
        assert report.ok
        assert report.error_count == 0
        assert report.sample_counts == {"train": 2, "val": 1, "test": 0}
        assert report.split("train").role == SPLIT_ROLE_LABELED
        assert report.split("train").num_images == 2
        assert report.split("train").num_masks == 2
        assert report.split("val").num_images == 1

    def test_samples_iterated_in_sorted_id_order(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "zeta", mask=m1)
        _write(root, "train", "alpha", mask=m2)
        _write(root, "train", "sub/mid", mask=m1)

        adapter = FolderAdapter(root, FLAIR_12, splits=["train"])
        samples = list(adapter)

        # "alpha" < "sub/mid" < "zeta" -- by relative ID, NOT file-write order.
        assert [s.sample_id for s in samples] == ["alpha", "sub/mid", "zeta"]

    def test_iteration_is_deterministic_across_calls(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "train", "b", mask=m2)
        adapter = FolderAdapter(root, FLAIR_12, splits=["train"])
        first = [(s.sample_id, s.image.tolist()) for s in adapter]
        second = [(s.sample_id, s.image.tolist()) for s in adapter]
        assert first == second

    def test_mask_pairing_by_id_not_sorted_order(self, tmp_path):
        """Each image must pair with the mask sharing its ID, not position."""

        root = tmp_path / "ds"
        m_a = np.full((H, W), 1, dtype=np.uint8)   # all building
        m_b = np.full((H, W), 9, dtype=np.uint8)   # all vineyard (raw 9)
        _write(root, "train", "a", mask=m_a)
        _write(root, "train", "b", mask=m_b)

        adapter = FolderAdapter(root, FLAIR_12, splits=["train"])
        by_id = {s.sample_id: s for s in adapter}

        assert (by_id["a"].mask == 1).all()
        assert (by_id["b"].mask == 9).all()

    def test_masks_are_decoded_as_single_channel(self, tmp_path):
        root = tmp_path / "ds"
        m = np.zeros((H, W), dtype=np.uint8)
        m[0, 0] = 1
        _write(root, "train", "a", mask=m)

        sample = next(iter(FolderAdapter(root, FLAIR_12, splits=["train"])))

        assert sample.image.shape == (H, W, 3)
        assert sample.image.dtype == np.uint8
        assert sample.mask.shape == (H, W)
        assert sample.mask.dtype.kind in "iul"  # integer mask
        assert sample.mask[0, 0] == 1

    def test_nested_relative_paths_pair_correctly(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "district_01/a", mask=m1)
        _write(root, "train", "district_01/b", mask=m2)
        _write(root, "train", "district_02/c", mask=m1)

        adapter = FolderAdapter(root, FLAIR_12, splits=["train"])
        ids = [s.sample_id for s in adapter]

        assert ids == ["district_01/a", "district_01/b", "district_02/c"]
        assert all(s.mask is not None for s in adapter)

    def test_ignore_index_is_preserved_in_mask(self, tmp_path):
        root = tmp_path / "ds"
        m = np.full((H, W), 255, dtype=np.uint8)
        m[:2] = 1
        _write(root, "train", "a", mask=m)

        sample = next(iter(FolderAdapter(root, FLAIR_12, splits=["train"])))

        assert (sample.mask[2:] == 255).all()
        assert (sample.mask[:2] == 1).all()

    def test_len_and_split_reports(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "val", "b", mask=m2)

        adapter = FolderAdapter(root, FLAIR_12, splits=["train", "val"])

        assert len(adapter) == 2
        assert isinstance(adapter.report().split("val"), SplitReport)
        assert adapter.report().split("train").sample_ids == ("a",)

    def test_custom_split_names_are_accepted(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "my_split", "x", mask=m1)

        adapter = FolderAdapter(root, FLAIR_12, splits=["train", "my_split"])
        report = adapter.report()

        assert report.sample_counts == {"train": 1, "my_split": 1}
        assert report.split("my_split").num_images == 1

    def test_validate_folder_convenience(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "val", "b", mask=m2)

        report = validate_folder(root, FLAIR_12)

        assert report.ok
        assert report.sample_counts == {"train": 1, "val": 1, "test": 0}


# ---------------------------------------------------------------------------
# Prediction-only splits (images without masks) are allowed for inference.
# ---------------------------------------------------------------------------
class TestPredictionOnly:
    def test_split_without_masks_is_prediction_role(self, tmp_path):
        root = tmp_path / "ds"
        _write(root, "train", "a", mask=np.full((H, W), 1, dtype=np.uint8))
        _write(root, "val", "img")  # no mask

        report = FolderAdapter(root, FLAIR_12, splits=["train", "val"]).report()

        assert report.split("train").role == SPLIT_ROLE_LABELED
        assert report.split("val").role == SPLIT_ROLE_PREDICTION
        assert report.split("val").num_masks == 0
        assert report.split("val").is_prediction_only
        assert report.ok  # prediction-only is a *valid* layout

    def test_prediction_only_sample_has_none_mask(self, tmp_path):
        root = tmp_path / "ds"
        _write(root, "val", "img")

        sample = next(iter(FolderAdapter(root, FLAIR_12, splits=["val"])))

        assert sample.mask is None
        assert sample.split == "val"
        assert sample.image.shape == (H, W, 3)

    def test_require_labels_rejects_prediction_split(self, tmp_path):
        root = tmp_path / "ds"
        _write(root, "val", "img")  # no mask

        adapter = FolderAdapter(root, FLAIR_12, splits=["val"])

        with pytest.raises(FolderAdapterError, match="cannot be used for evaluation"):
            adapter.require_labels("val")

    def test_require_labels_accepts_labeled_split(self, tmp_path):
        root = tmp_path / "ds"
        _write(root, "train", "a", mask=np.zeros((H, W), dtype=np.uint8))

        FolderAdapter(root, FLAIR_12, splits=["train"]).require_labels("train")  # no raise


# ---------------------------------------------------------------------------
# Validation: missing images/masks, duplicates, unmatched, dims, mask values.
# ---------------------------------------------------------------------------
class TestValidation:
    def test_missing_mask_for_image_is_reported(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "with_mask", mask=m1)
        _write(root, "train", "no_mask")  # image but no mask

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert not report.ok
        train = report.split("train")
        assert any("no_mask" in e for e in train.missing_masks)
        assert train.num_masks == 1
        assert train.num_images == 2

    def test_unmatched_mask_without_image_is_reported(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "paired", mask=m1)
        # Orphan mask (no image):
        _write_mask(root / "masks" / "train" / "orphan.png", m1)

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert not report.ok
        train = report.split("train")
        assert any("orphan" in e for e in train.unmatched)
        assert any("orphan" in e for e in train.missing_images)

    def test_duplicate_sample_ids_are_reported(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1, image_ext=".png")
        _write_image(root / "images" / "train" / "a.jpg", _rng_image())  # same ID, new ext

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert not report.ok
        assert any("duplicate" in e for e in report.split("train").duplicate_ids)

    def test_dimension_mismatch_is_reported(self, tmp_path):
        root = tmp_path / "ds"
        # Image is HxW; mask is a different size (H x W+1).
        _write_image(root / "images" / "train" / "a.png")
        bad_mask = np.zeros((H, W + 1), dtype=np.uint8)
        _write_mask(root / "masks" / "train" / "a.png", bad_mask)

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert not report.ok
        train = report.split("train")
        assert any("dimension mismatch" in e for e in train.shape_mismatches)

    def test_invalid_mask_value_is_reported(self, tmp_path):
        root = tmp_path / "ds"
        # 99 is not a FLAIR raw ID (raw IDs are 1-12) and not 255.
        bad = np.zeros((H, W), dtype=np.uint8)
        bad[0, 0] = 99
        _write(root, "train", "a", mask=bad)

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert not report.ok
        train = report.split("train")
        assert any("invalid mask" in e for e in train.invalid_masks)
        assert any("99" in e for e in train.invalid_masks)

    def test_mask_with_all_valid_raw_ids_and_ignore_is_ok(self, tmp_path):
        root = tmp_path / "ds"
        m = np.zeros((H, W), dtype=np.uint8)
        m[:, :2] = 1   # building (raw 1)
        m[:, 2:4] = 12  # plowed land (raw 12, the max FLAIR raw ID)
        m[:, 4] = 255  # ignore
        _write(root, "train", "a", mask=m)

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert report.ok
        assert report.split("train").invalid_masks == ()

    def test_validate_raises_when_invalid(self, tmp_path):
        root = tmp_path / "ds"
        # Create the masks dir (so the split is labeled) but leave it empty,
        # so "no_mask" is an image without a mask -> an error.
        (root / "masks" / "train").mkdir(parents=True)
        _write(root, "train", "no_mask")

        with pytest.raises(FolderAdapterError, match="invalid"):
            validate_folder(root, FLAIR_12)

    def test_validate_returns_report_when_ok(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1)

        report = validate_folder(root, FLAIR_12)

        assert report.ok
        assert report.split("train").ok

    def test_all_errors_collected_not_first_only(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "ok", mask=m1)
        _write(root, "train", "no_mask")          # missing mask
        _write_mask(root / "masks" / "train" / "orphan.png", m1)  # unmatched
        _write_image(root / "images" / "train" / "bad.jpg", _rng_image())
        _write_image(root / "images" / "train" / "bad.png", _rng_image())  # duplicate

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        train = report.split("train")
        assert len(train.errors) >= 3  # missing + unmatched + duplicate
        assert report.split("train").missing_masks
        assert report.split("train").unmatched
        assert report.split("train").duplicate_ids

    def test_missing_masks_and_images_are_distinct(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "has_mask", mask=m1)
        _write(root, "train", "missing_mask")           # -> missing_masks
        _write_mask(root / "masks" / "train" / "orphan.png", m1)  # -> missing_images

        train = FolderAdapter(root, FLAIR_12, splits=["train"]).report().split("train")

        assert any("missing_mask" in e for e in train.missing_masks)
        assert any("orphan" in e for e in train.missing_images)
        assert set(train.unmatched) == set(train.missing_masks) | set(train.missing_images)

    def test_non_image_files_are_ignored(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1)
        (root / "images" / "train").mkdir(parents=True, exist_ok=True)
        (root / "images" / "train" / "notes.txt").write_text("not an image", encoding="utf-8")

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert report.ok
        assert report.split("train").num_images == 1

    def test_empty_split_is_allowed_and_empty(self, tmp_path):
        # Only create the split dirs; no samples. This is a valid (empty) layout.
        (tmp_path / "ds" / "images" / "train").mkdir(parents=True)
        (tmp_path / "ds" / "masks" / "train").mkdir(parents=True)

        report = FolderAdapter(tmp_path / "ds", FLAIR_12, splits=["train"]).report()

        assert report.ok
        assert report.split("train").num_images == 0
        assert report.split("train").num_masks == 0


# ---------------------------------------------------------------------------
# Report / sample object behaviour.
# ---------------------------------------------------------------------------
class TestReportAPI:
    def test_split_lookup_is_case_insensitive(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1)

        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        assert report.split("TRAIN").is_labeled
        assert report.split(" train ").is_labeled

    def test_unknown_split_lookup_raises(self, tmp_path):
        root = tmp_path / "ds"
        report = FolderAdapter(root, FLAIR_12, splits=["train"]).report()

        with pytest.raises(KeyError, match="Unknown split"):
            report.split("does_not_exist")

    def test_summary_contains_split_and_counts(self, tmp_path):
        root = tmp_path / "ds"
        m1, m2 = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "val", "b", mask=m2)

        text = FolderAdapter(root, FLAIR_12, splits=["train", "val"]).report().summary()

        assert "train" in text
        assert "val" in text
        assert "1 image(s)" in text
        assert "0 error(s)" in text

    def test_folder_sample_fields(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1)

        sample = next(iter(FolderAdapter(root, FLAIR_12, splits=["train"])))

        assert isinstance(sample, FolderSample)
        assert sample.split == "train"
        assert sample.sample_id == "a"
        assert sample.shape == (H, W, 3)
        assert sample.mask is not None

    def test_split_report_role_properties(self, tmp_path):
        root = tmp_path / "ds"
        m1, _ = _valid_masks()
        _write(root, "train", "a", mask=m1)
        _write(root, "val", "b")  # prediction-only

        report = FolderAdapter(root, FLAIR_12, splits=["train", "val"]).report()

        assert report.split("train").is_labeled
        assert not report.split("train").is_prediction_only
        assert report.split("val").is_prediction_only
        assert not report.split("val").is_labeled
        assert report.split("val").num_labeled == 0
        assert report.split("train").num_labeled == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
