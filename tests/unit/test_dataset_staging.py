"""Tests for the dataset staging API (Milestone 3).

These tests exercise :func:`aerial_seg_lab.data.staging.stage_dataset` against
synthetic folder datasets and ZIP archives written under ``tmp_path``. They
verify the happy paths (directory source, valid ZIP, single enclosing root,
reuse of inspection and onboarding, deterministic reports, cleanup) and the
defensive paths (path traversal, absolute paths, symlinks, duplicate members,
archive-size / extracted-size / file-count limits, malformed archives,
unsupported types, refusing to stage into the repository or the source dir).

Only Pillow, NumPy, PyYAML and the standard library are used
(no torch/cv2/rasterio).
"""

from __future__ import annotations

import json
import os
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from aerial_seg_lab.data import (
    StagingError,
    StagingReport,
    UnsupportedArchiveError,
    cleanup_staging,
    stage_dataset,
    write_staging_report,
)

H, W = 4, 5


# ---------------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------------


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((H, W, 3), dtype=np.uint8), mode="RGB").save(path, format="PNG")


def _write_mask(path: Path, raw_ids: tuple[int, ...] = (1,)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = list(dict.fromkeys(raw_ids)) or [0]
    array = np.full((H, W), values[0], dtype=np.uint8)
    for index, value in enumerate(values[1:], start=1):
        array[index % H, index % W] = value
    Image.fromarray(array, mode="L").save(path, format="PNG")


def _build_dataset(root: Path, *, labeled: bool = True) -> Path:
    """A minimal folder dataset: train (labeled) + val (prediction-only)."""

    for split, mask in (("train", labeled), ("val", False)):
        for sample in ("a", "b"):
            _write_image(root / "images" / split / f"{sample}.png")
            if mask:
                _write_mask(root / "masks" / split / f"{sample}.png", (1, 2))
    return root


def _zip_of(root: Path, zip_path: Path, *, prefix: str = "") -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, prefix + path.relative_to(root).as_posix())
    return zip_path


@pytest.fixture()
def base() -> Path:
    """A dedicated staging base in the system temp dir (independent of test data)."""

    import shutil
    import tempfile

    path = Path(tempfile.mkdtemp(prefix="staging_base_"))
    yield path
    if path.exists():
        shutil.rmtree(path)


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    return _build_dataset(root)


def _zip_source(tmp_path: Path, dataset: Path) -> Path:
    return _zip_of(dataset, tmp_path / "dataset.zip")


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


class TestDirectorySource:
    def test_preserved_in_place(self, base: Path, dataset: Path) -> None:
        report = stage_dataset(dataset, staging_root=base)
        assert report.source_type == "directory"
        assert report.detected_dataset_root == dataset.as_posix()
        assert report.staging_path is None  # preserved, not copied
        assert report.ok
        assert report.errors == ()
        assert "directory source preserved in place" in " ".join(report.warnings)

    def test_inspection_reused(self, base: Path, dataset: Path) -> None:
        report = stage_dataset(dataset, staging_root=base)
        assert report.inspection_summary is not None
        assert set(report.inspection_summary["split_names"]) == {"train", "val"}
        train = report.inspection_summary["splits"][0]
        assert train["num_images"] == 2

    def test_copy_directory_creates_staging(self, base: Path, dataset: Path) -> None:
        report = stage_dataset(dataset, staging_root=base, copy_directory=True)
        assert report.staging_path is not None
        assert Path(report.staging_path).is_relative_to(base)
        assert (Path(report.staging_path) / "images" / "train").is_dir()
        # The original source is left untouched.
        assert (dataset / "images" / "train" / "a.png").exists()


class TestZipSource:
    def test_valid_zip_direct(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        zip_path = _zip_source(tmp_path, dataset)
        report = stage_dataset(zip_path, staging_root=base)
        assert report.source_type == "zip"
        assert report.ok
        assert report.errors == ()
        assert report.staging_path is not None
        assert Path(report.staging_path).is_relative_to(base)
        assert report.extracted_file_count == 6  # 2 images + 2 masks per split... (train x2, val x2 images + train x2 masks)
        assert (Path(report.detected_dataset_root) / "images" / "train").is_dir()

    def test_inspection_after_zip(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        zip_path = _zip_source(tmp_path, dataset)
        report = stage_dataset(zip_path, staging_root=base)
        assert report.inspection_summary is not None
        assert set(report.inspection_summary["split_names"]) == {"train", "val"}

    def test_single_enclosing_root_peeled(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        zip_path = _zip_of(dataset, tmp_path / "nested.zip", prefix="mydataset/")
        report = stage_dataset(zip_path, staging_root=base)
        assert report.ok
        # The single enclosing dir is peeled and becomes the dataset root.
        assert report.detected_dataset_root.endswith("mydataset")
        assert (Path(report.detected_dataset_root) / "images" / "train").is_dir()

    def test_multiple_top_level_dirs_not_peeled(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        # Two top-level dirs -> the staging root itself is the dataset root.
        zip_path = tmp_path / "multi.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            for path in sorted(dataset.rglob("*")):
                if path.is_file():
                    archive.write(path, "one/" + path.relative_to(dataset).as_posix())
                    archive.write(path, "two/" + path.relative_to(dataset).as_posix())
        report = stage_dataset(zip_path, staging_root=base)
        assert report.ok
        assert not report.detected_dataset_root.endswith(("one", "two"))


class TestOnboardingReuse:
    def test_onboard_writes_files(self, base: Path, dataset: Path) -> None:
        report = stage_dataset(dataset, staging_root=base, onboard=True)
        assert report.ok
        assert report.onboarding is not None
        assert report.onboarding["num_classes"] >= 1
        root = Path(report.detected_dataset_root)
        assert (root / "classes.yaml").exists()
        assert (root / "config.yaml").exists()

    def test_onboarding_failure_captured(self, base: Path, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "nomask", labeled=False)
        report = stage_dataset(root, staging_root=base, onboard=True)
        assert not report.ok  # staging itself is fine; onboarding failed
        assert any("onboarding failed" in err for err in report.errors)
        assert report.onboarding is not None
        assert report.onboarding["type"] == "OnboardingError"

    def test_existing_valid_classes_yaml_preserved(self, base: Path, dataset: Path) -> None:
        sentinel = "user-defined-class"
        classes = {
            "name": "user-defined",
            "classes": [{"train_id": 0, "raw_id": 1, "name": sentinel, "color": [255, 0, 0]}],
        }
        (dataset / "classes.yaml").write_text(yaml.safe_dump(classes), encoding="utf-8")
        report = stage_dataset(dataset, staging_root=base, onboard=True)
        assert report.ok
        loaded = yaml.safe_load((dataset / "classes.yaml").read_text(encoding="utf-8"))
        names = [c["name"] for c in loaded["classes"]]
        assert sentinel in names  # the user's valid file was not overwritten


# ---------------------------------------------------------------------------
# Security and limit paths
# ---------------------------------------------------------------------------


def _zip_with_entry(tmp_path: Path, arcname: str, data: str | bytes = b"x") -> Path:
    zip_path = tmp_path / "entry.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(arcname, data)
    return zip_path


class TestUnsafeArchivePaths:
    def test_path_traversal_rejected(self, base: Path, tmp_path: Path) -> None:
        zip_path = _zip_with_entry(tmp_path, "../evil.txt")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base)

    def test_absolute_path_rejected(self, base: Path, tmp_path: Path) -> None:
        zip_path = _zip_with_entry(tmp_path, "/abs.txt")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base)

    def test_windows_absolute_path_rejected(self, base: Path, tmp_path: Path) -> None:
        zip_path = _zip_with_entry(tmp_path, "C:/win.txt")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base)

    def test_duplicate_member_rejected(self, base: Path, tmp_path: Path) -> None:
        zip_path = tmp_path / "dup.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("x/a.txt", b"1")
            archive.writestr("x/a.txt", b"2")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base)

    def test_symlink_entry_rejected(self, base: Path, tmp_path: Path) -> None:
        info = zipfile.ZipInfo("link.txt")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zip_path = tmp_path / "symlink.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr(info, b"/etc/passwd")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base)

    def test_post_extraction_symlink_rejected(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        # A benign zip plus a symlink planted on disk would be caught by the
        # post-extraction scan; emulate by planting a symlink inside a staging dir
        # is not possible post-hoc, so assert the scan helper works directly.
        from aerial_seg_lab.data import staging as staging_module

        target = tmp_path / "target.txt"
        target.write_text("x", encoding="utf-8")
        link = tmp_path / "link"
        os.symlink(target, link)
        with pytest.raises(StagingError):
            staging_module._scan_for_symlinks(tmp_path)


class TestLimits:
    def test_archive_size_limit(self, base: Path, tmp_path: Path) -> None:
        zip_path = _zip_with_entry(tmp_path, "data.bin", b"0" * 3000)
        size = zip_path.stat().st_size
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base, max_archive_bytes=size - 1)

    def test_extracted_size_limit(self, base: Path, tmp_path: Path) -> None:
        zip_path = _zip_with_entry(tmp_path, "data.bin", b"0" * 4096)
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base, max_extracted_bytes=1024)

    def test_file_count_limit(self, base: Path, tmp_path: Path) -> None:
        zip_path = tmp_path / "many.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            for index in range(5):
                archive.writestr(f"f{index}.txt", b"x")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base, max_file_count=3)


class TestInvalidSources:
    def test_malformed_zip_rejected(self, base: Path, tmp_path: Path) -> None:
        zip_path = tmp_path / "bad.zip"
        zip_path.write_bytes(b"PK\x03\x04notreallyazip")
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=base)

    def test_unsupported_type_rejected(self, base: Path, tmp_path: Path) -> None:
        text = tmp_path / "notes.txt"
        text.write_text("hello", encoding="utf-8")
        with pytest.raises(UnsupportedArchiveError):
            stage_dataset(text, staging_root=base)

    def test_missing_source_raises(self, base: Path, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            stage_dataset(tmp_path / "does-not-exist", staging_root=base)

    def test_staging_root_inside_repo_refused(self, base: Path, tmp_path: Path, dataset: Path) -> None:
        zip_path = _zip_source(tmp_path, dataset)
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=Path("src"))

    def test_staging_root_inside_source_refused(
        self, base: Path, tmp_path: Path, dataset: Path
    ) -> None:
        # A staging base nested inside the user's own dataset directory is unsafe.
        inner = dataset / "staging_base"
        inner.mkdir(parents=True, exist_ok=True)
        zip_path = _zip_source(tmp_path, dataset)
        with pytest.raises(StagingError):
            stage_dataset(zip_path, staging_root=inner)


# ---------------------------------------------------------------------------
# Reports and cleanup
# ---------------------------------------------------------------------------


class TestReportsAndCleanup:
    def test_deterministic_report(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        zip_path = _zip_source(tmp_path, dataset)
        first = stage_dataset(zip_path, staging_root=base).to_dict()
        second = stage_dataset(zip_path, staging_root=base).to_dict()
        assert first == second

    def test_report_json_serializable(self, base: Path, dataset: Path) -> None:
        report = stage_dataset(dataset, staging_root=base)
        payload = report.to_dict()
        text = json.dumps(payload, sort_keys=True)
        assert json.loads(text) == payload
        assert payload["ok"] is True

    def test_write_staging_report(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        report = stage_dataset(dataset, staging_root=base)
        out = tmp_path / "out" / "report.json"
        written = write_staging_report(report, out)
        assert written == out
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["source_type"] == "directory"

    def test_cleanup_removes_staged_dir(self, base: Path, dataset: Path, tmp_path: Path) -> None:
        zip_path = _zip_source(tmp_path, dataset)
        report = stage_dataset(zip_path, staging_root=base)
        staging_dir = Path(report.staging_path)
        assert staging_dir.is_dir()
        assert cleanup_staging(staging_dir, staging_root=base) is True
        assert not staging_dir.exists()

    def test_cleanup_refuses_outside_base(self, base: Path, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep", encoding="utf-8")
        assert cleanup_staging(outside, staging_root=base) is False
        assert outside.exists()

    def test_cleanup_missing_path_returns_false(self, base: Path, tmp_path: Path) -> None:
        assert cleanup_staging(tmp_path / "never-existed", staging_root=base) is False


def test_exports_available() -> None:
    import aerial_seg_lab as lab
    import aerial_seg_lab.data as data

    for name in (
        "stage_dataset",
        "StagingReport",
        "StagingError",
        "cleanup_staging",
        "write_staging_report",
    ):
        assert hasattr(lab, name), name
        assert hasattr(data, name), name


def test_report_is_staging_report_instance(base: Path, dataset: Path) -> None:
    report = stage_dataset(dataset, staging_root=base)
    assert isinstance(report, StagingReport)
    assert report.schema_version == 1
