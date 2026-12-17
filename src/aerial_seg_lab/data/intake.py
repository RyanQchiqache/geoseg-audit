"""Dataset intake: deterministic, ontology-free inspection of a folder dataset.

This is *Milestone 1* of the dataset-onboarding workflow (see
``docs/DATASET_ONBOARDING_TILING_ROADMAP.md``). It inspects an existing folder
dataset laid out as::

    <root>/images/{train,val,test}   # one image per sample
    <root>/masks/{train,val,test}    # one mask per sample (optional per split)

and produces a deterministic, JSON-serializable inspection report. The split
``test`` (and any custom split name) is optional; a split with images but no
masks is *prediction-only* and is preserved, not rejected.

The inspector is deliberately **ontology-free**: it *discovers* the raw mask
IDs present in labeled samples but never validates them against an ontology,
never invents semantic class names, and never generates ``classes.yaml`` or
``config.yaml``. It uses Pillow and NumPy only (no torch/cv2/rasterio) and
reuses the folder adapter's pairing and file-classification helpers so its
sample-ID convention is identical to ``FolderAdapter``.

Determinism: split names, sample IDs, formats, dimensions, and raw IDs are all
sorted, and the report contains no timestamps or machine-specific values, so
two inspections of the same dataset produce identical reports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

# Reuse the folder adapter's pairing/file-classification conventions so the
# relative sample-ID scheme and image/mask extensions match ``FolderAdapter``
# exactly (same pattern as ``data/leakage_audit.py``).
from aerial_seg_lab.data.folder import (
    _KNOWN_SPLITS,
    _is_image,
    _is_mask,
    _relative_sample_id,
)

#: Version of the inspection-report schema (for forward compatibility).
INTAKE_SCHEMA_VERSION = 1

# Channel counts per supported Pillow image mode, derived from the *original*
# image mode (NOT ``convert("RGB")``, which would collapse grayscale to 3 and
# RGBA to 3 bands). ``P`` is an indexed (palette) mode -- common in
# segmentation datasets -- and counts as a single indexed channel. Any mode not
# listed here is rejected with a clear error rather than silently mis-reported.
_MODE_CHANNELS = {
    "1": 1,
    "L": 1,
    "I": 1,
    "F": 1,
    "P": 1,
    "RGB": 3,
    "RGBA": 4,
    "RGBX": 4,
    "CMYK": 4,
}


def _scan_dir(directory: Path, predicate) -> dict[str, Path]:
    """Map relative sample ID -> first file path for files matching ``predicate``."""

    found: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not predicate(path):
            continue
        found.setdefault(_relative_sample_id(path, directory), path)
    return found


def _detect_duplicates(directory: Path, predicate) -> list[str]:
    """Relative sample IDs that have more than one matching file in ``directory``."""

    counts: dict[str, int] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not predicate(path):
            continue
        key = _relative_sample_id(path, directory)
        counts[key] = counts.get(key, 0) + 1
    return sorted(key for key, count in counts.items() if count > 1)


def _image_properties(path: Path) -> tuple[int, int, int, str, str]:
    """Return ``(height, width, num_channels, format, mode)`` without full decoding."""

    with Image.open(path) as image:
        width, height = image.size
        fmt = (image.format or "").upper()
        mode = image.mode
    if mode not in _MODE_CHANNELS:
        raise ValueError(
            f"Unsupported image mode {mode!r} for {path}; "
            f"expected one of {sorted(_MODE_CHANNELS)}"
        )
    channels = _MODE_CHANNELS[mode]
    return height, width, channels, fmt, mode


def _mask_raw_ids(path: Path) -> set[int]:
    """The set of unique raw integer IDs present in one mask."""

    with Image.open(path) as image:
        gray = image.convert("L")
        arr = np.asarray(gray, dtype=np.int64)
    return set(int(value) for value in np.unique(arr))


def _mask_shape(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
    return height, width


def _split_inspection(
    split: str,
    images_dir: Path,
    masks_dir: Path | None,
) -> "SplitInspection":
    images_dir_ok = images_dir.is_dir()
    image_files = _scan_dir(images_dir, _is_image) if images_dir_ok else {}
    has_masks_dir = masks_dir is not None and masks_dir.is_dir()
    mask_files = _scan_dir(masks_dir, _is_mask) if has_masks_dir else {}

    # A split is *labeled* iff ``masks/<split>/`` exists (the folder adapter's
    # convention); otherwise it is prediction-only and has no expected masks.
    labeled = has_masks_dir
    role = "labeled" if labeled else "prediction"

    image_ids = set(image_files)
    mask_ids = set(mask_files)
    matched = image_ids & mask_ids

    # Image properties are reported for *every* image in the split (a prediction
    # split has no masks but still has images whose format/size matter for
    # tiling), so they are accumulated across all image files.
    image_size: dict[str, tuple[int, int]] = {}
    channels: set[int] = set()
    formats: set[str] = set()
    modes: set[str] = set()
    for sample_id in sorted(image_ids):
        ih, iw, ch, fmt, mode = _image_properties(image_files[sample_id])
        image_size[sample_id] = (ih, iw)
        channels.add(ch)
        if fmt:
            formats.add(fmt)
        modes.add(mode)
    dims = set(image_size.values())

    duplicates = _detect_duplicates(images_dir, _is_image) if images_dir_ok else []
    if has_masks_dir:
        duplicates = sorted(set(duplicates) | set(_detect_duplicates(masks_dir, _is_mask)))

    if labeled:
        # A labeled split expects a mask for every image; either side missing
        # is a defect. ``missing_masks`` = images without a mask;
        # ``missing_images`` = masks without an image.
        missing_masks = sorted(image_ids - mask_ids)
        missing_images = sorted(mask_ids - image_ids)
        unmatched_files: list[dict[str, str]] = [
            {"id": sid, "path": image_files[sid].as_posix(), "type": "image"} for sid in missing_masks
        ]
        unmatched_files.extend(
            {"id": sid, "path": mask_files[sid].as_posix(), "type": "mask"} for sid in missing_images
        )

        raw_ids: set[int] = set()
        dim_mismatches: list[str] = []
        num_masks = 0
        for sample_id in matched:
            num_masks += 1
            mask_path = mask_files[sample_id]
            raw_ids |= _mask_raw_ids(mask_path)
            if _mask_shape(mask_path) != image_size[sample_id]:
                dim_mismatches.append(sample_id)
    else:
        # Prediction-only: no masks expected, so nothing is "missing" by design.
        missing_masks = []
        missing_images = []
        unmatched_files = []
        raw_ids = set()
        dim_mismatches = []
        num_masks = 0

    return SplitInspection(
        name=split,
        exists=bool(image_files),
        role=role,
        num_images=len(image_files),
        num_masks=num_masks,
        matched_pairs=tuple(sorted(matched)),
        missing_images=tuple(missing_images),
        missing_masks=tuple(missing_masks),
        unmatched_files=tuple(unmatched_files),
        duplicate_ids=tuple(duplicates),
        dimension_mismatches=tuple(sorted(dim_mismatches)),
        image_channels=tuple(sorted(channels)),
        image_formats=tuple(sorted(formats)),
        image_modes=tuple(sorted(modes)),
        image_dimensions=tuple(sorted(dims)),
        raw_mask_ids=tuple(sorted(raw_ids)),
    )


@dataclass(frozen=True, slots=True)
class SplitInspection:
    """Deterministic inspection summary for one split (train/val/test/custom)."""

    name: str
    exists: bool
    role: str
    num_images: int
    num_masks: int
    matched_pairs: tuple[str, ...]
    missing_images: tuple[str, ...]
    missing_masks: tuple[str, ...]
    unmatched_files: tuple[dict[str, str], ...]
    duplicate_ids: tuple[str, ...]
    dimension_mismatches: tuple[str, ...]
    image_channels: tuple[int, ...]
    image_formats: tuple[str, ...]
    image_modes: tuple[str, ...]
    image_dimensions: tuple[tuple[int, int], ...]
    raw_mask_ids: tuple[int, ...]

    @property
    def is_labeled(self) -> bool:
        return self.role == "labeled"

    @property
    def is_prediction_only(self) -> bool:
        return self.role == "prediction"

    @property
    def ok(self) -> bool:
        return self.exists and not (
            self.missing_images
            or self.missing_masks
            or self.duplicate_ids
            or self.dimension_mismatches
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "exists": self.exists,
            "role": self.role,
            "labeled": self.is_labeled,
            "prediction_only": self.is_prediction_only,
            "num_images": self.num_images,
            "num_masks": self.num_masks,
            "matched_pairs": list(self.matched_pairs),
            "missing_images": list(self.missing_images),
            "missing_masks": list(self.missing_masks),
            "unmatched_files": [dict(item) for item in self.unmatched_files],
            "duplicate_ids": list(self.duplicate_ids),
            "dimension_mismatches": list(self.dimension_mismatches),
            "image_channels": list(self.image_channels),
            "image_formats": list(self.image_formats),
            "image_modes": list(self.image_modes),
            "image_dimensions": [list(dim) for dim in self.image_dimensions],
            "raw_mask_ids": list(self.raw_mask_ids),
        }


@dataclass(frozen=True, slots=True)
class DatasetInspectionReport:
    """Aggregate, deterministic inspection report for a whole folder dataset."""

    root: Path
    split_names: tuple[str, ...]
    splits: tuple[SplitInspection, ...]
    schema_version: int = INTAKE_SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return bool(self.splits) and all(split.exists and split.ok for split in self.splits)

    def split(self, name: str) -> SplitInspection:
        """Return one split's inspection by name (case-insensitive)."""

        key = name.strip().casefold()
        for split in self.splits:
            if split.name.casefold() == key:
                return split
        available = ", ".join(split.name for split in self.splits)
        raise KeyError(f"Unknown split {name!r}. Available splits: {available}")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "root": self.root.as_posix(),
            "split_names": list(self.split_names),
            "splits": [split.to_dict() for split in self.splits],
            "ok": self.ok,
        }


def _existing_splits(root: Path) -> tuple[str, ...]:
    images_root = root / "images"
    if not images_root.is_dir():
        return ()
    return tuple(sorted(entry.name for entry in images_root.iterdir() if entry.is_dir()))


def inspect_dataset(root: str | Path, *, splits: Sequence[str] | None = None) -> DatasetInspectionReport:
    """Inspect a folder dataset and return a deterministic :class:`DatasetInspectionReport`.

    ``splits`` selects which split names to report. When ``None`` (the default)
    the split names are auto-discovered from the ``images/`` tree (so a
    dataset without a ``test`` split simply has no ``test`` report). When an
    explicit list is supplied, every requested split is reported even if its
    ``images/<split>`` directory is absent (it then has ``exists=False`` and
    ``ok=False``).
    """

    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root not found: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root_path}")

    if splits is None:
        split_names = _existing_splits(root_path)
    else:
        split_names = tuple(splits)

    inspections: list[SplitInspection] = []
    for name in split_names:
        images_dir = root_path / "images" / name
        masks_root = root_path / "masks"
        masks_dir = masks_root / name if masks_root.is_dir() else None
        if masks_dir is not None and not masks_dir.is_dir():
            masks_dir = None
        inspections.append(_split_inspection(name, images_dir, masks_dir))

    return DatasetInspectionReport(
        root=root_path,
        split_names=tuple(split_names),
        splits=tuple(inspections),
    )


def write_inspection_report(report: DatasetInspectionReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as deterministic JSON and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


__all__ = [
    "INTAKE_SCHEMA_VERSION",
    "DatasetInspectionReport",
    "SplitInspection",
    "inspect_dataset",
    "write_inspection_report",
]
