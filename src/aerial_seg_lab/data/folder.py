"""Folder dataset adapter.

The folder adapter is the generic, dataset-agnostic data source for the
framework. A dataset root is a directory laid out as::

    <root>/images/{train,val}   # one image per sample
    <root>/masks/{train,val}    # one mask per sample (optional)

Samples are paired by their *relative sample ID* -- the file path relative to
the split's ``images`` (or ``masks``) directory, with the trailing extension
removed and normalised to a ``/``-separated string. This means nested layouts
(``images/train/district_01/a.png`` paired with
``masks/train/district_01/a.png``) pair correctly regardless of any global sort
order, and a sample is matched to exactly the mask that shares its ID. Pairing
is extension-agnostic (``images/train/a.jpg`` pairs with ``masks/train/a.png``).

A split without a corresponding ``masks/<split>`` directory is a
*prediction-only* split (images without masks) and is reserved for inference;
it must not be evaluated as a labeled split (see the split contract in
:mod:`models.eval_cross_domain`).

Reading uses Pillow (images as RGB, masks as single-channel ``L``) and NumPy;
no torch/cv2/rasterio is imported, so the module stays importable and usable
without them. Validation and sample iteration are fully deterministic (samples
are always yielded in sorted relative-ID order).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
from PIL import Image

from aerial_seg_lab.data.ontology import LabelOntology

SPLIT_ROLE_LABELED = "labeled"
SPLIT_ROLE_PREDICTION = "prediction"

#: Default recognised image/mask extensions.
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
_MASK_EXTS = {".png"}

#: Well-known splits in the documented order; any other directory name is also
#: accepted, so ``test`` and custom splits work without special-casing.
_KNOWN_SPLITS = ("train", "val", "test")


class FolderAdapterError(ValueError):
    """Raised when a folder dataset is malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class FolderSample:
    """One decoded sample, paired to a mask when a labeled split provides one."""

    split: str
    sample_id: str
    image: np.ndarray
    mask: np.ndarray | None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.image.shape


@dataclass(frozen=True, slots=True)
class SplitReport:
    """Validation summary for one split (train/val/test/custom)."""

    name: str
    role: str
    num_images: int
    num_masks: int
    num_labeled: int
    sample_ids: tuple[str, ...]
    image_shape: tuple[int, int, int] | None
    errors: tuple[str, ...]

    @property
    def is_labeled(self) -> bool:
        return self.role == SPLIT_ROLE_LABELED

    @property
    def is_prediction_only(self) -> bool:
        return self.role == SPLIT_ROLE_PREDICTION

    @property
    def missing_images(self) -> tuple[str, ...]:
        """Masks that have no corresponding image (an expected image is absent)."""

        return tuple(e for e in self.errors if e.startswith("mask without image"))

    @property
    def missing_masks(self) -> tuple[str, ...]:
        """Images that have no corresponding mask (an expected mask is absent)."""

        return tuple(e for e in self.errors if e.startswith("image without mask"))

    @property
    def duplicate_ids(self) -> tuple[str, ...]:
        return tuple(e for e in self.errors if e.startswith("duplicate"))

    @property
    def unmatched(self) -> tuple[str, ...]:
        """All one-sided pairings (image without mask, or mask without image)."""

        return tuple(
            e
            for e in self.errors
            if e.startswith("mask without image") or e.startswith("image without mask")
        )

    @property
    def shape_mismatches(self) -> tuple[str, ...]:
        return tuple(e for e in self.errors if e.startswith("dimension mismatch"))

    @property
    def invalid_masks(self) -> tuple[str, ...]:
        return tuple(e for e in self.errors if e.startswith("invalid mask"))

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True, slots=True)
class FolderReport:
    """Aggregate validation and inventory summary for a whole folder dataset."""

    root: Path
    splits: tuple[SplitReport, ...]
    error_count: int
    sample_counts: Mapping[str, int]

    @property
    def split_names(self) -> tuple[str, ...]:
        return tuple(split.name for split in self.splits)

    @property
    def ok(self) -> bool:
        return self.error_count == 0

    def split(self, name: str) -> SplitReport:
        """Return the report for one split by name (case-insensitive)."""

        key = name.strip().casefold()
        for split in self.splits:
            if split.name.casefold() == key:
                return split
        available = ", ".join(split.name for split in self.splits)
        raise KeyError(f"Unknown split {name!r}. Available splits: {available}")

    def summary(self) -> str:
        """A stable, human-readable inventory with one line per split."""

        lines = [f"folder dataset at {self.root}"]
        for split in self.splits:
            shape = "x".join(str(d) for d in split.image_shape) if split.image_shape else "n/a"
            lines.append(
                f"  {split.name}: {split.role}, {split.num_images} image(s), "
                f"{split.num_masks} mask(s), shape {shape}"
            )
            for error in split.errors:
                lines.append(f"    - {error}")
        lines.append(f"total: {self.error_count} error(s)")
        return "\n".join(lines)


def _relative_sample_id(path: Path, root: Path) -> str:
    """Normalise a file path to a relative sample ID (extension removed)."""

    relative = Path(path).relative_to(root).as_posix()
    stem = Path(relative).with_suffix("")
    return stem.as_posix()


def _is_image(path: Path) -> bool:
    return path.suffix.casefold() in _IMAGE_EXTS


def _is_mask(path: Path) -> bool:
    return path.suffix.casefold() in _MASK_EXTS


def _decode_image(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except FileNotFoundError as error:
        raise FolderAdapterError(f"missing image {path}: {error}") from error
    except OSError as error:
        raise FolderAdapterError(f"cannot decode image {path}: {error}") from error


def _decode_mask(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            gray = image.convert("L")
            return np.asarray(gray, dtype=np.int64)
    except FileNotFoundError as error:
        raise FolderAdapterError(f"missing mask {path}: {error}") from error
    except OSError as error:
        raise FolderAdapterError(f"cannot decode mask {path}: {error}") from error


def _validate_mask_values(
    mask: np.ndarray,
    ontology: LabelOntology,
    sample_id: str,
    errors: list[str],
) -> None:
    """Flag mask values that are neither a declared raw ID nor the ignore index.

    Masks store *raw* dataset IDs (the ``raw_id`` of each class), matching how
    FLAIR (raw 1-12) and SkyScapes (raw 1-20) release their masks. Raw->train
    remapping is the training pipeline's job, not the adapter's.
    """

    allowed = {item.raw_id for item in ontology.classes} | {ontology.ignore_index}
    present = set(int(value) for value in np.unique(mask))
    invalid = sorted(present - allowed)
    if invalid:
        raw_ids = sorted(ontology.raw_to_train)
        errors.append(
            f"invalid mask {sample_id!r}: undeclared label(s) {invalid} "
            f"(allowed raw IDs {raw_ids} or ignore {ontology.ignore_index})"
        )


def _scan(directory: Path, predicate) -> dict[str, Path]:
    """Map relative sample ID -> file path for files matching ``predicate``."""

    found: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not predicate(path):
            continue
        found.setdefault(_relative_sample_id(path, directory), path)
    return found


def _validate_split(
    split_name: str,
    images_dir: Path,
    masks_dir: Path | None,
    ontology: LabelOntology,
) -> SplitReport:
    """Validate one split and return its report (deterministic sample order)."""

    errors: list[str] = []
    reference_shape: tuple[int, int, int] | None = None
    num_masks = 0
    labeled = masks_dir is not None

    image_files = _scan(images_dir, _is_image) if images_dir.is_dir() else {}
    mask_files = _scan(masks_dir, _is_mask) if (masks_dir is not None and masks_dir.is_dir()) else {}

    # Detect duplicate relative IDs (e.g. ``a.png`` and ``a.jpg`` in one split).
    if images_dir.is_dir():
        for dupe in _detect_duplicates(images_dir, _is_image):
            errors.append(f"duplicate sample id {dupe!r}")
    if labeled and masks_dir is not None and masks_dir.is_dir():
        for dupe in _detect_duplicates(masks_dir, _is_mask):
            errors.append(f"duplicate sample id {dupe!r}")

    for sample_id in sorted(image_files):
        image = _decode_image(image_files[sample_id])
        if reference_shape is None:
            reference_shape = image.shape

        if not labeled:
            continue
        if sample_id not in mask_files:
            errors.append(f"image without mask {sample_id!r}")
            continue
        mask = _decode_mask(mask_files[sample_id])
        num_masks += 1
        if mask.shape != image.shape[:2]:
            errors.append(
                f"dimension mismatch {sample_id!r}: mask shape "
                f"{mask.shape} != image shape {image.shape[:2]}"
            )
        _validate_mask_values(mask, ontology, sample_id, errors)

    # Reverse-direction unmatched: masks with no matching image.
    if labeled:
        for mask_id in sorted(mask_files):
            if mask_id not in image_files:
                errors.append(f"mask without image {mask_id!r}")

    role = SPLIT_ROLE_LABELED if labeled else SPLIT_ROLE_PREDICTION
    num_labeled = num_masks if labeled else 0
    sample_ids = tuple(sorted(image_files))

    return SplitReport(
        name=split_name,
        role=role,
        num_images=len(sample_ids),
        num_masks=num_masks,
        num_labeled=num_labeled,
        sample_ids=sample_ids,
        image_shape=reference_shape,
        errors=tuple(errors),
    )


def _detect_duplicates(directory: Path, predicate) -> tuple[str, ...]:
    """Return relative sample IDs that have more than one file in ``directory``."""

    counts: dict[str, int] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not predicate(path):
            continue
        key = _relative_sample_id(path, directory)
        counts[key] = counts.get(key, 0) + 1
    return tuple(sorted(key for key, count in counts.items() if count > 1))


class FolderAdapter:
    """Read and iterate a folder dataset, pairing samples by relative ID."""

    def __init__(
        self,
        root: str | Path,
        ontology: LabelOntology,
        *,
        splits: Sequence[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.ontology = ontology
        if splits is None:
            self.splits = list(_KNOWN_SPLITS)
        else:
            self.splits = list(splits)
        self._report: FolderReport | None = None

    # -- layout helpers -----------------------------------------------------

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def masks_dir(self) -> Path:
        return self.root / "masks"

    def _split_dirs(self, name: str) -> tuple[Path, Path | None]:
        images_dir = self.images_dir / name
        masks_root = self.masks_dir
        masks_dir = masks_root / name if masks_root.is_dir() else None
        if masks_dir is not None and not masks_dir.is_dir():
            masks_dir = None
        return images_dir, masks_dir

    # -- validation ---------------------------------------------------------

    def report(self) -> FolderReport:
        """Validate the whole dataset and return a stable :class:`FolderReport`."""

        split_reports: list[SplitReport] = []
        for name in self.splits:
            images_dir, masks_dir = self._split_dirs(name)
            split_reports.append(
                _validate_split(name, images_dir, masks_dir, self.ontology)
            )
        error_count = sum(len(split.errors) for split in split_reports)
        sample_counts: dict[str, int] = {split.name: split.num_images for split in split_reports}
        self._report = FolderReport(
            root=self.root,
            splits=tuple(split_reports),
            error_count=error_count,
            sample_counts=dict(sample_counts),
        )
        return self._report

    def validate(self) -> FolderReport:
        """Validate and raise :class:`FolderAdapterError` when anything is wrong."""

        report = self.report()
        if not report.ok:
            raise FolderAdapterError(
                f"folder dataset at {self.root} is invalid: {report.error_count} error(s)\n"
                + report.summary()
            )
        return report

    # -- iteration ----------------------------------------------------------

    def __iter__(self) -> Iterator[FolderSample]:
        for name in self.splits:
            images_dir, masks_dir = self._split_dirs(name)
            if not images_dir.is_dir():
                continue
            image_files = _scan(images_dir, _is_image)
            mask_files = _scan(masks_dir, _is_mask) if (masks_dir is not None and masks_dir.is_dir()) else {}
            for sample_id in sorted(image_files):
                mask = None
                if sample_id in mask_files:
                    mask = _decode_mask(mask_files[sample_id])
                yield FolderSample(
                    split=name,
                    sample_id=sample_id,
                    image=_decode_image(image_files[sample_id]),
                    mask=mask,
                )

    def __len__(self) -> int:
        return sum(self.report().sample_counts.values())

    def samples(self, split: str) -> list[FolderSample]:
        """Materialise the samples for one split (deterministic order)."""

        key = split.strip().casefold()
        return [sample for sample in self if sample.split.casefold() == key]

    def require_labels(self, split: str) -> None:
        """Fail loudly when a prediction-only split is used where labels are needed."""

        split_report = self.report().split(split)
        if not split_report.is_labeled:
            raise FolderAdapterError(
                f"split {split_report.name!r} has role={split_report.role!r} (no masks); "
                "it cannot be used for evaluation; use a labeled split or the "
                "prediction workflow."
            )


def validate_folder(
    root: str | Path,
    ontology: LabelOntology,
    *,
    splits: Sequence[str] | None = None,
) -> FolderReport:
    """Convenience: build an adapter, validate, and return its report."""

    return FolderAdapter(root, ontology, splits=splits).validate()


__all__ = [
    "FolderAdapter",
    "FolderAdapterError",
    "FolderReport",
    "FolderSample",
    "SplitReport",
    "SPLIT_ROLE_LABELED",
    "SPLIT_ROLE_PREDICTION",
    "validate_folder",
]
