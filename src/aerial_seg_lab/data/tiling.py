"""Large-image tiling service (Milestone 4A).

This is *Milestone 4A* of the dataset-onboarding workflow (see
``docs/DATASET_ONBOARDING_TILING_ROADMAP.md`` stage 2). It is a public,
**model-independent**, deterministic tiling service that operates on an
*existing* folder dataset (the output of Milestone 1 inspection / Milestone 3
staging) and produces square image + mask tiles plus a deterministic tile
manifest.

It reuses the DLR reference behaviour
(``legacy/preprocessing/dlr_preprocessing.py::patchify_image_or_masks``) as the
**compatibility reference** — the same padding and overlap semantics:

* square tiles of a configurable ``tile_size``;
* fractional ``overlap`` converted to an integer stride, or an explicit ``stride``;
* right/bottom constant padding so each dimension becomes a multiple of the
  tile size (so the final tile aligns with the image edge);
* **zero** constant padding for images;
* **255** constant padding for masks (the reserved ignore value);
* the *identical* window ``(y, x, tile_size, tile_size)`` is cut from the image
  and its mask, so image/mask tiles are always pixel-aligned.

Compared with the legacy helper it is model-independent and adds the missing
pieces: it records **source sample IDs, split, and tile coordinates**, writes a
**deterministic manifest**, preserves **split names and source sample IDs**, and
keeps tiles from different source samples/splits **isolated** (each sample's
tiles are written under their own split directory and carry their own identity).

Hard rules enforced here:

* **No torch / cv2 / rasterio.** Only Pillow + NumPy + the standard library
  (plus the already torch-free folder helpers) are used.
* **No ZIP extraction, onboarding, CLI, tiled prediction, overlap
  reconstruction, or training changes.** Those are other roadmap stages.
* **Never modify the DLR legacy implementation** (it is only the behavioural
  reference) and never touch the dataset's ``classes.yaml`` / ``config.yaml``
  (they are never read or written here).
* **Mode preservation.** Images are decoded, padded, cropped and re-saved in
  their *original* mode (``L``, ``P``, ``RGB``, ``RGBA``, ``RGBX``); they are
  never converted to RGB. The original mode and channel count are recorded on
  every tile. (PNG cannot encode ``RGBX`` — its 4th band is an unmeaningful
  filler — so ``RGBX`` tiles are written as ``RGBA``; the manifest still records
  the source mode ``RGBX`` / 4 channels.) Masks are always grayscale (``L``).
* **Labeled-split pairing.** If ``masks/<split>/`` exists, every image must have
  a matching mask; a missing mask is a deterministic report error and never
  produces an image-only training tile. Masks with no matching image are also
  reported.
* **Determinism.** Splits are processed in sorted order, samples in sorted
  sample-ID order, and tiles in row-major order; the manifest contains no
  timestamps or machine-specific values, so tiling the same dataset twice with
  the same parameters yields identical tiles and an identical manifest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

# Reuse the folder adapter's pairing / file-classification conventions so the
# relative sample-ID scheme and image/mask extensions match ``FolderAdapter``
# and ``inspect_dataset`` exactly (same pattern as ``data/intake.py``).
from aerial_seg_lab.data.folder import (
    _is_image,
    _is_mask,
    _relative_sample_id,
)

#: Version of the tile-manifest schema (for forward compatibility).
TILING_SCHEMA_VERSION = 1

#: Default constant fill applied to the right/bottom padding of images
#: (the DLR reference pads images with ``0``).
DEFAULT_IMAGE_PAD_VALUE = 0

#: Default constant fill applied to the right/bottom padding of masks
#: (the DLR reference pads masks with the reserved ignore value ``255``).
DEFAULT_MASK_PAD_VALUE = 255

#: File name of the tile manifest written alongside the tiles.
MANIFEST_FILE_NAME = "tile_manifest.json"

#: Pillow modes preserved end-to-end (decode -> pad -> crop -> save). Images in
#: any other mode are rejected (they are neither a supported segmentation input
#: nor safe to losslessly tile without a format-changing conversion).
SUPPORTED_IMAGE_MODES = ("L", "P", "RGB", "RGBA", "RGBX")


class TilingError(ValueError):
    """Raised when tiling parameters are invalid or the dataset is unreadable."""


@dataclass(frozen=True, slots=True)
class TileRecord:
    """Deterministic, JSON-serializable description of one output tile."""

    tile_id: str
    split: str
    sample_id: str
    source_image: str
    source_mask: str | None
    tile_image: str
    tile_mask: str | None
    row: int
    col: int
    x: int
    y: int
    original_height: int
    original_width: int
    padded_height: int
    padded_width: int
    tile_height: int
    tile_width: int
    image_mode: str
    image_channels: int
    stride: int
    overlap: float | None
    image_pad_value: int
    mask_ignore_value: int

    def to_dict(self) -> dict[str, object]:
        return {
            "tile_id": self.tile_id,
            "split": self.split,
            "sample_id": self.sample_id,
            "source_image": self.source_image,
            "source_mask": self.source_mask,
            "tile_image": self.tile_image,
            "tile_mask": self.tile_mask,
            "row": self.row,
            "col": self.col,
            "x": self.x,
            "y": self.y,
            "original_height": self.original_height,
            "original_width": self.original_width,
            "padded_height": self.padded_height,
            "padded_width": self.padded_width,
            "tile_height": self.tile_height,
            "tile_width": self.tile_width,
            "image_mode": self.image_mode,
            "image_channels": self.image_channels,
            "stride": self.stride,
            "overlap": self.overlap,
            "image_pad_value": self.image_pad_value,
            "mask_ignore_value": self.mask_ignore_value,
        }


@dataclass(frozen=True, slots=True)
class TilingReport:
    """Aggregate, deterministic result of tiling a folder dataset."""

    dataset_root: str
    output_root: str
    tile_size: int
    overlap: float | None
    stride: int
    image_pad_value: int
    mask_pad_value: int
    reject_small: bool
    splits: tuple[str, ...]
    tiles: tuple[TileRecord, ...]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    schema_version: int = TILING_SCHEMA_VERSION

    @property
    def tile_count(self) -> int:
        return len(self.tiles)

    @property
    def ok(self) -> bool:
        return not self.errors

    def split_names(self) -> tuple[str, ...]:
        return self.splits

    def tiles_for_split(self, split: str) -> tuple[TileRecord, ...]:
        """Return the tiles belonging to one split (case-insensitive)."""

        key = split.strip().casefold()
        return tuple(t for t in self.tiles if t.split.casefold() == key)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "dataset_root": self.dataset_root,
            "output_root": self.output_root,
            "tile_size": self.tile_size,
            "overlap": self.overlap,
            "stride": self.stride,
            "image_pad_value": self.image_pad_value,
            "mask_pad_value": self.mask_pad_value,
            "reject_small": self.reject_small,
            "splits": list(self.splits),
            "tile_count": self.tile_count,
            "tiles": [tile.to_dict() for tile in self.tiles],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "ok": self.ok,
        }


# ---------------------------------------------------------------------------
# Parameter resolution and validation
# ---------------------------------------------------------------------------


def _validate_tile_size(tile_size: int) -> None:
    if isinstance(tile_size, bool) or not isinstance(tile_size, int):
        raise TilingError(f"tile_size must be an integer, got {tile_size!r}")
    if tile_size < 1:
        raise TilingError(f"tile_size must be >= 1, got {tile_size}")


def _resolve_stride(
    tile_size: int,
    overlap: float | None,
    stride: int | None,
) -> tuple[int, float | None]:
    """Resolve the effective stride and the overlap fraction to record.

    Mirrors the DLR reference ``step = int(patch_size * (1 - overlap))`` while
    also accepting an explicit ``stride``. Exactly one of ``overlap`` / ``stride``
    may be supplied; with neither, the no-overlap default (``stride == tile_size``)
    is used.
    """

    if overlap is not None and stride is not None:
        raise TilingError("specify exactly one of `overlap` or `stride`, not both")

    if stride is not None:
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise TilingError(f"stride must be an integer, got {stride!r}")
        if stride < 1:
            raise TilingError(f"stride must be >= 1, got {stride}")
        if stride > tile_size:
            raise TilingError(f"stride must be <= tile_size ({tile_size}), got {stride}")
        return stride, None

    if overlap is not None:
        if isinstance(overlap, bool) or not isinstance(overlap, (int, float)):
            raise TilingError(f"overlap must be a number, got {overlap!r}")
        if overlap < 0.0 or overlap >= 1.0:
            raise TilingError(f"overlap must be in [0, 1), got {overlap}")
        # Same integer stride the DLR reference computes (clamped to >= 1).
        return max(1, int(tile_size * (1.0 - overlap))), float(overlap)

    return tile_size, None


def _validate_pad_value(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TilingError(f"{name} must be an integer, got {value!r}")
    if value < 0 or value > 255:
        raise TilingError(f"{name} must be in [0, 255], got {value}")


# ---------------------------------------------------------------------------
# Decoding and padding helpers
# ---------------------------------------------------------------------------


def _decode_image(path: Path) -> Image.Image:
    """Open ``path`` and keep it in its *original* supported mode.

    The image is NOT converted to RGB: modes in :data:`SUPPORTED_IMAGE_MODES`
    are preserved so tiles can be padded, cropped and re-saved losslessly in the
    same mode (including palette indices for ``P`` images).
    """

    try:
        image = Image.open(path)
    except (FileNotFoundError, OSError) as error:
        raise TilingError(f"cannot decode image {path}: {error}") from error
    with image:
        if image.mode not in SUPPORTED_IMAGE_MODES:
            raise TilingError(
                f"unsupported image mode {image.mode!r} for {path}; "
                f"supported modes: {', '.join(SUPPORTED_IMAGE_MODES)}"
            )
        # Force a full decode and return an independent copy so the file handle
        # can be closed while tiles are still written.
        return image.copy()


def _decode_mask(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            gray = image.convert("L")
            return np.asarray(gray, dtype=np.uint8)
    except (FileNotFoundError, OSError) as error:
        raise TilingError(f"cannot decode mask {path}: {error}") from error


def _pad_to_multiple(
    array: np.ndarray,
    tile_size: int,
    pad_value: int,
) -> np.ndarray:
    """Pad the right/bottom so both spatial dims become multiples of ``tile_size``.

    Mirrors the DLR reference:
    ``pad = (tile_size - dim % tile_size) % tile_size`` (0 when already a
    multiple). The image and its mask are padded by the *same* amounts so the
    tiling windows stay pixel-aligned.
    """

    height, width = array.shape[:2]
    pad_bottom = (tile_size - height % tile_size) % tile_size
    pad_right = (tile_size - width % tile_size) % tile_size
    if not (pad_bottom or pad_right):
        return array

    pads = [(0, pad_bottom), (0, pad_right)]
    if array.ndim == 3:
        pads.append((0, 0))
    return np.pad(
        array,
        pads,
        mode="constant",
        constant_values=pad_value,
    )


def _pad_image(image: Image.Image, tile_size: int, pad_value: int) -> Image.Image:
    """Right/bottom-pad ``image`` in its own mode to multiples of ``tile_size``.

    The pad amount is identical to :func:`_pad_to_multiple` so the resulting
    grid matches the (numpy) mask grid exactly and windows stay aligned.
    """

    height, width = image.size[1], image.size[0]
    pad_bottom = (tile_size - height % tile_size) % tile_size
    pad_right = (tile_size - width % tile_size) % tile_size
    if not (pad_bottom or pad_right):
        return image

    padded = Image.new(
        image.mode, (width + pad_right, height + pad_bottom), _mode_pad_fill(image.mode, pad_value)
    )
    padded.paste(image, (0, 0))
    if image.mode == "P":
        # A fresh "P" image carries Pillow's blank default palette, so the
        # source's palette (and any per-index transparency) must be copied
        # explicitly. The pasted pixel *indices* are unchanged; only the colour
        # table behind them and the transparency flag are restored.
        _copy_palette_metadata(image, padded)
    return padded


def _mode_pad_fill(mode: str, value: int) -> int | tuple[int, ...]:
    """Constant fill for :func:`_pad_image`, repeated per channel/band."""

    if mode in ("RGB", "RGBA", "RGBX"):
        return (value,) * Image.getmodebands(mode)
    return value


def _copy_palette_metadata(source: Image.Image, target: Image.Image) -> None:
    """Copy the ``P``-mode palette and transparency from ``source`` to ``target``.

    A freshly created ``P`` image has Pillow's blank default palette, so after
    pasting the source's index pixels we restore the colour table and the
    per-index transparency flag (both may be absent on the source). Pixel
    indices are left untouched.
    """

    palette = source.getpalette()
    if palette is not None:
        target.putpalette(_flatten_palette(palette))
    if "transparency" in source.info:
        target.info["transparency"] = source.info["transparency"]


def _flatten_palette(palette) -> list[int]:
    """Flatten a Pillow palette into the int list ``putpalette`` expects.

    ``getpalette()`` returns either a flat sequence of ints or a sequence of
    ``(r, g, b)`` triples depending on Pillow version; ``putpalette`` wants a
    flat, int-iterable in both cases.
    """

    first = next(iter(palette))
    if isinstance(first, int):
        return [int(v) for v in palette]
    return [int(v) for entry in palette for v in entry]


def _tile_positions(padded_dim: int, tile_size: int, stride: int) -> list[int]:
    """Top/left start positions, mirroring the DLR reference ``range`` stepping."""

    return list(range(0, padded_dim - tile_size + 1, stride))


def _scan(directory: Path, predicate) -> dict[str, Path]:
    """Map relative sample ID -> first file path for files matching ``predicate``."""

    found: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not predicate(path):
            continue
        found.setdefault(_relative_sample_id(path, directory), path)
    return found


def _save_tile_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # PNG cannot encode RGBX (its 4th band is an unmeaningful filler). We never
    # convert to RGB: for RGBX we drop only the filler band to the closest
    # lossless PNG representation (RGBA). The *recorded* manifest mode is still
    # the source's original ``RGBX`` (4 channels), so no real data is lost.
    to_save = image if image.mode != "RGBX" else image.convert("RGBA")
    to_save.save(path, format="PNG")


def _save_tile_mask(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").save(path, format="PNG")


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------


# Documented canonical split order; any other split name sorts after these.
_KNOWN_SPLIT_ORDER = ("train", "val", "test")


def _split_sort_key(name: str) -> tuple[int, str]:
    key = name.casefold()
    try:
        return (0, _KNOWN_SPLIT_ORDER.index(key))
    except ValueError:
        return (1, key)


def _existing_splits(root: Path) -> tuple[str, ...]:
    images_root = root / "images"
    if not images_root.is_dir():
        return ()
    entries = [entry.name for entry in images_root.iterdir() if entry.is_dir()]
    return tuple(sorted(entries, key=_split_sort_key))


def _relative_to(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def tile_dataset(
    root: str | Path,
    *,
    tile_size: int,
    overlap: float | None = None,
    stride: int | None = None,
    image_pad_value: int = DEFAULT_IMAGE_PAD_VALUE,
    mask_pad_value: int = DEFAULT_MASK_PAD_VALUE,
    reject_small: bool = False,
    output_root: str | Path | None = None,
    splits: Sequence[str] | None = None,
) -> TilingReport:
    """Tile a folder dataset into square image/mask tiles and emit a manifest.

    Parameters
    ----------
    root:
        The dataset root laid out as ``<root>/images/<split>`` and (optionally)
        ``<root>/masks/<split>`` — the output of intake/staging.
    tile_size:
        Square tile edge length in pixels (>= 1).
    overlap:
        Fractional overlap in ``[0, 1)``. Converted to an integer stride exactly
        as the DLR reference does (``int(tile_size * (1 - overlap))``). Supply
        either ``overlap`` **or** ``stride``, not both.
    stride:
        Explicit step between tile origins in pixels (``1 <= stride <= tile_size``).
    image_pad_value:
        Constant value used to pad the right/bottom of *images* (default ``0``).
    mask_pad_value:
        Constant value used to pad the right/bottom of *masks* (default ``255``,
        the reserved ignore value). This is the recorded ``mask_ignore_value``.
    reject_small:
        When ``True``, images with either dimension smaller than ``tile_size``
        are rejected (captured in ``report.errors`` and not tiled) instead of
        being padded up to a single tile.
    output_root:
        Directory under which tiles are written, mirroring the dataset layout
        (``<output_root>/images/<split>`` and ``<output_root>/masks/<split>``)
        with the tile manifest at ``<output_root>/tile_manifest.json``. Defaults
        to ``<root>/tiles``.
    splits:
        Split names to process, in the given order. When ``None`` (the default)
        the splits are auto-discovered from the ``images/`` tree and processed in
        sorted order.

    Returns a deterministic :class:`TilingReport`. Raises :class:`TilingError`
    for invalid parameters or a missing / empty dataset.
    """

    _validate_tile_size(tile_size)
    stride_value, overlap_value = _resolve_stride(tile_size, overlap, stride)
    _validate_pad_value(image_pad_value, "image_pad_value")
    _validate_pad_value(mask_pad_value, "mask_pad_value")

    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root not found: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root_path}")

    if splits is None:
        split_order = list(_existing_splits(root_path))
    else:
        split_order = list(splits)
    if not split_order:
        raise TilingError(f"no image splits found under {root_path}/images")

    out_root = Path(output_root).expanduser() if output_root is not None else root_path / "tiles"
    if out_root == root_path:
        raise TilingError("output_root must differ from the dataset root")

    warnings: list[str] = []
    errors: list[str] = []
    tiles: list[TileRecord] = []
    processed_splits: list[str] = []

    for split in split_order:
        images_dir = root_path / "images" / split
        if not images_dir.is_dir():
            continue
        masks_root = root_path / "masks"
        masks_dir = masks_root / split if masks_root.is_dir() else None
        if masks_dir is not None and not masks_dir.is_dir():
            masks_dir = None
        labeled = masks_dir is not None

        image_files = _scan(images_dir, _is_image)
        mask_files = _scan(masks_dir, _is_mask) if labeled else {}
        if not image_files:
            warnings.append(f"split {split!r} has no image files; skipped")
            continue
        processed_splits.append(split)

        if labeled:
            # Report masks that have no matching image (deterministic, sorted).
            for sample_id in sorted(set(mask_files) - set(image_files)):
                errors.append(
                    f"unmatched mask in split {split!r}: mask for sample {sample_id!r} "
                    f"has no matching image"
                )

        for sample_id in sorted(image_files):
            image_path = image_files[sample_id]
            source_image = _relative_to(root_path, image_path)
            mask_path = mask_files.get(sample_id)
            source_mask = _relative_to(root_path, mask_path) if mask_path is not None else None

            if labeled and mask_path is None:
                # A labeled split must be fully paired: a missing mask is a
                # deterministic error and must not yield an image-only training tile.
                errors.append(
                    f"missing mask in split {split!r}: image for sample {sample_id!r} "
                    f"has no matching mask"
                )
                continue

            try:
                image = _decode_image(image_path)
            except TilingError as error:
                errors.append(str(error))
                continue
            width, height = image.size
            image_mode = image.mode
            image_channels = Image.getmodebands(image_mode)

            if reject_small and (height < tile_size or width < tile_size):
                errors.append(
                    f"small image rejected in split {split!r}: sample {sample_id!r} "
                    f"is {height}x{width}, smaller than tile_size {tile_size}"
                )
                continue

            mask = None
            if mask_path is not None:
                try:
                    mask = _decode_mask(mask_path)
                except TilingError as error:
                    errors.append(str(error))
                    continue
                if mask.shape[:2] != (height, width):
                    errors.append(
                        f"dimension mismatch in split {split!r}: sample {sample_id!r} "
                        f"mask {mask.shape[:2]} != image {(height, width)}"
                    )
                    continue

            image_padded = _pad_image(image, tile_size, image_pad_value)
            mask_padded = (
                _pad_to_multiple(mask, tile_size, mask_pad_value)
                if mask is not None
                else None
            )
            padded_width, padded_height = image_padded.size
            y_positions = _tile_positions(padded_height, tile_size, stride_value)
            x_positions = _tile_positions(padded_width, tile_size, stride_value)

            for row, y in enumerate(y_positions):
                for col, x in enumerate(x_positions):
                    tile_id = f"{sample_id}__row{row}_col{col}_y{y}_x{x}"
                    tile_image_rel = f"images/{split}/{tile_id}.png"
                    tile_mask_rel = (
                        f"masks/{split}/{tile_id}.png" if mask_padded is not None else None
                    )

                    _save_tile_image(
                        image_padded.crop((x, y, x + tile_size, y + tile_size)),
                        out_root / tile_image_rel,
                    )
                    if mask_padded is not None:
                        _save_tile_mask(
                            mask_padded[y : y + tile_size, x : x + tile_size],
                            out_root / tile_mask_rel,
                        )

                    tiles.append(
                        TileRecord(
                            tile_id=tile_id,
                            split=split,
                            sample_id=sample_id,
                            source_image=source_image,
                            source_mask=source_mask,
                            tile_image=tile_image_rel,
                            tile_mask=tile_mask_rel,
                            row=row,
                            col=col,
                            x=x,
                            y=y,
                            original_height=height,
                            original_width=width,
                            padded_height=padded_height,
                            padded_width=padded_width,
                            tile_height=tile_size,
                            tile_width=tile_size,
                            image_mode=image_mode,
                            image_channels=image_channels,
                            stride=stride_value,
                            overlap=overlap_value,
                            image_pad_value=image_pad_value,
                            mask_ignore_value=mask_pad_value,
                        )
                    )

    report = TilingReport(
        dataset_root=root_path.as_posix(),
        output_root=out_root.as_posix(),
        tile_size=tile_size,
        overlap=overlap_value,
        stride=stride_value,
        image_pad_value=image_pad_value,
        mask_pad_value=mask_pad_value,
        reject_small=reject_small,
        splits=tuple(processed_splits),
        tiles=tuple(tiles),
        warnings=tuple(sorted(warnings)),
        errors=tuple(sorted(errors)),
    )

    write_tile_manifest(report, out_root / MANIFEST_FILE_NAME)
    return report


def write_tile_manifest(report: TilingReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as deterministic JSON and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out


def read_tile_manifest(path: str | Path) -> dict[str, object]:
    """Read a tile manifest file back into a plain dict (round-trips ``to_dict``)."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "TILING_SCHEMA_VERSION",
    "DEFAULT_IMAGE_PAD_VALUE",
    "DEFAULT_MASK_PAD_VALUE",
    "MANIFEST_FILE_NAME",
    "SUPPORTED_IMAGE_MODES",
    "TilingError",
    "TileRecord",
    "TilingReport",
    "tile_dataset",
    "write_tile_manifest",
    "read_tile_manifest",
]
