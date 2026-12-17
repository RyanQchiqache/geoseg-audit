"""Overlap-aware tile reconstruction (Milestone 4B).

This is *Milestone 4B* of the dataset-onboarding workflow (see
``docs/DATASET_ONBOARDING_TILING_ROADMAP.md`` stage 3). It is a public,
**model-independent**, deterministic reconstruction service that inverts
Milestone 4A's :func:`aerial_seg_lab.data.tiling.tile_dataset`: given a tile
manifest and a mapping from tile ID to a per-tile prediction (a class mask or a
logit/probability tensor), it places every prediction back at its recorded
``(y, x)`` window on a padded canvas, blends the overlapping windows, removes
the padding, and returns a full-size map of the source sample's original
dimensions.

Two deterministic blending strategies are provided, matching the roadmap
("weighted averaging for logits and deterministic voting for masks"):

* ``"vote"`` — for integer **class masks**. For each canvas pixel, the class
  with the most votes among the covering tiles wins. Ties are broken by the
  *lowest* class index (deterministic, stable to tile order). Pixels whose
  covering tiles are *all* the ignore label resolve to the ignore label;
  pixels with no contributions at all resolve to ``0`` (background).
* ``"average"`` — for **logit / probability** tensors (``float`` arrays).
  Each pixel is the weighted average of the values from every covering tile,
  with configurable per-tile weights (default uniform ``1.0``). Uncovered
  pixels resolve to ``0``.

The canvas is sized to the manifest's recorded ``padded_height`` /
``padded_width`` so that tiles whose windows extend into the padding region
are placed correctly (and then cropped away). The returned array is always
exactly ``(original_height, original_width, ...)``.

Hard rules enforced here:

* **No torch / cv2 / rasterio.** Only NumPy, Pillow and the standard library
  are used.
* **No CLI, no tiled model inference, no training changes, no ZIP intake, no
  FLAIR/SkyScapes changes, no geospatial export.** Those are other roadmap
  stages.
* **Determinism.** Tiles are processed in manifest order (which is already
  deterministic from :func:`tile_dataset`). The output array, the report, and
  the on-disk reconstruction file are byte-identical across runs for identical
  inputs.
* **Validation.** Missing tiles, dimension mismatches, incompatible ranks,
  duplicate tile IDs, and out-of-bounds coordinates are detected and surfaced
  either as a raised :class:`ReconstructionError` (strict mode, the default)
  or as report errors (lenient mode).
* **Ignore-label preservation.** The ignore label (default ``255``, matching
  :data:`aerial_seg_lab.data.tiling.DEFAULT_MASK_PAD_VALUE`) is treated as
  "no class" during voting: it never wins against a real class, but it is the
  result when *every* covering tile is ignore.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from aerial_seg_lab.data.tiling import (
    TILING_SCHEMA_VERSION,
    DEFAULT_MASK_PAD_VALUE,
)

#: Version of the reconstruction-report schema.
RECONSTRUCTION_SCHEMA_VERSION = 1

#: File name of the reconstruction report written alongside the reconstruction.
RECONSTRUCTION_MANIFEST_NAME = "reconstruction_manifest.json"


class ReconstructionError(ValueError):
    """Raised when reconstruction inputs are invalid or a required tile is missing."""


@dataclass(frozen=True, slots=True)
class ReconstructionReport:
    """Aggregate, deterministic result of reconstructing one source sample."""

    sample_id: str
    split: str
    original_height: int
    original_width: int
    padded_height: int
    padded_width: int
    output_shape: tuple[int, ...]
    blend_mode: str
    tile_size: int
    stride: int
    contributing_tiles: int
    expected_tiles: int
    missing_tiles: tuple[str, ...]
    duplicate_tiles: tuple[str, ...]
    overlap_weighted_pixels: int
    single_covered_pixels: int
    multi_covered_pixels: int
    uncovered_pixels: int
    padding_removed_height: int
    padding_removed_width: int
    ignore_value: int
    class_range: tuple[int, int] | None
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    schema_version: int = RECONSTRUCTION_SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "sample_id": self.sample_id,
            "split": self.split,
            "original_height": self.original_height,
            "original_width": self.original_width,
            "padded_height": self.padded_height,
            "padded_width": self.padded_width,
            "output_shape": list(self.output_shape),
            "blend_mode": self.blend_mode,
            "tile_size": self.tile_size,
            "stride": self.stride,
            "contributing_tiles": self.contributing_tiles,
            "expected_tiles": self.expected_tiles,
            "missing_tiles": list(self.missing_tiles),
            "duplicate_tiles": list(self.duplicate_tiles),
            "overlap_weighted_pixels": self.overlap_weighted_pixels,
            "single_covered_pixels": self.single_covered_pixels,
            "multi_covered_pixels": self.multi_covered_pixels,
            "uncovered_pixels": self.uncovered_pixels,
            "padding_removed_height": self.padding_removed_height,
            "padding_removed_width": self.padding_removed_width,
            "ignore_value": self.ignore_value,
            "class_range": list(self.class_range) if self.class_range is not None else None,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "ok": self.ok,
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _group_by_sample(
    manifest: Mapping[str, object],
) -> "dict[tuple[str, str], list[dict[str, object]]]":
    """Group manifest tiles by ``(sample_id, split)`` preserving manifest order."""

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for tile in manifest.get("tiles", []):
        key = (tile["sample_id"], tile["split"])
        grouped.setdefault(key, []).append(tile)
    return grouped


def _resolve_weights(
    tiles: Sequence[Mapping[str, object]],
    weights: Mapping[str, float] | Sequence[float] | float | None,
) -> list[float]:
    """Resolve the per-tile blending weights.

    Accepts:

    * ``None`` -> uniform weights of ``1.0``.
    * a single number -> the same weight for every tile.
    * a sequence of numbers -> positionally aligned with ``tiles``.
    * a mapping of ``tile_id -> weight`` -> looked up per tile (missing keys
      default to ``1.0``).
    """

    if weights is None:
        return [1.0] * len(tiles)
    if isinstance(weights, bool):
        raise ReconstructionError(f"weights must be a number, not {weights!r}")
    if isinstance(weights, (int, float)):
        return [float(weights)] * len(tiles)
    if isinstance(weights, Mapping):
        out: list[float] = []
        for tile in tiles:
            weight = weights.get(tile["tile_id"], 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ReconstructionError(
                    f"weight for tile {tile['tile_id']!r} must be a number, got {weight!r}"
                )
            out.append(float(weight))
        return out
    if isinstance(weights, (list, tuple)):
        if len(weights) != len(tiles):
            raise ReconstructionError(
                f"weights sequence length {len(weights)} does not match tile count {len(tiles)}"
            )
        out = []
        for w in weights:
            if isinstance(w, bool) or not isinstance(w, (int, float)):
                raise ReconstructionError(f"weight must be a number, got {w!r}")
            out.append(float(w))
        return out
    raise ReconstructionError(f"unsupported weights type: {type(weights)!r}")


def _as_array(value: object, tile_id: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Coerce a prediction value to a NumPy array of the expected shape.

    A 2D array of shape ``expected_shape[:2]`` is accepted when
    ``expected_shape`` is 3-D with a single channel (i.e. a single-channel
    logit/probability map passed as a plain ``(H, W)`` array).
    """

    array = np.asarray(value)
    if array.ndim not in (2, 3):
        raise ReconstructionError(
            f"prediction for tile {tile_id!r} must be 2D or 3D, got {array.ndim}D"
        )
    if array.shape != expected_shape:
        if not (
            array.ndim == 2
            and len(expected_shape) == 3
            and expected_shape[2] == 1
            and array.shape == expected_shape[:2]
        ):
            raise ReconstructionError(
                f"prediction for tile {tile_id!r} has shape {array.shape}, "
                f"expected {expected_shape}"
                + (
                    f" or {expected_shape[:2]}"
                    if len(expected_shape) == 3 and expected_shape[2] == 1
                    else ""
                )
            )
    return array


def _validate_manifest_fields(
    manifest: Mapping[str, object],
) -> dict[str, object]:
    """Validate manifest structure and cross-tile consistency.

    Raises :class:`ReconstructionError` for any malformed field, wrong type,
    missing key, or cross-tile inconsistency.  Returns a dict with the
    validated common fields so callers avoid re-parsing.
    """

    tiles = manifest.get("tiles")
    if not isinstance(tiles, (list, tuple)):
        raise ReconstructionError(
            f"manifest 'tiles' must be a list, got {type(tiles).__name__}"
        )
    if len(tiles) == 0:
        raise ReconstructionError("manifest contains no tiles")

    required = (
        "tile_id", "y", "x", "sample_id", "split",
        "original_height", "original_width",
        "padded_height", "padded_width",
        "tile_size", "stride",
    )

    for i, tile in enumerate(tiles):
        if not isinstance(tile, Mapping):
            raise ReconstructionError(
                f"tile[{i}] must be a mapping, got {type(tile).__name__}"
            )
        for field in required:
            if field not in tile:
                raise ReconstructionError(
                    f"tile[{i}] is missing required field {field!r}"
                )

    def _int(tile: Mapping, field: str, idx: int, non_negative: bool = False) -> int:
        val = tile[field]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ReconstructionError(
                f"tile[{idx}] field {field!r} must be an integer, "
                f"got {type(val).__name__}"
            )
        if non_negative and val < 0:
            raise ReconstructionError(
                f"tile[{idx}] field {field!r} must be non-negative, got {val}"
            )
        return val

    def _str(tile: Mapping, field: str, idx: int) -> str:
        val = tile[field]
        if not isinstance(val, str):
            raise ReconstructionError(
                f"tile[{idx}] field {field!r} must be a string, "
                f"got {type(val).__name__}"
            )
        return val

    for i, tile in enumerate(tiles):
        _int(tile, "y", i, non_negative=True)
        _int(tile, "x", i, non_negative=True)
        _int(tile, "original_height", i, non_negative=True)
        _int(tile, "original_width", i, non_negative=True)
        _int(tile, "padded_height", i, non_negative=True)
        _int(tile, "padded_width", i, non_negative=True)
        _int(tile, "tile_size", i, non_negative=True)
        _int(tile, "stride", i, non_negative=True)
        _str(tile, "tile_id", i)
        _str(tile, "sample_id", i)
        _str(tile, "split", i)

    first = tiles[0]
    consistency = (
        "sample_id", "split",
        "original_height", "original_width",
        "padded_height", "padded_width",
        "tile_size", "stride",
    )
    for i in range(1, len(tiles)):
        tile = tiles[i]
        for field in consistency:
            if tile[field] != first[field]:
                raise ReconstructionError(
                    f"tile[{i}] field {field!r} is {tile[field]!r}, "
                    f"but tile[0] has {first[field]!r}; all tiles must agree"
                )

    oh, ow = first["original_height"], first["original_width"]
    ph, pw = first["padded_height"], first["padded_width"]
    if oh > ph:
        raise ReconstructionError(
            f"original_height {oh} > padded_height {ph}"
        )
    if ow > pw:
        raise ReconstructionError(
            f"original_width {ow} > padded_width {pw}"
        )

    return {
        "sample_id": first["sample_id"],
        "split": first["split"],
        "original_height": oh,
        "original_width": ow,
        "padded_height": ph,
        "padded_width": pw,
        "tile_size": first["tile_size"],
        "stride": first["stride"],
    }


def _validate_path_component(name: str, field: str) -> str:
    """Reject path traversal in a single path component."""

    if not isinstance(name, str):
        raise ReconstructionError(
            f"{field} must be a string, got {type(name).__name__}"
        )
    if not name:
        raise ReconstructionError(f"{field} must be non-empty")
    if "/" in name or "\\" in name:
        raise ReconstructionError(
            f"{field} must not contain path separators: {name!r}"
        )
    if name in (".", ".."):
        raise ReconstructionError(
            f"{field} must not be '.' or '..': {name!r}"
        )
    return name


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def reconstruct_predictions(
    manifest: Mapping[str, object],
    predictions: Mapping[str, object],
    *,
    blend_mode: str = "vote",
    ignore_value: int = DEFAULT_MASK_PAD_VALUE,
    class_range: tuple[int, int] | None = None,
    weights: Mapping[str, float] | Sequence[float] | float | None = None,
    strict: bool = True,
) -> tuple[np.ndarray, ReconstructionReport]:
    """Reconstruct a full-size prediction map for one source sample.

    Parameters
    ----------
    manifest:
        A parsed tile manifest (the dict returned by
        :func:`aerial_seg_lab.data.tiling.read_tile_manifest`). If it contains
        tiles for more than one ``(sample_id, split)`` group, the first group
        (in manifest order) is reconstructed; use
        :func:`reconstruct_dataset` for every group.
    predictions:
        A mapping from ``tile_id`` to the per-tile prediction. For ``"vote"``
        mode the values are integer class-mask arrays of shape
        ``(tile_height, tile_width)``. For ``"average"`` mode they are float
        arrays of shape ``(tile_height, tile_width)`` or
        ``(tile_height, tile_width, C)``.
    blend_mode:
        ``"vote"`` for class masks (default) or ``"average"`` for logits /
        probabilities.
    ignore_value:
        The class index treated as "no class" during voting (default ``255``,
        matching :data:`aerial_seg_lab.data.tiling.DEFAULT_MASK_PAD_VALUE`).
    class_range:
        Optional ``(min, max)`` class-index bounds used to validate mask values
        during voting. Values outside this range (and not ``ignore_value``)
        are an error in strict mode and a reported error otherwise.
    weights:
        Per-tile blending weights for ``"average"`` mode (ignored for
        ``"vote"``). See :func:`_resolve_weights` for accepted shapes.
    strict:
        When ``True`` (default), any validation failure (missing tile,
        dimension mismatch, incompatible rank, duplicate tile ID, out-of-bounds
        coordinate) raises :class:`ReconstructionError`. When ``False``,
        failures are recorded in the returned report and the affected tiles
        are skipped.

    Returns a tuple ``(array, report)``. ``array`` is a NumPy array of shape
    ``(original_height, original_width)`` for masks or
    ``(original_height, original_width, C)`` for logits / probabilities.
    """

    if blend_mode not in ("vote", "average"):
        raise ReconstructionError(
            f"blend_mode must be 'vote' or 'average', got {blend_mode!r}"
        )
    if isinstance(ignore_value, bool) or not isinstance(ignore_value, int):
        raise ReconstructionError(f"ignore_value must be an integer, got {ignore_value!r}")
    if ignore_value < 0 or ignore_value > 255:
        raise ReconstructionError(f"ignore_value must be in [0, 255], got {ignore_value}")
    if class_range is not None:
        if (
            not isinstance(class_range, (list, tuple))
            or len(class_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in class_range)
        ):
            raise ReconstructionError(
                f"class_range must be a (min, max) int tuple, got {class_range!r}"
            )
        if class_range[0] > class_range[1]:
            raise ReconstructionError(
                f"class_range min {class_range[0]} > max {class_range[1]}"
            )

    tiles = list(manifest.get("tiles", []))
    if not tiles:
        raise ReconstructionError("manifest contains no tiles")

    common = _validate_manifest_fields(manifest)
    sample_id = common["sample_id"]
    split = common["split"]
    original_height = common["original_height"]
    original_width = common["original_width"]
    padded_height = common["padded_height"]
    padded_width = common["padded_width"]
    tile_size = common["tile_size"]
    stride = common["stride"]

    # Detect duplicate tile IDs.
    seen: set[str] = set()
    duplicates: list[str] = []
    for tile in tiles:
        tid = str(tile["tile_id"])
        if tid in seen:
            duplicates.append(tid)
        else:
            seen.add(tid)

    # Detect out-of-bounds coordinates (a tile's window must fit inside the
    # padded canvas).
    oob: list[str] = []
    oob_set: set[str] = set()
    for tile in tiles:
        if int(tile["y"]) + tile_size > padded_height or int(tile["x"]) + tile_size > padded_width:
            tid = str(tile["tile_id"])
            if tid not in oob_set:
                oob.append(tid)
                oob_set.add(tid)

    errors: list[str] = []
    warnings: list[str] = []
    if duplicates:
        msg = f"duplicate tile IDs: {sorted(duplicates)}"
        if strict:
            raise ReconstructionError(msg)
        errors.append(msg)
    if oob:
        msg = f"out-of-bounds tile coordinates: {sorted(oob)}"
        if strict:
            raise ReconstructionError(msg)
        errors.append(msg)

    # Identify missing tiles.
    missing = [str(t["tile_id"]) for t in tiles if str(t["tile_id"]) not in predictions]
    if missing:
        msg = f"missing predictions for {len(missing)} tile(s): {sorted(missing)}"
        if strict:
            raise ReconstructionError(msg)
        errors.append(msg)

    # Determine the channel count from the first present prediction.
    first_present = next((t for t in tiles if str(t["tile_id"]) in predictions), None)
    if first_present is None:
        raise ReconstructionError("no predictions available for any tile")
    first_array = np.asarray(predictions[str(first_present["tile_id"])])
    if first_array.ndim not in (2, 3):
        raise ReconstructionError(
            f"prediction for tile {first_present['tile_id']!r} must be 2D or 3D, "
            f"got {first_array.ndim}D"
        )
    channels = int(first_array.shape[2]) if first_array.ndim == 3 else 1
    expected_shape = (tile_size, tile_size, channels)
    expected_shape_2d = (tile_size, tile_size)

    # Resolve weights (only meaningful for "average" mode).
    resolved_weights = (
        _resolve_weights(tiles, weights) if blend_mode == "average" else None
    )

    # Allocate the canvas at the padded size so tiles whose windows extend
    # into the padding region are placed correctly and then cropped away.
    canvas = np.zeros((padded_height, padded_width, channels), dtype=np.float64)

    contributing = 0
    if blend_mode == "average":
        weight_canvas = np.zeros((padded_height, padded_width, channels), dtype=np.float64)
        for tile, weight in zip(tiles, resolved_weights):
            tid = str(tile["tile_id"])
            if tid not in predictions or tid in oob_set:
                continue
            try:
                array = _as_array(predictions[tid], tid, expected_shape)
            except ReconstructionError as error:
                if strict:
                    raise
                errors.append(str(error))
                continue
            if array.ndim == 2:
                if channels != 1:
                    msg = (
                        f"tile {tid!r} is 2D but other tiles are 3D; "
                        "all tiles must have the same rank"
                    )
                    if strict:
                        raise ReconstructionError(msg)
                    errors.append(msg)
                    continue
                array = array[:, :, np.newaxis]
            y, x = int(tile["y"]), int(tile["x"])
            h, w = array.shape[:2]
            canvas[y : y + h, x : x + w, :] += weight * array
            weight_canvas[y : y + h, x : x + w, :] += weight
            contributing += 1
    else:
        # Voting: build a per-class count canvas and an ignore-vote canvas.
        # Distinct class labels (excluding the ignore value) are collected
        # across all present predictions so the count canvas covers every
        # class that can actually appear.
        labels: list[int] = []
        seen_labels: set[int] = set()
        for tile in tiles:
            tid = str(tile["tile_id"])
            if tid not in predictions or tid in oob_set:
                continue
            array = np.asarray(predictions[tid])
            if array.ndim == 3:
                array = array[..., 0]
            for value in array.reshape(-1):
                label = int(value)
                if label == ignore_value:
                    continue
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                labels.append(label)
        labels.sort()
        n_labels = len(labels)

        counts = np.zeros((padded_height, padded_width, n_labels), dtype=np.int64)
        ignore_votes = np.zeros((padded_height, padded_width), dtype=np.int64)

        for tile in tiles:
            tid = str(tile["tile_id"])
            if tid not in predictions or tid in oob_set:
                continue
            array = np.asarray(predictions[tid])
            if array.ndim == 3:
                array = array[..., 0]
            if array.shape != expected_shape_2d:
                msg = (
                    f"prediction for tile {tid!r} has shape {array.shape}, "
                    f"expected {expected_shape_2d}"
                )
                if strict:
                    raise ReconstructionError(msg)
                errors.append(msg)
                continue
            # Validate the class range (if provided).
            if class_range is not None:
                cmin, cmax = class_range
                # A value is "out of range" if it is below cmin or above cmax,
                # UNLESS it equals the ignore value (which is always allowed).
                bad = np.any(
                    ((array < cmin) | (array > cmax)) & (array != ignore_value)
                )
                if bad:
                    msg = (
                        f"tile {tid!r} contains class index outside class_range "
                        f"[{cmin}, {cmax}] (and not ignore_value {ignore_value})"
                    )
                    if strict:
                        raise ReconstructionError(msg)
                    errors.append(msg)
                    continue
            y, x = int(tile["y"]), int(tile["x"])
            h, w = array.shape
            region = counts[y : y + h, x : x + w, :]
            ignore_mask = array == ignore_value
            ignore_votes[y : y + h, x : x + w] += ignore_mask
            for label_index, label in enumerate(labels):
                region[:, :, label_index] += (array == label) & (~ignore_mask)
            contributing += 1

        # Resolve the per-pixel winner: the class with the most votes; ties
        # break to the lowest class index (np.argmax over axis 2 is
        # deterministic and stable to tile order because labels are sorted).
        no_class_votes = np.all(counts == 0, axis=2)
        has_ignore = ignore_votes > 0
        if n_labels > 0:
            best_index = np.argmax(counts, axis=2)
            best_label = np.take(np.array(labels, dtype=np.int64), best_index)
            # Where no class received any vote, fall back to the ignore value
            # if ignore votes exist, else to 0 (background).
            resolved = np.where(no_class_votes, np.where(has_ignore, ignore_value, 0), best_label)
        else:
            # No real classes appeared in any tile: every pixel is either
            # ignore or background.
            resolved = np.where(has_ignore, ignore_value, 0)
        canvas = resolved[..., np.newaxis]

    # Crop the canvas to the original dimensions (removes the padding region).
    original = canvas[:original_height, :original_width, :]

    # Coverage diagnostics over the *original* region.
    if blend_mode == "average":
        cov = weight_canvas[:original_height, :original_width, 0]
        # Under uniform weights cov is the per-pixel contribution count.
        single = int(np.sum(cov == 1.0))
        multi = int(np.sum(cov > 1.0))
        uncovered = int(np.sum(cov == 0.0))
        safe = np.where(
            weight_canvas[:original_height, :original_width, :] > 0,
            weight_canvas[:original_height, :original_width, :],
            1.0,
        )
        result = original / safe
    else:
        # Voting: coverage = class votes + ignore votes per pixel.
        class_votes = np.sum(counts[:original_height, :original_width, :], axis=2)
        total_votes = class_votes + ignore_votes[:original_height, :original_width]
        single = int(np.sum(total_votes == 1))
        multi = int(np.sum(total_votes >= 2))
        uncovered = int(np.sum(total_votes == 0))
        result = canvas[:original_height, :original_width, :]

    if channels == 1:
        result = result[..., 0]

    overlap_weighted = original_height * original_width - uncovered

    report = ReconstructionReport(
        sample_id=sample_id,
        split=split,
        original_height=original_height,
        original_width=original_width,
        padded_height=padded_height,
        padded_width=padded_width,
        output_shape=tuple(int(v) for v in np.asarray(result).shape),
        blend_mode=blend_mode,
        tile_size=tile_size,
        stride=stride,
        contributing_tiles=contributing,
        expected_tiles=len(tiles),
        missing_tiles=tuple(sorted(missing)),
        duplicate_tiles=tuple(sorted(duplicates)),
        overlap_weighted_pixels=overlap_weighted,
        single_covered_pixels=single,
        multi_covered_pixels=multi,
        uncovered_pixels=uncovered,
        padding_removed_height=padded_height - original_height,
        padding_removed_width=padded_width - original_width,
        ignore_value=ignore_value,
        class_range=tuple(class_range) if class_range is not None else None,
        warnings=tuple(sorted(warnings)),
        errors=tuple(sorted(errors)),
    )

    return np.asarray(result), report


def reconstruct_dataset(
    manifest: Mapping[str, object],
    predictions: Mapping[str, object],
    *,
    blend_mode: str = "vote",
    ignore_value: int = DEFAULT_MASK_PAD_VALUE,
    class_range: tuple[int, int] | None = None,
    weights: Mapping[str, float] | Sequence[float] | float | None = None,
    strict: bool = True,
) -> list[tuple[np.ndarray, ReconstructionReport]]:
    """Reconstruct every source sample in ``manifest``.

    See :func:`reconstruct_predictions` for parameter semantics. Returns one
    ``(array, report)`` tuple per ``(sample_id, split)`` group, in manifest
    order.
    """

    grouped = _group_by_sample(manifest)
    out: list[tuple[np.ndarray, ReconstructionReport]] = []
    for key in grouped:
        sub_manifest = {"sample_id": key[0], "split": key[1], "tiles": grouped[key]}
        out.append(
            reconstruct_predictions(
                sub_manifest,
                predictions,
                blend_mode=blend_mode,
                ignore_value=ignore_value,
                class_range=class_range,
                weights=weights,
                strict=strict,
            )
        )
    return out


def save_reconstruction(
    array: np.ndarray,
    output_root: str | Path,
    sample_id: str,
    split: str,
    *,
    kind: str = "mask",
    report: ReconstructionReport | None = None,
) -> Path:
    """Write a reconstructed map to ``<output_root>/<split>/<sample_id>.<ext>``.

    ``kind`` is ``"mask"`` (uint8 PNG, grayscale) or ``"tensor"`` (NumPy
    ``.npy``). The optional ``report`` is also written as
    :data:`RECONSTRUCTION_MANIFEST_NAME` in the same directory.

    ``sample_id`` and ``split`` are validated: they must be non-empty strings
    free of path separators, absolute paths, and ``..`` components.  The
    resolved output path is verified to remain under ``output_root``.
    """

    _validate_path_component(sample_id, "sample_id")
    _validate_path_component(split, "split")

    out_dir = Path(output_root) / split
    root_resolved = Path(output_root).resolve()
    dir_resolved = out_dir.resolve()
    if root_resolved != dir_resolved and root_resolved not in dir_resolved.parents:
        raise ReconstructionError(
            f"resolved output directory {dir_resolved} is not under "
            f"output_root {root_resolved}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "mask":
        if array.dtype != np.uint8:
            array = array.astype(np.uint8)
        path = out_dir / f"{sample_id}.png"
        Image.fromarray(array, mode="L").save(path, format="PNG")
    elif kind == "tensor":
        path = out_dir / f"{sample_id}.npy"
        np.save(path, array)
    else:
        raise ReconstructionError(f"kind must be 'mask' or 'tensor', got {kind!r}")

    if report is not None:
        report_path = out_dir / RECONSTRUCTION_MANIFEST_NAME
        report_path.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return path


def write_reconstruction_report(report: ReconstructionReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as deterministic JSON and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out


__all__ = [
    "RECONSTRUCTION_SCHEMA_VERSION",
    "RECONSTRUCTION_MANIFEST_NAME",
    "ReconstructionError",
    "ReconstructionReport",
    "reconstruct_predictions",
    "reconstruct_dataset",
    "save_reconstruction",
    "write_reconstruction_report",
]
