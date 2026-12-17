"""Tests for the overlap-aware tile reconstruction service (Milestone 4B).

These tests exercise :func:`aerial_seg_lab.data.reconstruction.reconstruct_predictions`
and :func:`aerial_seg_lab.data.reconstruction.reconstruct_dataset` against
synthetic tile manifests and per-tile predictions written under ``tmp_path``.

They verify the 10 required scenarios from the milestone:

1.  Exact no-overlap identity (uniform labels, one tile per pixel).
2.  50% overlap averaging (uniform weights, constant values).
3.  Class-mask majority voting (tie breaks to the lower class index).
4.  Padding removal (output is exactly the original dimensions).
5.  Uncovered pixels (no contributing tile -> background / ignore).
6.  Missing tile (strict raises, lenient reports).
7.  Duplicate tile ID (detected, first occurrence wins).
8.  Incompatible dimensions (tile shape mismatch).
9.  Incompatible class range (one tile has a value outside ``class_range``).
10. Determinism (two runs are byte-identical).
11. Ignore-label behaviour (all-ignore pixels -> ignore; mixed -> class).

Plus validation, multi-sample reconstruction, on-disk saving, and public
surface checks. Only NumPy, Pillow and the standard library are used (no
torch / cv2 / rasterio).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.data import (
    ReconstructionError,
    ReconstructionReport,
    RECONSTRUCTION_MANIFEST_NAME,
    RECONSTRUCTION_SCHEMA_VERSION,
    reconstruct_predictions,
    reconstruct_dataset,
    save_reconstruction,
    write_reconstruction_report,
)


# ---------------------------------------------------------------------------
# Synthetic manifest helpers
# ---------------------------------------------------------------------------


def _make_manifest(
    *,
    sample_id: str = "a",
    split: str = "train",
    original_height: int = 6,
    original_width: int = 6,
    padded_height: int | None = None,
    padded_width: int | None = None,
    tile_size: int = 3,
    stride: int = 3,
    overlap: float | None = None,
    tiles: list[dict] | None = None,
) -> dict:
    """Build a minimal manifest dict with the fields reconstruction consumes."""

    if padded_height is None:
        padded_height = original_height
    if padded_width is None:
        padded_width = original_width
    if tiles is None:
        tiles = []
    # Fill in the per-tile fields the reconstruction API reads.
    for tile in tiles:
        tile.setdefault("sample_id", sample_id)
        tile.setdefault("split", split)
        tile.setdefault("original_height", original_height)
        tile.setdefault("original_width", original_width)
        tile.setdefault("padded_height", padded_height)
        tile.setdefault("padded_width", padded_width)
        tile.setdefault("tile_size", tile_size)
        tile.setdefault("stride", stride)
        tile.setdefault("overlap", overlap)
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "split": split,
        "original_height": original_height,
        "original_width": original_width,
        "padded_height": padded_height,
        "padded_width": padded_width,
        "tile_size": tile_size,
        "stride": stride,
        "overlap": overlap,
        "tiles": tiles,
    }


def _tile(
    tile_id: str,
    y: int,
    x: int,
    *,
    row: int = 0,
    col: int = 0,
) -> dict:
    return {
        "tile_id": tile_id,
        "y": y,
        "x": x,
        "row": row,
        "col": col,
    }


def _uniform_tile(value: int, size: int) -> np.ndarray:
    return np.full((size, size), value, dtype=np.uint8)


def _uniform_tensor(value: float, size: int, channels: int = 3) -> np.ndarray:
    return np.full((size, size, channels), value, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Exact no-overlap identity
# ---------------------------------------------------------------------------


def test_no_overlap_identity() -> None:
    # 6x6, tile 3, stride 3 -> 4 non-overlapping tiles (0,0),(0,3),(3,0),(3,3).
    # Give each tile a distinct uniform label; the reconstruction must equal
    # the concatenation of those tiles (identity, no blending).
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__row0_col0_y0_x0", y=0, x=0),
            _tile("a__row0_col1_y0_x3", y=0, x=3, row=0, col=1),
            _tile("a__row1_col0_y3_x0", y=3, x=0, row=1, col=0),
            _tile("a__row1_col1_y3_x3", y=3, x=3, row=1, col=1),
        ],
    )
    predictions = {
        "a__row0_col0_y0_x0": _uniform_tile(1, 3),
        "a__row0_col1_y0_x3": _uniform_tile(2, 3),
        "a__row1_col0_y3_x0": _uniform_tile(3, 3),
        "a__row1_col1_y3_x3": _uniform_tile(4, 3),
    }
    result, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")

    assert result.shape == (6, 6)
    assert report.ok
    assert report.contributing_tiles == 4
    assert report.uncovered_pixels == 0
    # Top-left 3x3 block is class 1, top-right 3x3 is class 2, etc.
    assert (result[:3, :3] == 1).all()
    assert (result[:3, 3:] == 2).all()
    assert (result[3:, :3] == 3).all()
    assert (result[3:, 3:] == 4).all()


# ---------------------------------------------------------------------------
# 2. 50% overlap averaging
# ---------------------------------------------------------------------------


def test_overlap_averaging_uniform() -> None:
    # 6x6, tile 4, stride 2 (50% overlap) -> positions [0,2,4] on each axis
    # after padding to 8x8. Give every tile the same constant value; the
    # weighted average must equal that value on every covered pixel.
    manifest = _make_manifest(
        tile_size=4,
        stride=2,
        overlap=0.5,
        padded_height=8,
        padded_width=8,
        tiles=[
            _tile(f"a__y{y}_x{x}", y=y, x=x)
            for y in (0, 2, 4)
            for x in (0, 2, 4)
        ],
    )
    predictions = {t["tile_id"]: _uniform_tensor(2.0, 4, channels=3) for t in manifest["tiles"]}
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="average"
    )

    assert result.shape == (6, 6, 3)
    assert report.ok
    assert report.contributing_tiles == 9
    # Every pixel in the original region is covered; the average of nine
    # identical constant values is that value.
    assert np.allclose(result, 2.0)
    assert report.uncovered_pixels == 0


# ---------------------------------------------------------------------------
# 3. Class-mask majority voting
# ---------------------------------------------------------------------------


def test_majority_voting_tie_breaks_to_lower_index() -> None:
    # 6x6, tile 3, stride 1 -> 4x4 = 16 overlapping tiles. The tile at
    # (row=0, col=0) is all class 2; every other tile is all class 1.
    #
    # A pixel (py, px) is covered by tile (y_t, x_t) iff
    #   y_t <= py <= y_t+2  AND  x_t <= px <= x_t+2.
    #
    # The only pixel covered exclusively by tile (0,0) and no other tile is
    # (0, 0)  (py=0 forces y_t=0; px=0 forces x_t=0).  Every other pixel in
    # the 3x3 region of tile (0,0) is ALSO covered by at least one class-1
    # tile, so class 1 wins (either by majority or by the lowest-index
    # tie-break).  Pixels outside the 3x3 region are covered only by
    # class-1 tiles.
    #
    # Expected: result[0,0] == 2, everything else == 1.
    tiles = []
    for row in range(4):
        for col in range(4):
            tiles.append(_tile(f"a__r{row}_c{col}", y=row, x=col, row=row, col=col))
    manifest = _make_manifest(tile_size=3, stride=1, tiles=tiles)
    predictions = {t["tile_id"]: _uniform_tile(1, 3) for t in tiles}
    predictions["a__r0_c0"] = _uniform_tile(2, 3)

    result, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")

    assert result.shape == (6, 6)
    assert report.ok
    assert result[0, 0] == 2
    # All other pixels: class 1 (either sole cover or majority/tie-break).
    others = result.copy()
    others[0, 0] = 1  # neutralise the pixel we already asserted on
    assert (others == 1).all()


# ---------------------------------------------------------------------------
# 4. Padding removal
# ---------------------------------------------------------------------------


def test_padding_removal_output_is_original_dims() -> None:
    # 5x4 source padded to 8x8 (tile 4, stride 4 -> 2x2 = 4 tiles). The
    # output must be exactly (5, 4) — the padding region is removed.
    manifest = _make_manifest(
        original_height=5,
        original_width=4,
        padded_height=8,
        padded_width=8,
        tile_size=4,
        stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),
            _tile("a__y4_x0", y=4, x=0),
            _tile("a__y4_x4", y=4, x=4),
        ],
    )
    predictions = {t["tile_id"]: _uniform_tile(7, 4) for t in manifest["tiles"]}
    result, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")

    assert result.shape == (5, 4)
    assert report.output_shape == (5, 4)
    assert report.padding_removed_height == 3
    assert report.padding_removed_width == 4
    assert (result == 7).all()


# ---------------------------------------------------------------------------
# 5. Uncovered pixels
# ---------------------------------------------------------------------------


def test_uncovered_pixels_resolve_to_background() -> None:
    # 6x6, tile 3, stride 3 -> 4 tiles. Drop the top-right tile so the top-
    # right 3x3 region of the original is uncovered. Uncovered pixels resolve
    # to 0 (background) in vote mode.
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y3_x0", y=3, x=0),
            _tile("a__y3_x3", y=3, x=3),
        ],
    )
    predictions = {t["tile_id"]: _uniform_tile(9, 3) for t in manifest["tiles"]}
    result, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")

    assert result.shape == (6, 6)
    assert (result[:3, :3] == 9).all()
    assert (result[3:, :] == 9).all()
    # The uncovered top-right 3x3 region is background 0.
    assert (result[:3, 3:] == 0).all()
    assert report.uncovered_pixels == 9  # 3x3
    assert report.overlap_weighted_pixels == 27  # 36 - 9


# ---------------------------------------------------------------------------
# 6. Missing tile
# ---------------------------------------------------------------------------


def test_missing_tile_strict_raises() -> None:
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x3", y=0, x=3),
        ],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 3)}  # a__y0_x3 missing
    with pytest.raises(ReconstructionError, match="missing predictions"):
        reconstruct_predictions(manifest, predictions, blend_mode="vote", strict=True)


def test_missing_tile_lenient_reports() -> None:
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x3", y=0, x=3),
        ],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 3)}
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="vote", strict=False
    )
    assert not report.ok
    assert "a__y0_x3" in report.missing_tiles
    assert report.contributing_tiles == 1
    # The covered region still reconstructs; the uncovered top-right is 0.
    assert (result[:3, :3] == 1).all()
    assert (result[:3, 3:] == 0).all()


# ---------------------------------------------------------------------------
# 7. Duplicate tile ID
# ---------------------------------------------------------------------------


def test_duplicate_tile_id_detected() -> None:
    # Two tiles claim the same tile_id. The first occurrence is used; the
    # duplicate is reported.
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x0", y=0, x=3),  # duplicate ID, different position
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(1, 3),
    }
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="vote", strict=False
    )
    assert not report.ok
    assert "a__y0_x0" in report.duplicate_tiles
    # The first occurrence (y=0, x=0) wins; the duplicate's window is unused.
    assert (result[:3, :3] == 1).all()


def test_duplicate_tile_id_strict_raises() -> None:
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x0", y=0, x=3),
        ],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 3)}
    with pytest.raises(ReconstructionError, match="duplicate"):
        reconstruct_predictions(manifest, predictions, blend_mode="vote", strict=True)


# ---------------------------------------------------------------------------
# 8. Incompatible dimensions
# ---------------------------------------------------------------------------


def test_incompatible_tile_dimensions() -> None:
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    # The prediction is 2x2, not the manifest's 3x3.
    predictions = {"a__y0_x0": np.full((2, 2), 1, dtype=np.uint8)}
    with pytest.raises(ReconstructionError, match="shape"):
        reconstruct_predictions(manifest, predictions, blend_mode="vote")


def test_incompatible_rank() -> None:
    # One tile is 2D (mask), the other is 3D (logits) — incompatible.
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x3", y=0, x=3),
        ],
    )
    predictions = {
        "a__y0_x0": np.full((3, 3), 1, dtype=np.uint8),  # 2D
        "a__y0_x3": np.full((3, 3, 3), 1.0, dtype=np.float32),  # 3D
    }
    with pytest.raises(ReconstructionError):
        reconstruct_predictions(manifest, predictions, blend_mode="average")


# ---------------------------------------------------------------------------
# 9. Incompatible class range
# ---------------------------------------------------------------------------


def test_incompatible_class_range_strict() -> None:
    # One tile contains class 9; class_range is [0, 5] (ignore 255 excluded).
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x3", y=0, x=3),
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(1, 3),
        "a__y0_x3": _uniform_tile(9, 3),  # outside [0, 5]
    }
    with pytest.raises(ReconstructionError, match="class_range"):
        reconstruct_predictions(
            manifest,
            predictions,
            blend_mode="vote",
            class_range=(0, 5),
            strict=True,
        )


def test_incompatible_class_range_lenient() -> None:
    manifest = _make_manifest(
        tile_size=3,
        stride=3,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x3", y=0, x=3),
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(1, 3),
        "a__y0_x3": _uniform_tile(9, 3),
    }
    result, report = reconstruct_predictions(
        manifest,
        predictions,
        blend_mode="vote",
        class_range=(0, 5),
        strict=False,
    )
    assert not report.ok
    assert any("class_range" in e for e in report.errors)
    # The offending tile is skipped; only the first tile contributes.
    assert (result[:3, :3] == 1).all()
    assert (result[:3, 3:] == 0).all()


# ---------------------------------------------------------------------------
# 10. Determinism
# ---------------------------------------------------------------------------


def test_determinism() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=2,
        overlap=0.5,
        padded_height=8,
        padded_width=8,
        tiles=[
            _tile(f"a__y{y}_x{x}", y=y, x=x) for y in (0, 2, 4) for x in (0, 2, 4)
        ],
    )
    rng = np.random.default_rng(42)
    predictions = {
        t["tile_id"]: rng.integers(0, 3, size=(4, 4), dtype=np.uint8)
        for t in manifest["tiles"]
    }
    r1, rep1 = reconstruct_predictions(manifest, predictions, blend_mode="vote")
    r2, rep2 = reconstruct_predictions(manifest, predictions, blend_mode="vote")
    assert np.array_equal(r1, r2)
    assert rep1.to_dict() == rep2.to_dict()
    assert rep1.sample_id == rep2.sample_id
    assert rep1.output_shape == rep2.output_shape

    # Average mode is deterministic too.
    tensor_predictions = {
        t["tile_id"]: rng.random((4, 4, 3)).astype(np.float32)
        for t in manifest["tiles"]
    }
    a1, _ = reconstruct_predictions(manifest, tensor_predictions, blend_mode="average")
    a2, _ = reconstruct_predictions(manifest, tensor_predictions, blend_mode="average")
    assert np.array_equal(a1, a2)


# ---------------------------------------------------------------------------
# 11. Ignore-label behaviour
# ---------------------------------------------------------------------------


def test_ignore_label_all_ignore_resolves_to_ignore() -> None:
    # A single tile whose entire window is the ignore value (255). The
    # reconstructed pixels must be 255 (no class votes, ignore votes present).
    manifest = _make_manifest(
        original_height=4,
        original_width=4,
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": np.full((4, 4), 255, dtype=np.uint8)}
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="vote", ignore_value=255
    )
    assert (result == 255).all()
    assert report.ignore_value == 255


def test_ignore_label_mixed_with_class() -> None:
    # Two overlapping tiles on a 6x6 canvas: the top-left (0,0) is all class 3,
    # the bottom-right (2,2) is all ignore (255). Both are 4x4.
    #   class-3 tile: rows 0-3, cols 0-3
    #   ignore tile:  rows 2-5, cols 2-5
    #   overlap:      rows 2-3, cols 2-3  (class 3 wins over ignore)
    manifest = _make_manifest(
        original_height=6,
        original_width=6,
        tile_size=4,
        stride=2,
        overlap=0.5,
        padded_height=6,
        padded_width=6,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y2_x2", y=2, x=2),
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(3, 4),
        "a__y2_x2": np.full((4, 4), 255, dtype=np.uint8),
    }
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="vote", ignore_value=255
    )
    # Top-left 2x2: covered only by the class-3 tile.
    assert (result[:2, :2] == 3).all()
    # Overlap region (rows 2-3, cols 2-3): class 3 wins over ignore.
    assert (result[2:4, 2:4] == 3).all()
    # Top-right band (rows 0-1, cols 4-5): covered by neither tile -> 0.
    assert (result[:2, 4:] == 0).all()
    # Bottom-left band (rows 4-5, cols 0-1): covered by neither tile -> 0.
    assert (result[4:, :2] == 0).all()
    # Bottom-right 2x2 (rows 4-5, cols 4-5): covered only by the ignore tile.
    assert (result[4:, 4:] == 255).all()
    # Top band (rows 0-1, cols 2-3): class-3 only.
    assert (result[:2, 2:4] == 3).all()
    # Left band (rows 2-3, cols 0-1): class-3 only.
    assert (result[2:4, :2] == 3).all()
    # Right band (rows 2-3, cols 4-5): ignore only.
    assert (result[2:4, 4:] == 255).all()
    # Bottom band (rows 4-5, cols 2-3): ignore only.
    assert (result[4:, 2:4] == 255).all()


def test_ignore_label_custom_value() -> None:
    # A custom ignore value (e.g. 254) is honoured.
    manifest = _make_manifest(
        original_height=4,
        original_width=4,
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": np.full((4, 4), 254, dtype=np.uint8)}
    result, _ = reconstruct_predictions(
        manifest, predictions, blend_mode="vote", ignore_value=254
    )
    assert (result == 254).all()


# ---------------------------------------------------------------------------
# Multiple samples
# ---------------------------------------------------------------------------


def test_reconstruct_dataset_multiple_samples() -> None:
    # Two samples, each with one tile. reconstruct_dataset returns one
    # (array, report) per sample, in manifest order.
    manifest = _make_manifest(
        original_height=4,
        original_width=4,
        tile_size=4,
        stride=4,
        tiles=[
            {**_tile("a__y0_x0", y=0, x=0), "sample_id": "a", "split": "train"},
            {**_tile("b__y0_x0", y=0, x=0), "sample_id": "b", "split": "val"},
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(1, 4),
        "b__y0_x0": _uniform_tile(2, 4),
    }
    results = reconstruct_dataset(manifest, predictions, blend_mode="vote")
    assert len(results) == 2
    (arr_a, rep_a), (arr_b, rep_b) = results
    assert rep_a.sample_id == "a"
    assert rep_a.split == "train"
    assert rep_b.sample_id == "b"
    assert rep_b.split == "val"
    assert (arr_a == 1).all()
    assert (arr_b == 2).all()


# ---------------------------------------------------------------------------
# Saving and reporting
# ---------------------------------------------------------------------------


def test_save_reconstruction_mask(tmp_path: Path) -> None:
    manifest = _make_manifest(
        original_height=4,
        original_width=4,
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": _uniform_tile(5, 4)}
    result, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")
    out = save_reconstruction(
        result, tmp_path, "a", "train", kind="mask", report=report
    )
    assert out.is_file()
    with Image.open(out) as image:
        assert image.size == (4, 4)
        assert (np.asarray(image, dtype=np.uint8) == 5).all()
    report_path = out.parent / RECONSTRUCTION_MANIFEST_NAME
    assert report_path.is_file()
    payload = json.loads(report_path.read_text())
    assert payload["sample_id"] == "a"
    assert payload["ok"] is True


def test_save_reconstruction_tensor(tmp_path: Path) -> None:
    array = np.arange(24, dtype=np.float32).reshape(4, 6)
    out = save_reconstruction(array, tmp_path, "a", "train", kind="tensor")
    assert out.is_file()
    loaded = np.load(out)
    assert np.array_equal(loaded, array)


def test_write_reconstruction_report(tmp_path: Path) -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 4)}
    _, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")
    path = write_reconstruction_report(report, tmp_path / "rep.json")
    assert path.is_file()
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == RECONSTRUCTION_SCHEMA_VERSION
    assert payload["sample_id"] == "a"
    assert payload["blend_mode"] == "vote"
    assert payload["contributing_tiles"] == 1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_empty_manifest_raises() -> None:
    with pytest.raises(ReconstructionError, match="no tiles"):
        reconstruct_predictions({"tiles": []}, {}, blend_mode="vote")


def test_no_predictions_raises() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    with pytest.raises(ReconstructionError, match="missing predictions"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_bad_blend_mode() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 4)}
    with pytest.raises(ReconstructionError, match="blend_mode"):
        reconstruct_predictions(manifest, predictions, blend_mode="median")


def test_bad_ignore_value() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 4)}
    with pytest.raises(ReconstructionError, match="ignore_value"):
        reconstruct_predictions(manifest, predictions, ignore_value=300)
    with pytest.raises(ReconstructionError, match="ignore_value"):
        reconstruct_predictions(manifest, predictions, ignore_value=-1)


def test_bad_class_range() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 4)}
    with pytest.raises(ReconstructionError, match="class_range"):
        reconstruct_predictions(manifest, predictions, class_range=(5, 1))


def test_bad_weights_length() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=2,
        overlap=0.5,
        padded_height=8,
        padded_width=8,
        tiles=[
            _tile(f"a__y{y}_x{x}", y=y, x=x) for y in (0, 2, 4) for x in (0, 2, 4)
        ],
    )
    predictions = {t["tile_id"]: _uniform_tensor(1.0, 4, channels=1) for t in manifest["tiles"]}
    with pytest.raises(ReconstructionError, match="weights"):
        reconstruct_predictions(
            manifest,
            predictions,
            blend_mode="average",
            weights=[1.0, 1.0],  # wrong length
        )


def test_average_weights_applied() -> None:
    # Two non-overlapping tiles; weight the first 3x and the second 1x. The
    # weighted average in each region must reflect the ratio.
    manifest = _make_manifest(
        original_height=4,
        original_width=8,
        tile_size=4,
        stride=4,
        padded_height=4,
        padded_width=8,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),
        ],
    )
    predictions = {
        "a__y0_x0": np.full((4, 4, 1), 1.0, dtype=np.float32),
        "a__y0_x4": np.full((4, 4, 1), 3.0, dtype=np.float32),
    }
    # No overlap -> the average in each tile's region equals its own value
    # (the weight cancels in the weighted average). This is a sanity check
    # that the weighting machinery runs without error.
    result, report = reconstruct_predictions(
        manifest,
        predictions,
        blend_mode="average",
        weights={"a__y0_x0": 3.0, "a__y0_x4": 1.0},
    )
    assert result.shape == (4, 8)
    assert np.allclose(result[:, :4], 1.0)
    assert np.allclose(result[:, 4:], 3.0)


# ---------------------------------------------------------------------------
# Average-mode rank handling (2D single-channel vs 3D multi-channel)
# ---------------------------------------------------------------------------


def test_average_2d_single_channel_accepted() -> None:
    # Regression: a valid (tile_size, tile_size) 2D prediction must be accepted
    # in average mode (single-channel logit/probability map). Previously this
    # raised ReconstructionError because _as_array validated only against the
    # 3D expected shape.
    manifest = _make_manifest(
        original_height=4,
        original_width=8,
        tile_size=4,
        stride=4,
        padded_height=4,
        padded_width=8,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),
        ],
    )
    predictions = {
        # 2D (tile_size, tile_size) single-channel predictions.
        "a__y0_x0": np.full((4, 4), 1.0, dtype=np.float32),
        "a__y0_x4": np.full((4, 4), 3.0, dtype=np.float32),
    }
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="average"
    )
    assert report.ok
    # Single-channel output is squeezed to 2D (H, W).
    assert result.shape == (4, 8)
    assert np.allclose(result[:, :4], 1.0)
    assert np.allclose(result[:, 4:], 3.0)


def test_average_2d_single_channel_overlap() -> None:
    # A 2D single-channel prediction over overlapping tiles blends correctly.
    # 6x6, tile 4, stride 2 (50% overlap) -> positions [0,2,4] after padding to 8.
    manifest = _make_manifest(
        tile_size=4,
        stride=2,
        overlap=0.5,
        padded_height=8,
        padded_width=8,
        tiles=[
            _tile(f"a__y{y}_x{x}", y=y, x=x) for y in (0, 2, 4) for x in (0, 2, 4)
        ],
    )
    # 2D (4, 4) single-channel predictions, all the same constant value.
    predictions = {
        t["tile_id"]: np.full((4, 4), 2.5, dtype=np.float32) for t in manifest["tiles"]
    }
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="average"
    )
    assert report.ok
    assert result.shape == (6, 6)
    assert np.allclose(result, 2.5)
    assert report.uncovered_pixels == 0


def test_average_3d_multi_channel_preserved() -> None:
    # A 3D (tile_size, tile_size, C) prediction with C > 1 must be preserved
    # (output keeps the channel axis and is NOT squeezed to 2D).
    manifest = _make_manifest(
        original_height=4,
        original_width=8,
        tile_size=4,
        stride=4,
        padded_height=4,
        padded_width=8,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),
        ],
    )
    predictions = {
        "a__y0_x0": np.full((4, 4, 3), 1.0, dtype=np.float32),
        "a__y0_x4": np.full((4, 4, 3), 3.0, dtype=np.float32),
    }
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="average"
    )
    assert report.ok
    # Multi-channel output keeps the channel axis: (H, W, C).
    assert result.shape == (4, 8, 3)
    assert np.allclose(result[:, :4], 1.0)
    assert np.allclose(result[:, 4:], 3.0)


def test_average_2d_wrong_shape_rejected() -> None:
    # A 2D prediction whose spatial extent does not match the tile size is
    # still rejected (strict shape/rank validation is preserved).
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": np.full((3, 3), 1.0, dtype=np.float32)}
    with pytest.raises(ReconstructionError, match="shape"):
        reconstruct_predictions(manifest, predictions, blend_mode="average")


def test_average_mixed_2d_and_3d_multi_rejected() -> None:
    # A 2D (single-channel) tile mixed with a 3D multi-channel (C>1) tile is
    # incompatible: the 2D tile only expands to (H, W, 1), which does not match
    # the (H, W, 3) expected shape.
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        padded_height=4,
        padded_width=8,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),
        ],
    )
    predictions = {
        "a__y0_x0": np.full((4, 4), 1.0, dtype=np.float32),  # 2D -> (4,4,1)
        "a__y0_x4": np.full((4, 4, 3), 3.0, dtype=np.float32),  # 3D -> (4,4,3)
    }
    with pytest.raises(ReconstructionError):
        reconstruct_predictions(manifest, predictions, blend_mode="average")


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_exports_available() -> None:
    import aerial_seg_lab
    import aerial_seg_lab.data

    for name in (
        "reconstruct_predictions",
        "reconstruct_dataset",
        "save_reconstruction",
        "write_reconstruction_report",
        "ReconstructionError",
        "ReconstructionReport",
        "RECONSTRUCTION_SCHEMA_VERSION",
        "RECONSTRUCTION_MANIFEST_NAME",
    ):
        assert hasattr(aerial_seg_lab, name)
        assert hasattr(aerial_seg_lab.data, name)
        assert name in aerial_seg_lab.__all__
        assert name in aerial_seg_lab.data.__all__


def test_report_is_reconstruction_report_instance() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    predictions = {"a__y0_x0": _uniform_tile(1, 4)}
    _, report = reconstruct_predictions(manifest, predictions, blend_mode="vote")
    assert isinstance(report, ReconstructionReport)
    assert report.schema_version == RECONSTRUCTION_SCHEMA_VERSION
    assert report.ok


def test_out_of_bounds_coordinate_reported() -> None:
    # A tile whose window extends beyond the padded canvas.
    manifest = _make_manifest(
        original_height=4,
        original_width=4,
        padded_height=4,
        padded_width=4,
        tile_size=4,
        stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),  # x=4 + 4 = 8 > padded_width 4
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(1, 4),
        "a__y0_x4": _uniform_tile(2, 4),
    }
    result, report = reconstruct_predictions(
        manifest, predictions, blend_mode="vote", strict=False
    )
    assert not report.ok
    assert any("out-of-bounds" in e for e in report.errors)


def test_out_of_bounds_strict_raises() -> None:
    manifest = _make_manifest(
        original_height=4,
        original_width=4,
        padded_height=4,
        padded_width=4,
        tile_size=4,
        stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            _tile("a__y0_x4", y=0, x=4),
        ],
    )
    predictions = {
        "a__y0_x0": _uniform_tile(1, 4),
        "a__y0_x4": _uniform_tile(2, 4),
    }
    with pytest.raises(ReconstructionError, match="out-of-bounds"):
        reconstruct_predictions(manifest, predictions, blend_mode="vote", strict=True)


# ---------------------------------------------------------------------------
# Issue 2: malformed manifests raise ReconstructionError
# ---------------------------------------------------------------------------


def test_manifest_missing_tile_id_raises() -> None:
    manifest = _make_manifest(
        tile_size=4,
        stride=4,
        tiles=[{"y": 0, "x": 0, "sample_id": "a", "split": "train",
                "original_height": 4, "original_width": 4,
                "padded_height": 4, "padded_width": 4,
                "tile_size": 4, "stride": 4}],
    )
    with pytest.raises(ReconstructionError, match="missing required field"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_missing_sample_id_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[{
            "tile_id": "a__y0_x0", "y": 0, "x": 0,
            "split": "train",
            "original_height": 4, "original_width": 4,
            "padded_height": 4, "padded_width": 4,
            "tile_size": 4, "stride": 4,
        }],
    )
    # Remove sample_id after _make_manifest setdefaults it
    del manifest["tiles"][0]["sample_id"]
    with pytest.raises(ReconstructionError, match="missing required field"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_missing_y_raises() -> None:
    tile = _tile("a__y0_x0", y=0, x=0)
    del tile["y"]
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[tile],
    )
    with pytest.raises(ReconstructionError, match="missing required field"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_non_integer_y_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[{**_tile("a__y0_x0", y=0, x=0), "y": 1.5}],
    )
    with pytest.raises(ReconstructionError, match="integer"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_non_integer_tile_size_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[{**_tile("a__y0_x0", y=0, x=0), "tile_size": "4"}],
    )
    with pytest.raises(ReconstructionError, match="integer"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_non_string_sample_id_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[{**_tile("a__y0_x0", y=0, x=0), "sample_id": 42}],
    )
    with pytest.raises(ReconstructionError, match="string"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_negative_y_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[{**_tile("a__y0_x0", y=0, x=0), "y": -1}],
    )
    with pytest.raises(ReconstructionError, match="non-negative"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


def test_manifest_padded_smaller_than_original_raises() -> None:
    manifest = _make_manifest(
        original_height=8,
        original_width=8,
        padded_height=4,
        padded_width=4,
        tile_size=4, stride=4,
        tiles=[_tile("a__y0_x0", y=0, x=0)],
    )
    with pytest.raises(ReconstructionError, match="padded"):
        reconstruct_predictions(manifest, {"a__y0_x0": _uniform_tile(1, 4)}, blend_mode="vote")


# ---------------------------------------------------------------------------
# Issue 3: per-tile consistency validation
# ---------------------------------------------------------------------------


def test_inconsistent_tile_size_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("a__y0_x4", y=0, x=4), "tile_size": 3},
        ],
    )
    with pytest.raises(ReconstructionError, match="tile_size"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_inconsistent_original_height_raises() -> None:
    manifest = _make_manifest(
        original_height=6,
        padded_height=8, padded_width=8,
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("a__y0_x4", y=0, x=4), "original_height": 4},
        ],
    )
    with pytest.raises(ReconstructionError, match="original_height"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_inconsistent_sample_id_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("b__y0_x4", y=0, x=4), "sample_id": "b"},
        ],
    )
    with pytest.raises(ReconstructionError, match="sample_id"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_inconsistent_split_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("a__y0_x4", y=0, x=4), "split": "val"},
        ],
    )
    with pytest.raises(ReconstructionError, match="split"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_inconsistent_padded_height_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("a__y0_x4", y=0, x=4), "padded_height": 12},
        ],
    )
    with pytest.raises(ReconstructionError, match="padded_height"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_inconsistent_stride_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("a__y0_x4", y=0, x=4), "stride": 2},
        ],
    )
    with pytest.raises(ReconstructionError, match="stride"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


def test_inconsistent_original_width_raises() -> None:
    manifest = _make_manifest(
        tile_size=4, stride=4,
        tiles=[
            _tile("a__y0_x0", y=0, x=0),
            {**_tile("a__y0_x4", y=0, x=4), "original_width": 8},
        ],
    )
    with pytest.raises(ReconstructionError, match="original_width"):
        reconstruct_predictions(manifest, {}, blend_mode="vote")


# ---------------------------------------------------------------------------
# Issue 4: save_reconstruction path-traversal protection
# ---------------------------------------------------------------------------


def test_save_reconstruction_dotdot_sample_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="sample_id"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "..", "train")


def test_save_reconstruction_slash_sample_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="sample_id"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "a/b", "train")


def test_save_reconstruction_backslash_sample_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="sample_id"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "a\\b", "train")


def test_save_reconstruction_empty_sample_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="sample_id"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "", "train")


def test_save_reconstruction_dotdot_split_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="split"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "a", "..")


def test_save_reconstruction_slash_split_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="split"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "a", "../etc")


def test_save_reconstruction_absolute_path_split_raises(tmp_path: Path) -> None:
    with pytest.raises(ReconstructionError, match="split"):
        save_reconstruction(np.zeros((2, 2), dtype=np.uint8), tmp_path, "a", "/etc/passwd")


def test_save_reconstruction_valid_ids_still_work(tmp_path: Path) -> None:
    """Sanity: valid simple identifiers are still accepted."""
    out = save_reconstruction(
        np.zeros((2, 2), dtype=np.uint8), tmp_path, "my_sample", "train"
    )
    assert out.is_file()
    assert str(out).startswith(str(tmp_path))
