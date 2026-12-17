"""Tests for the large-image tiling service (Milestone 4A).

These tests exercise :func:`aerial_seg_lab.data.tiling.tile_dataset` against
synthetic folder datasets written under ``tmp_path``. They verify the DLR
compatibility semantics (square tiles, fractional overlap -> integer stride,
explicit stride, right/bottom padding, zero image padding, 255 mask ignore
padding, identical image/mask windows) and the new guarantees (deterministic
tile IDs with coordinates, deterministic manifests, split preservation,
small-image behaviour, invalid parameters, and source-group isolation).

Only Pillow, NumPy and the standard library are used (no torch/cv2/rasterio).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.data import (
    MANIFEST_FILE_NAME,
    TilingError,
    TilingReport,
    tile_dataset,
    read_tile_manifest,
)


# ---------------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------------


def _write_image(path: Path, height: int, width: int, *, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path, format="PNG")


def _write_mask(path: Path, height: int, width: int, *, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1000)
    array = rng.integers(0, 4, size=(height, width), dtype=np.uint8)
    Image.fromarray(array, mode="L").save(path, format="PNG")


def _build_dataset(
    root: Path,
    *,
    height: int = 6,
    width: int = 5,
    samples: tuple[str, ...] = ("a", "b"),
    splits: tuple[str, ...] = ("train", "val"),
    labeled: bool = True,
) -> Path:
    for split in splits:
        for index, sample in enumerate(samples):
            _write_image(root / "images" / split / f"{sample}.png", height, width, seed=index)
            if labeled:
                _write_mask(root / "masks" / split / f"{sample}.png", height, width, seed=index)
    return root


# ---------------------------------------------------------------------------
# Exact no-overlap tiling
# ---------------------------------------------------------------------------


class TestNoOverlapTiling:
    def test_exact_grid_divisible_dimensions(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6, samples=("a",), splits=("train",))
        report = tile_dataset(root, tile_size=3, output_root=tmp_path / "out")

        # 6x6, tile 3, stride 3 -> 2x2 = 4 tiles for the single sample.
        assert report.ok
        assert report.tile_count == 4
        per_sample = [t for t in report.tiles if t.split == "train"]
        assert len(per_sample) == 4
        # The 4 origin coordinates, row-major.
        assert [(t.row, t.col, t.y, t.x) for t in per_sample] == [
            (0, 0, 0, 0),
            (0, 1, 0, 3),
            (1, 0, 3, 0),
            (1, 1, 3, 3),
        ]
        assert report.stride == 3
        assert report.overlap is None

    def test_each_tile_is_written(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6, samples=("a",), splits=("train",))
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)

        for tile in report.tiles:
            assert (out / tile.tile_image).is_file()
            assert (out / tile.tile_mask).is_file()
            with Image.open(out / tile.tile_image) as image:
                assert image.size == (3, 3)


# ---------------------------------------------------------------------------
# 50% overlap
# ---------------------------------------------------------------------------


class TestOverlapTiling:
    def test_fractional_overlap_to_stride(self, tmp_path: Path) -> None:
        # tile 4, overlap 0.5 -> stride int(4*0.5)=2 (DLR-compatible).
        root = _build_dataset(tmp_path / "ds", height=6, width=6, samples=("a",), splits=("train",))
        report = tile_dataset(root, tile_size=4, overlap=0.5, output_root=tmp_path / "out")

        assert report.stride == 2
        assert report.overlap == 0.5
        # Padded to 8x8; positions range(0, 8-4+1, 2) = [0, 2, 4] -> 3x3 = 9 tiles.
        assert len([t for t in report.tiles if t.split == "train"]) == 9

    def test_explicit_stride(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6, samples=("a",), splits=("train",))
        report = tile_dataset(root, tile_size=4, stride=2, output_root=tmp_path / "out")
        assert report.stride == 2
        assert report.overlap is None
        assert len([t for t in report.tiles if t.split == "train"]) == 9

    def test_zero_overlap_equivalent_to_no_overlap(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6, samples=("a",), splits=("train",))
        a = tile_dataset(root, tile_size=3, output_root=tmp_path / "a")
        b = tile_dataset(root, tile_size=3, overlap=0.0, output_root=tmp_path / "b")
        assert a.tile_count == b.tile_count == 4
        assert a.stride == b.stride == 3
        # Explicit stride equal to tile size is the same as no overlap.
        c = tile_dataset(root, tile_size=3, stride=3, output_root=tmp_path / "c")
        assert c.tile_count == 4


# ---------------------------------------------------------------------------
# Non-divisible dimensions + padding
# ---------------------------------------------------------------------------


class TestPadding:
    def test_right_bottom_padding_to_multiple(self, tmp_path: Path) -> None:
        # 6x5, tile 4 -> pad width 5->8 (right), height 6 stays 6.
        root = _build_dataset(tmp_path / "ds", height=6, width=5)
        report = tile_dataset(root, tile_size=4, output_root=tmp_path / "out")
        assert report.tiles[0].original_height == 6
        assert report.tiles[0].original_width == 5
        assert report.tiles[0].padded_height == 8
        assert report.tiles[0].padded_width == 8

    def test_image_zero_padding(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        (root / "images" / "train").mkdir(parents=True)
        # A solid red 2x5 image; tile 2 -> pad width 5->6, so the rightmost
        # column is the zero pad value.
        Image.fromarray(
            np.full((2, 5, 3), (255, 0, 0), dtype=np.uint8), mode="RGB"
        ).save(root / "images" / "train" / "a.png")
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=2, image_pad_value=0, output_root=out)

        a_tiles = [t for t in report.tiles if t.sample_id == "a" and t.col == 2]
        assert a_tiles, "expected a tile in column 2 for the padded sample"
        with Image.open(out / a_tiles[0].tile_image) as image:
            array = np.asarray(image, dtype=np.uint8)
        assert array.shape == (2, 2, 3)
        # Last column must be the zero pad value.
        assert (array[:, -1] == 0).all()
        # First column keeps the red source pixels.
        assert (array[:, 0] == (255, 0, 0)).all()

    def test_mask_ignore_padding(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        Image.fromarray(
            np.full((2, 5, 3), (0, 0, 0), dtype=np.uint8), mode="RGB"
        ).save(root / "images" / "train" / "a.png")
        # Mask 2x5, all class 1; padded column must become ignore value 255.
        Image.fromarray(np.full((2, 5), 1, dtype=np.uint8), mode="L").save(
            root / "masks" / "train" / "a.png"
        )
        out = tmp_path / "out"
        report = tile_dataset(
            root, tile_size=2, mask_pad_value=255, output_root=out
        )
        a_tile = [t for t in report.tiles if t.sample_id == "a" and t.col == 2][0]
        assert a_tile.mask_ignore_value == 255
        with Image.open(out / a_tile.tile_mask) as image:
            array = np.asarray(image, dtype=np.uint8)
        assert (array[:, -1] == 255).all()
        assert (array[:, 0] == 1).all()

    def test_custom_mask_pad_value_recorded(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=5, width=5)
        report = tile_dataset(root, tile_size=4, mask_pad_value=0, output_root=tmp_path / "out")
        assert report.mask_pad_value == 0
        assert all(t.mask_ignore_value == 0 for t in report.tiles)


# ---------------------------------------------------------------------------
# Image / mask alignment
# ---------------------------------------------------------------------------


class TestAlignment:
    def test_image_and_mask_tiles_share_window_and_shape(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=7, width=9)
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, overlap=0.5, output_root=out)

        for tile in report.tiles:
            with Image.open(out / tile.tile_image) as image, Image.open(
                out / tile.tile_mask
            ) as mask:
                assert image.size == mask.size == (4, 4)

    def test_mask_tile_matches_source_window(self, tmp_path: Path) -> None:
        # Build a mask with a known pixel pattern and confirm a tile's mask
        # equals the corresponding source window (no offset drift).
        root = tmp_path / "ds"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        h, w = 8, 8
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[5, 6] = 2  # inside the (4,4) window
        mask[1, 1] = 3  # inside the (0,0) window
        Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8), mode="RGB").save(
            root / "images" / "train" / "a.png"
        )
        Image.fromarray(mask, mode="L").save(root / "masks" / "train" / "a.png")
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)

        tile = [t for t in report.tiles if (t.y, t.x) == (4, 4)][0]
        with Image.open(out / tile.tile_mask) as image:
            array = np.asarray(image, dtype=np.uint8)
        # (5,6) maps to local (5-4, 6-4) = (1,2) -> value 2.
        assert array[1, 2] == 2
        # The (1,1) pixel is NOT in this window, so local (1,1) is background 0.
        assert array[1, 1] == 0

        top_tile = [t for t in report.tiles if (t.y, t.x) == (0, 0)][0]
        with Image.open(out / top_tile.tile_mask) as image:
            top = np.asarray(image, dtype=np.uint8)
        assert top[1, 1] == 3
        # (5,6) is not in the (0,0) window, so local (1,2) is background 0.
        assert top[1, 2] == 0

    def test_identical_windows_for_image_and_mask(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=9, width=7)
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, stride=3, output_root=out)
        # Same tile index -> identical tile file name for image and mask, and
        # both live under the same split directory.
        for tile in report.tiles:
            assert Path(tile.tile_image).name == Path(tile.tile_mask).name
            assert Path(tile.tile_image).parts[-2] == Path(tile.tile_mask).parts[-2]


# ---------------------------------------------------------------------------
# Tile coordinates and IDs
# ---------------------------------------------------------------------------


class TestTileIds:
    def test_tile_id_contains_id_row_col_coords(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=8, width=8)
        report = tile_dataset(root, tile_size=4, output_root=tmp_path / "out")
        tile = report.tiles[0]
        assert tile.sample_id in tile.tile_id
        assert f"row{tile.row}" in tile.tile_id
        assert f"col{tile.col}" in tile.tile_id
        assert f"y{tile.y}" in tile.tile_id
        assert f"x{tile.x}" in tile.tile_id
        assert tile.tile_id == f"a__row0_col0_y0_x0"

    def test_tile_ids_are_unique_within_a_split(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=8, width=8, samples=("a", "b", "c"))
        report = tile_dataset(root, tile_size=4, output_root=tmp_path / "out")
        ids = [t.tile_id for t in report.tiles if t.split == "train"]
        assert len(ids) == len(set(ids))

    def test_row_major_ordering(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=8, width=8, samples=("a",), splits=("train",))
        report = tile_dataset(root, tile_size=4, output_root=tmp_path / "out")
        coords = [(t.row, t.col) for t in report.tiles if t.split == "train"]
        assert coords == [(0, 0), (0, 1), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------
# Deterministic manifests
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_manifest_file_written_and_deterministic(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=7, width=5)
        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        r1 = tile_dataset(root, tile_size=4, overlap=0.5, output_root=out1)
        r2 = tile_dataset(root, tile_size=4, overlap=0.5, output_root=out2)

        manifest1 = out1 / MANIFEST_FILE_NAME
        manifest2 = out2 / MANIFEST_FILE_NAME
        assert manifest1.is_file() and manifest2.is_file()
        # Byte-identical manifests except the output_root field (which differs).
        data1 = json.loads(manifest1.read_text())
        data2 = json.loads(manifest2.read_text())
        data1.pop("output_root")
        data2.pop("output_root")
        assert data1 == data2

    def test_rerun_overwrites_and_is_stable(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6)
        out = tmp_path / "out"
        r1 = tile_dataset(root, tile_size=3, output_root=out)
        snapshot = json.loads((out / MANIFEST_FILE_NAME).read_text())
        r2 = tile_dataset(root, tile_size=3, output_root=out)
        assert r1.tile_count == r2.tile_count
        assert (out / MANIFEST_FILE_NAME).read_text() == json.dumps(
            snapshot, indent=2, sort_keys=True
        ) + "\n"

    def test_round_trip_read_tile_manifest(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6)
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        loaded = read_tile_manifest(out / MANIFEST_FILE_NAME)
        assert loaded == report.to_dict()

    def test_manifest_schema_keys(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=6)
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        # Tile-level record carries the per-tile fields.
        record = report.tiles[0].to_dict()
        for key in (
            "source_image",
            "split",
            "tile_image",
            "x",
            "y",
            "original_height",
            "original_width",
            "padded_height",
            "padded_width",
            "tile_height",
            "tile_width",
            "stride",
            "overlap",
            "image_pad_value",
            "mask_ignore_value",
        ):
            assert key in record
        # Report-level record carries the global transform parameters.
        payload = report.to_dict()
        for key in (
            "schema_version",
            "tile_size",
            "overlap",
            "stride",
            "image_pad_value",
            "mask_pad_value",
            "splits",
            "tiles",
        ):
            assert key in payload


# ---------------------------------------------------------------------------
# Split preservation
# ---------------------------------------------------------------------------


class TestSplitPreservation:
    def test_splits_preserved_in_report(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", splits=("train", "val", "test"))
        report = tile_dataset(root, tile_size=3, output_root=tmp_path / "out")
        assert report.splits == ("train", "val", "test")
        for split in ("train", "val", "test"):
            assert any(t.split == split for t in report.tiles)

    def test_tiles_written_under_their_split(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", splits=("train", "val"))
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        for tile in report.tiles:
            assert Path(tile.tile_image).parts[-2] == tile.split
            assert Path(tile.tile_image).parts[-3] == "images"

    def test_explicit_split_selection(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", splits=("train", "val", "test"))
        report = tile_dataset(
            root, tile_size=3, output_root=tmp_path / "out", splits=("val",)
        )
        assert report.splits == ("val",)
        assert all(t.split == "val" for t in report.tiles)


# ---------------------------------------------------------------------------
# Small-image behaviour
# ---------------------------------------------------------------------------


class TestSmallImages:
    def test_small_image_padded_to_one_tile_by_default(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=2, width=2)
        report = tile_dataset(root, tile_size=4, output_root=tmp_path / "out")
        assert report.ok
        # 2x2 padded to 4x4 -> exactly one tile per sample.
        assert len([t for t in report.tiles if t.split == "train"]) == 2  # 2 samples
        assert report.tiles[0].padded_height == 4
        assert report.tiles[0].padded_width == 4

    def test_small_image_rejected_when_requested(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=2, width=2)
        report = tile_dataset(
            root, tile_size=4, reject_small=True, output_root=tmp_path / "out"
        )
        assert not report.ok
        assert report.tile_count == 0
        assert any("small image rejected" in e for e in report.errors)

    def test_mixed_sizes_reject_only_small(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        # "small" 2x2 and "big" 8x8.
        Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8), mode="RGB").save(
            root / "images" / "train" / "small.png"
        )
        Image.fromarray(np.zeros((2, 2), dtype=np.uint8), mode="L").save(
            root / "masks" / "train" / "small.png"
        )
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8), mode="RGB").save(
            root / "images" / "train" / "big.png"
        )
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L").save(
            root / "masks" / "train" / "big.png"
        )
        report = tile_dataset(
            root, tile_size=4, reject_small=True, output_root=tmp_path / "out"
        )
        tiled = {t.sample_id for t in report.tiles}
        assert tiled == {"big"}
        assert any("small" in e for e in report.errors)


# ---------------------------------------------------------------------------
# Invalid parameters
# ---------------------------------------------------------------------------


class TestInvalidParameters:
    def test_tile_size_zero(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="tile_size"):
            tile_dataset(tmp_path / "ds", tile_size=0)

    def test_tile_size_non_integer(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="tile_size"):
            tile_dataset(tmp_path / "ds", tile_size=2.5)  # type: ignore[arg-type]

    def test_overlap_stride_both(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="one of"):
            tile_dataset(tmp_path / "ds", tile_size=4, overlap=0.5, stride=2)

    def test_overlap_out_of_range(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="overlap"):
            tile_dataset(tmp_path / "ds", tile_size=4, overlap=1.0)
        with pytest.raises(TilingError, match="overlap"):
            tile_dataset(tmp_path / "ds", tile_size=4, overlap=-0.1)

    def test_stride_too_large(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="stride"):
            tile_dataset(tmp_path / "ds", tile_size=4, stride=8)

    def test_stride_zero(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="stride"):
            tile_dataset(tmp_path / "ds", tile_size=4, stride=0)

    def test_bad_pad_value(self, tmp_path: Path) -> None:
        with pytest.raises(TilingError, match="mask_pad_value"):
            tile_dataset(tmp_path / "ds", tile_size=4, mask_pad_value=300)

    def test_missing_root(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            tile_dataset(tmp_path / "nope", tile_size=4)

    def test_no_image_splits(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        (empty / "images").mkdir(parents=True)
        with pytest.raises(TilingError, match="no image splits"):
            tile_dataset(empty, tile_size=4)


# ---------------------------------------------------------------------------
# Source-group isolation
# ---------------------------------------------------------------------------


class TestSourceGroupIsolation:
    def test_samples_do_not_share_tile_ids(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", samples=("sceneA", "sceneB"))
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        scene_a = {t.tile_id for t in report.tiles if t.sample_id == "sceneA"}
        scene_b = {t.tile_id for t in report.tiles if t.sample_id == "sceneB"}
        assert scene_a.isdisjoint(scene_b)

    def test_splits_do_not_share_tile_files(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", splits=("train", "val"))
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        # The tile_id itself is split-agnostic (e.g. 'a__row0_col0_y0_x0'), so
        # isolation across splits is guaranteed by the split-scoped output
        # directory and the recorded split field — assert on full paths.
        train_paths = {out / t.tile_image for t in report.tiles if t.split == "train"}
        val_paths = {out / t.tile_image for t in report.tiles if t.split == "val"}
        assert train_paths.isdisjoint(val_paths)
        assert all("train" in p.parts for p in train_paths)
        assert all("val" in p.parts for p in val_paths)

    def test_tile_files_do_not_overlap_between_groups(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", samples=("a", "b"), splits=("train", "val"))
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        paths = [out / t.tile_image for t in report.tiles]
        # Every written tile path is unique across all source samples and splits.
        assert len(paths) == len(set(paths))

    def test_same_sample_in_different_splits_isolated(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", samples=("a",), splits=("train", "val"))
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)
        train = [t for t in report.tiles if t.split == "train"]
        val = [t for t in report.tiles if t.split == "val"]
        # The sample id 'a' appears in both splits but in distinct files.
        assert all(t.sample_id == "a" for t in train + val)
        train_paths = {out / t.tile_image for t in train}
        val_paths = {out / t.tile_image for t in val}
        assert train_paths.isdisjoint(val_paths)


# ---------------------------------------------------------------------------
# Image mode / channel preservation
# ---------------------------------------------------------------------------


def _write_image_mode(root: Path, split: str, name: str, mode: str) -> None:
    """Write a 6x5 image in the requested mode under ``images/<split>``."""
    path = root / "images" / split / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "L":
        arr = np.arange(6 * 5, dtype=np.uint8).reshape(6, 5) % 256
        image = Image.fromarray(arr, mode="L")
    elif mode == "P":
        # Distinctive 256-colour palette (NOT Pillow's default ramp) + a
        # per-index transparency flag, both of which must survive tiling.
        rng = np.random.default_rng(7)
        palette = [int(v) for v in rng.integers(0, 256, size=768)]
        arr = (np.arange(6 * 5, dtype=np.uint8).reshape(6, 5) % 16)
        image = Image.fromarray(arr, mode="P")
        image.putpalette(palette)
        image.info["transparency"] = 3
    elif mode == "RGB":
        image = Image.fromarray(
            np.random.default_rng(0).integers(0, 256, (6, 5, 3), dtype=np.uint8),
            mode="RGB",
        )
    elif mode == "RGBA":
        image = Image.fromarray(
            np.random.default_rng(0).integers(0, 256, (6, 5, 4), dtype=np.uint8),
            mode="RGBA",
        )
    else:
        raise ValueError(f"unhandled mode {mode}")
    image.save(path, format="PNG")


class TestImageModePreservation:
    def test_grayscale_L_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _write_image_mode(root, "train", "a", "L")
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)

        tile = report.tiles[0]
        assert tile.image_mode == "L"
        assert tile.image_channels == 1
        with Image.open(out / tile.tile_image) as image:
            assert image.mode == "L"
            assert Image.getmodebands(image.mode) == 1
            assert image.size == (4, 4)

    def test_palette_P_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _write_image_mode(root, "train", "a", "P")
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)

        tile = report.tiles[0]
        assert tile.image_mode == "P"
        assert tile.image_channels == 1
        with Image.open(out / tile.tile_image) as image:
            assert image.mode == "P"

    def test_palette_P_table_and_transparency_preserved(self, tmp_path: Path) -> None:
        # The *palette table* and *transparency* metadata must survive tiling,
        # not just the "P" mode. A fresh "P" image would have Pillow's default
        # ramp, so the round-tripped table proves the source palette was carried
        # onto the padded image and retained through crop/save.
        root = tmp_path / "ds"
        source_path = root / "images" / "train" / "a.png"
        _write_image_mode(root, "train", "a", "P")

        # Reference values captured straight from the source file.
        with Image.open(source_path) as source:
            source_mode = source.mode
            source_palette = source.getpalette()
            source_transparency = source.info.get("transparency")
            source_indices = [list(row) for row in np.asarray(source)]

        assert source_mode == "P"
        assert source_palette is not None
        assert source_transparency is not None  # the helper sets index 3 transparent

        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)

        # Pick the top-left tile (y=0, x=0) so its indices are a known prefix of
        # the source's first two rows.
        tile = next(t for t in report.tiles if t.y == 0 and t.x == 0)
        assert tile.image_mode == "P"
        assert tile.image_channels == 1

        with Image.open(out / tile.tile_image) as tiled:
            assert tiled.mode == "P"
            tiled_palette = tiled.getpalette()
            assert tiled_palette is not None
            assert list(tiled_palette) == list(source_palette)
            assert tiled.info.get("transparency") == source_transparency

            tiled_indices = [list(row) for row in np.asarray(tiled)]
            # 4x4 tile == the source's first 4x4 block; indices are unchanged.
            assert tiled_indices == [row[:4] for row in source_indices[:4]]

    def test_rgb_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _write_image_mode(root, "train", "a", "RGB")
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)

        tile = report.tiles[0]
        assert tile.image_mode == "RGB"
        assert tile.image_channels == 3
        with Image.open(out / tile.tile_image) as image:
            assert image.mode == "RGB"

    def test_rgba_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _write_image_mode(root, "train", "a", "RGBA")
        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)

        tile = report.tiles[0]
        assert tile.image_mode == "RGBA"
        assert tile.image_channels == 4
        with Image.open(out / tile.tile_image) as image:
            assert image.mode == "RGBA"
            assert Image.getmodebands(image.mode) == 4

    def test_rgbx_preserved_in_manifest(self, tmp_path: Path, monkeypatch) -> None:
        # RGBX is an in-memory-only mode (PNG cannot store it), so we exercise
        # the pipeline by substituting the decode step. The original mode and
        # channel count must still be recorded in the manifest, and the tile
        # must not be converted to RGB.
        import aerial_seg_lab.data.tiling as tiling_mod

        root = tmp_path / "ds"
        (root / "images" / "train").mkdir(parents=True)
        (root / "images" / "train" / "a.png").write_bytes(b"\x00")  # decoded via stub
        rgbx = Image.fromarray(
            np.random.default_rng(1).integers(0, 256, (6, 5, 4), dtype=np.uint8),
            mode="RGBX",
        )
        monkeypatch.setattr(tiling_mod, "_decode_image", lambda path: rgbx.copy())

        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=4, output_root=out)
        tile = report.tiles[0]
        assert tile.image_mode == "RGBX"
        assert tile.image_channels == 4
        # The written tile keeps its 4 bands (RGBA) and is never demoted to RGB.
        with Image.open(out / tile.tile_image) as image:
            assert Image.getmodebands(image.mode) == 4
            assert image.mode != "RGB"

    def test_unsupported_mode_reported_not_converted(self, tmp_path: Path) -> None:
        # LA (grayscale + alpha) is a real, file-backed mode that is *not* in
        # the supported set. It must be rejected (reported, not silently
        # converted to RGB).
        root = tmp_path / "ds"
        (root / "images" / "train").mkdir(parents=True)
        Image.fromarray(np.zeros((6, 5, 2), dtype=np.uint8), mode="LA").save(
            root / "images" / "train" / "a.png", format="PNG"
        )
        report = tile_dataset(root, tile_size=4, output_root=tmp_path / "out")
        assert not report.ok
        assert report.tile_count == 0
        assert any("unsupported image mode" in e for e in report.errors)


# ---------------------------------------------------------------------------
# Labeled-split pairing
# ---------------------------------------------------------------------------


class TestLabeledSplitPairing:
    def test_missing_mask_produces_error_and_no_tile(self, tmp_path: Path) -> None:
        # masks/ exists (labeled split) but sample "a" has no mask.
        root = tmp_path / "ds"
        _write_image(root / "images" / "train" / "a.png", 6, 5)
        _write_image(root / "images" / "train" / "b.png", 6, 5)
        _write_mask(root / "masks" / "train" / "b.png", 6, 5)

        out = tmp_path / "out"
        report = tile_dataset(root, tile_size=3, output_root=out)

        assert not report.ok
        assert any("missing mask" in e for e in report.errors)
        # The unpaired image "a" must NOT produce any tile.
        assert all(t.sample_id != "a" for t in report.tiles)
        # The paired image "b" is still tiled.
        assert any(t.sample_id == "b" for t in report.tiles)
        # No image-only tile file for "a" exists on disk.
        a_tiles = out / "images" / "train"
        if a_tiles.is_dir():
            assert not any(p.name.startswith("a__") for p in a_tiles.iterdir())

    def test_unmatched_mask_is_reported(self, tmp_path: Path) -> None:
        # mask "c" has no matching image "c".
        root = tmp_path / "ds"
        _write_image(root / "images" / "train" / "a.png", 6, 5)
        _write_mask(root / "masks" / "train" / "a.png", 6, 5)
        _write_mask(root / "masks" / "train" / "c.png", 6, 5)

        report = tile_dataset(root, tile_size=3, output_root=tmp_path / "out")

        assert not report.ok
        assert any("unmatched mask" in e for e in report.errors)
        # The valid pair "a" is still tiled.
        assert any(t.sample_id == "a" for t in report.tiles)

    def test_fully_paired_split_has_no_pairing_errors(self, tmp_path: Path) -> None:
        root = _build_dataset(tmp_path / "ds", height=6, width=5)
        report = tile_dataset(root, tile_size=3, output_root=tmp_path / "out")
        assert report.ok
        assert not any("missing mask" in e or "unmatched mask" in e for e in report.errors)

    def test_unlabeled_split_still_tiled(self, tmp_path: Path) -> None:
        # No masks/ directory at all -> not a labeled split; images tile without
        # a mask and no pairing errors are raised.
        root = tmp_path / "ds"
        _write_image(root / "images" / "train" / "a.png", 6, 5)
        report = tile_dataset(root, tile_size=3, output_root=tmp_path / "out")
        assert report.ok
        assert report.tile_count > 0
        assert all(t.tile_mask is None for t in report.tiles)


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_exports_available() -> None:
    import aerial_seg_lab
    import aerial_seg_lab.data

    for name in (
        "tile_dataset",
        "TilingError",
        "TileRecord",
        "TilingReport",
        "write_tile_manifest",
        "read_tile_manifest",
        "TILING_SCHEMA_VERSION",
        "MANIFEST_FILE_NAME",
    ):
        assert hasattr(aerial_seg_lab, name)
        assert hasattr(aerial_seg_lab.data, name)
        assert name in aerial_seg_lab.__all__
        assert name in aerial_seg_lab.data.__all__


def test_report_is_tiling_report_instance(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path / "ds", height=4, width=4)
    report = tile_dataset(root, tile_size=2, output_root=tmp_path / "out")
    assert isinstance(report, TilingReport)
    assert report.schema_version == 1
    assert report.ok
