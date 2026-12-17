"""Tests for the dataset onboarding API (Milestone 2).

These tests exercise :func:`aerial_seg_lab.data.onboarding.onboard_dataset`
against synthetic folder datasets written to ``tmp_path``. They verify:

* a valid labeled dataset yields a draft ``classes.yaml`` whose classes cover
  every discovered raw mask ID, with contiguous train IDs;
* when no metadata sidecar is present, every class gets a clearly-marked
  placeholder name and a ``placeholder-name`` warning is emitted;
* an optional JSON metadata sidecar supplies semantic names (and colors), and
  raw IDs it does not cover fall back to placeholder names;
* the ignore index never collides with a raw or train ID (it moves off 255 when
  255 is itself a class);
* the generated ``config.yaml`` validates via ``load_experiment_config``
  (``check_paths=True``) and derives the correct ``num_classes``;
* the onboarding report is deterministic and JSON-serializable;
* datasets with no labeled masks are rejected;
* a valid existing ``classes.yaml`` is the *effective* ontology (its class
  count and raw IDs drive the report and metadata-coverage, not the draft);
* duplicate raw IDs (after integer normalisation, e.g. ``1`` and ``01``) are
  rejected in every metadata format.

Only Pillow, NumPy and PyYAML are used (no torch/cv2/rasterio).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from aerial_seg_lab.config import load_experiment_config
from aerial_seg_lab.data import (
    ClassMeta,
    ClassMetadata,
    OnboardingError,
    OnboardingReport,
    build_draft_ontology,
    load_classes_file,
    onboard_dataset,
    read_class_metadata,
    write_onboarding_report,
)
from aerial_seg_lab.data.onboarding import ONBOARDING_SCHEMA_VERSION, PLACEHOLDER_PREFIX

H, W = 4, 5


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.zeros((H, W, 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path, format="PNG")


def _write_image_gray(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.zeros((H, W), dtype=np.uint8)
    Image.fromarray(array, mode="L").save(path, format="PNG")


def _write_mask(path: Path, raw_ids: tuple[int, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = list(dict.fromkeys(raw_ids)) or [0]
    array = np.full((H, W), values[0], dtype=np.uint8)
    for index, value in enumerate(values[1:], start=1):
        array[index % H, index % W] = value
    Image.fromarray(array, mode="L").save(path, format="PNG")


def _sample(root: Path, split: str, sample_id: str, *, mask: bool = False,
            raw_ids: tuple[int, ...] = (1, 2)) -> None:
    _write_image(root / "images" / split / f"{sample_id}.png")
    if mask:
        _write_mask(root / "masks" / split / f"{sample_id}.png", raw_ids)


def _valid_dataset(root: Path, *, raw_ids: tuple[int, ...] = (1, 2)) -> None:
    _sample(root, "train", "a", mask=True, raw_ids=raw_ids)
    _sample(root, "train", "b", mask=True, raw_ids=raw_ids)
    _sample(root, "val", "c", mask=False)  # prediction-only split


# ---------------------------------------------------------------------------
# Placeholder (no metadata) path
# ---------------------------------------------------------------------------
class TestPlaceholderDraft:
    def test_writes_classes_and_config(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        report = onboard_dataset(root)

        assert isinstance(report, OnboardingReport)
        assert report.ok is True
        assert report.root == root
        assert report.raw_ids == (1, 2)
        assert report.num_classes == 2
        assert report.labeled_splits == ("train",)
        assert report.prediction_splits == ("val",)
        assert report.classes_yaml == root / "classes.yaml"
        assert report.config_yaml == root / "config.yaml"
        assert (root / "classes.yaml").is_file()
        assert (root / "config.yaml").is_file()

    def test_draft_ontology_placeholder_names(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))

        report = onboard_dataset(root)
        ontology = load_classes_file(report.classes_yaml)

        assert ontology.num_classes == 3
        assert ontology.raw_to_train == {1: 0, 2: 1, 7: 2}
        names = [item.name for item in ontology.classes]
        # Placeholder names, sorted by raw id ascending -> train id order.
        assert names == ["class_1", "class_2", "class_7"]
        for name in names:
            assert name.startswith(PLACEHOLDER_PREFIX)

    def test_emits_placeholder_warning_per_class(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))

        report = onboard_dataset(root)

        placeholder_warnings = [w for w in report.warnings if w.code == "placeholder-name"]
        assert len(placeholder_warnings) == 3
        joined = " ".join(w.message for w in placeholder_warnings)
        for raw_id in (1, 2, 7):
            assert f"raw ID {raw_id}" in joined

    def test_ignore_index_defaults_to_255_when_free(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        report = onboard_dataset(root)
        ontology = load_classes_file(report.classes_yaml)

        assert ontology.ignore_index == 255
        assert not any(w.code == "ignore-index-moved" for w in report.warnings)


# ---------------------------------------------------------------------------
# Reserved ignore value (255)
# ---------------------------------------------------------------------------
class TestReservedIgnore:
    def test_raw_ids_1_2_255_give_two_classes_and_ignore_255(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 255))

        report = onboard_dataset(root)
        ontology = load_classes_file(report.classes_yaml)

        # 255 is reserved as the ignore value, so only raw IDs 1 and 2 become
        # semantic classes (two total), with ignore_index kept at 255.
        assert ontology.num_classes == 2
        assert ontology.ignore_index == 255
        assert ontology.raw_to_train == {1: 0, 2: 1}
        # 255 is never a class.
        assert 255 not in ontology.raw_to_train
        assert any(w.code == "reserved-ignore-id" for w in report.warnings)
        assert not any(w.code == "ignore-index-moved" for w in report.warnings)

    def test_ignore_index_stays_255_when_only_low_ids_used(self) -> None:
        # raw {0,1} and train {0,1}: 255 is reserved, so it stays 255 (no move).
        ontology, warnings = build_draft_ontology((0, 1), None, name="x")
        assert ontology.ignore_index == 255
        assert not any(w.code == "ignore-index-moved" for w in warnings)

    def test_only_255_is_rejected(self) -> None:
        # A dataset whose only label is the reserved ignore value has no class.
        with pytest.raises(OnboardingError, match="no semantic classes"):
            build_draft_ontology((255,), None, name="x")

    def test_metadata_naming_255_is_ignored(self) -> None:
        # Metadata that tries to name 255 does not promote it to a class and is
        # flagged by a warning.
        metadata = ClassMetadata(
            source=Path("meta"),
            entries={1: ClassMeta(name="a"), 255: ClassMeta(name="should-be-ignored")},
        )
        ontology, warnings = build_draft_ontology((1, 255), metadata, name="x")

        assert ontology.raw_to_train == {1: 0}
        assert ontology.ignore_index == 255
        names = [item.name for item in ontology.classes]
        assert names == ["a"]
        assert any("ignored" in w.message for w in warnings if w.code == "reserved-ignore-id")

    def test_ignore_index_moves_only_if_255_collides_with_train_id(self) -> None:
        # With more than 255 classes, train_id 255 exists, so the reserved ignore
        # value collides with a train ID and must move off 255 (with a warning).
        # raw 0..256 (255 reserved) -> 256 classes -> train_ids 0..255 include 255.
        ontology, warnings = build_draft_ontology(
            tuple(range(0, 257)), None, name="x"
        )
        assert ontology.num_classes == 256
        assert ontology.ignore_index != 255
        assert any(w.code == "ignore-index-moved" for w in warnings)


# ---------------------------------------------------------------------------
# Metadata sidecar
# ---------------------------------------------------------------------------
class TestMetadata:
    def test_json_metadata_provides_names_and_colors(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))
        (root / "class_metadata.json").write_text(
            json.dumps({"1": "building", "2": {"name": "road", "color": [10, 20, 30]}}),
            encoding="utf-8",
        )

        report = onboard_dataset(root)
        ontology = load_classes_file(report.classes_yaml)

        by_raw = {item.raw_id: item for item in ontology.classes}
        assert by_raw[1].name == "building"
        assert by_raw[2].name == "road"
        assert by_raw[2].color == (10, 20, 30)
        # raw 7 not covered -> placeholder
        assert by_raw[7].name == "class_7"
        assert report.metadata_source == root / "class_metadata.json"
        assert any(w.code == "metadata-partial" for w in report.warnings)
        # Only the uncovered class triggers a placeholder warning.
        placeholders = [w for w in report.warnings if w.code == "placeholder-name"]
        assert len(placeholders) == 1
        assert "raw ID 7" in placeholders[0].message

    def test_full_metadata_no_placeholder_warnings(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))
        (root / "class_metadata.json").write_text(
            json.dumps({"1": "building", "2": "road"}), encoding="utf-8"
        )

        report = onboard_dataset(root)

        assert not any(w.code == "placeholder-name" for w in report.warnings)
        assert not any(w.code == "metadata-partial" for w in report.warnings)

    def test_read_metadata_returns_none_when_absent(self, tmp_path: Path) -> None:
        assert read_class_metadata(tmp_path) is None

    def test_read_metadata_parses_yaml_sidecar(self, tmp_path: Path) -> None:
        (tmp_path / "label_metadata.yaml").write_text(
            "3: tree\n4:\n  name: grass\n  color: [0, 128, 0]\n", encoding="utf-8"
        )

        metadata = read_class_metadata(tmp_path)

        assert isinstance(metadata, ClassMetadata)
        assert set(metadata.entries) == {3, 4}
        assert metadata.entries[3].name == "tree"
        assert metadata.entries[4].color == (0, 128, 0)

    def test_invalid_metadata_sidecar_raises(self, tmp_path: Path) -> None:
        (tmp_path / "class_metadata.json").write_text("{not valid json", encoding="utf-8")
        with pytest.raises(OnboardingError, match="invalid JSON"):
            read_class_metadata(tmp_path)

    def test_metadata_key_must_be_integer(self, tmp_path: Path) -> None:
        (tmp_path / "class_metadata.json").write_text(json.dumps({"one": "x"}), encoding="utf-8")
        with pytest.raises(OnboardingError, match="not a raw ID integer"):
            read_class_metadata(tmp_path)


# ---------------------------------------------------------------------------
# Metadata formats: Markdown and plain text
# ---------------------------------------------------------------------------
class TestMarkdownMetadata:
    def test_markdown_table_provides_names(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))
        (root / "class_metadata.md").write_text(
            "# Class legend\n"
            "\n"
            "| ID | Name |\n"
            "|----|------|\n"
            "| 1  | building |\n"
            "| 2  | road |\n",
            encoding="utf-8",
        )

        report = onboard_dataset(root)
        ontology = load_classes_file(report.classes_yaml)

        by_raw = {item.raw_id: item for item in ontology.classes}
        assert by_raw[1].name == "building"
        assert by_raw[2].name == "road"
        # raw 7 not covered -> placeholder
        assert by_raw[7].name == "class_7"
        assert report.metadata_source == root / "class_metadata.md"
        assert any(w.code == "metadata-partial" for w in report.warnings)

    def test_markdown_without_header_still_parses(self, tmp_path: Path) -> None:
        (tmp_path / "class_metadata.md").write_text("| 3 | tree |\n| 4 | grass |\n", encoding="utf-8")

        metadata = read_class_metadata(tmp_path)

        assert set(metadata.entries) == {3, 4}
        assert metadata.entries[3].name == "tree"
        assert metadata.entries[4].name == "grass"

    def test_markdown_ambiguous_content_rejected(self, tmp_path: Path) -> None:
        # A line that is not a well-formed table row is rejected, not guessed.
        (tmp_path / "class_metadata.md").write_text(
            "| 1 | building |\njust some prose\n", encoding="utf-8"
        )
        with pytest.raises(OnboardingError, match="expected a"):
            read_class_metadata(tmp_path)

    def test_markdown_wrong_column_count_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "class_metadata.md").write_text("| 1 | building | extra |\n", encoding="utf-8")
        with pytest.raises(OnboardingError, match="two"):
            read_class_metadata(tmp_path)

    def test_markdown_non_integer_id_header_skipped(self, tmp_path: Path) -> None:
        # Header "ID" is non-numeric and skipped; the separator row is skipped.
        (tmp_path / "class_metadata.md").write_text(
            "| ID | Name |\n|----|------|\n| 5 | water |\n", encoding="utf-8"
        )

        metadata = read_class_metadata(tmp_path)

        assert set(metadata.entries) == {5}
        assert metadata.entries[5].name == "water"


class TestTextMetadata:
    def test_txt_lines_provide_names(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))
        (root / "class_metadata.txt").write_text(
            "# comment line\n"
            "1 building\n"
            "2 road\n"
            "\n",
            encoding="utf-8",
        )

        report = onboard_dataset(root)
        ontology = load_classes_file(report.classes_yaml)

        by_raw = {item.raw_id: item for item in ontology.classes}
        assert by_raw[1].name == "building"
        assert by_raw[2].name == "road"
        assert by_raw[7].name == "class_7"
        assert report.metadata_source == root / "class_metadata.txt"

    def test_txt_ambiguous_line_rejected(self, tmp_path: Path) -> None:
        # A single-token line (no name) is ambiguous and rejected.
        (tmp_path / "class_metadata.txt").write_text("1\n", encoding="utf-8")
        with pytest.raises(OnboardingError, match="expected '<raw_id> <name>'"):
            read_class_metadata(tmp_path)

    def test_txt_non_integer_id_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "class_metadata.txt").write_text("one building\n", encoding="utf-8")
        with pytest.raises(OnboardingError, match="invalid raw ID"):
            read_class_metadata(tmp_path)

    def test_txt_priority_json_wins_over_txt(self, tmp_path: Path) -> None:
        # JSON candidate is listed before TXT, so JSON metadata wins.
        (tmp_path / "class_metadata.json").write_text(json.dumps({"1": "from-json"}), encoding="utf-8")
        (tmp_path / "class_metadata.txt").write_text("1 from-txt\n", encoding="utf-8")
        metadata = read_class_metadata(tmp_path)
        assert metadata.entries[1].name == "from-json"


# ---------------------------------------------------------------------------
# Duplicate metadata IDs (detected after integer normalisation)
# ---------------------------------------------------------------------------
class TestDuplicateMetadataIds:
    def test_markdown_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        # "1" and "01" normalise to the same raw ID and must be rejected.
        (tmp_path / "class_metadata.md").write_text(
            "| 1 | building |\n| 01 | roof |\n", encoding="utf-8"
        )
        with pytest.raises(OnboardingError, match=r"duplicate raw ID 1"):
            read_class_metadata(tmp_path)

    def test_txt_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "class_metadata.txt").write_text("1 building\n01 roof\n", encoding="utf-8")
        with pytest.raises(OnboardingError, match=r"duplicate raw ID 1"):
            read_class_metadata(tmp_path)

    def test_json_normalized_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        # JSON keys "1" and "01" both normalise to raw ID 1.
        (tmp_path / "class_metadata.json").write_text(
            json.dumps({"1": "building", "01": "roof"}), encoding="utf-8"
        )
        with pytest.raises(OnboardingError, match=r"duplicate raw ID 1"):
            read_class_metadata(tmp_path)

    def test_yaml_normalized_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        # Distinct YAML keys -- unquoted 1 (int) and quoted "01" (str) -- both
        # normalise to raw ID 1 after int() and must be rejected.
        (tmp_path / "label_metadata.yaml").write_text('1: building\n"01": roof\n', encoding="utf-8")
        with pytest.raises(OnboardingError, match=r"duplicate raw ID 1"):
            read_class_metadata(tmp_path)

    def test_distinct_ids_after_normalisation_accepted(self, tmp_path: Path) -> None:
        # "1" and "02" are distinct after normalisation (1 and 2) -> no duplicate.
        (tmp_path / "class_metadata.md").write_text("| 1 | a |\n| 02 | b |\n", encoding="utf-8")
        metadata = read_class_metadata(tmp_path)
        assert set(metadata.entries) == {1, 2}


# ---------------------------------------------------------------------------
# Preservation of existing valid files / rejection of invalid ones
# ---------------------------------------------------------------------------
class TestPreserveExistingFiles:
    def test_valid_existing_classes_yaml_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))
        existing = (
            "name: user-ontology\n"
            "ignore_index: 255\n"
            "classes:\n"
            "  - raw_id: 1\n    train_id: 0\n    name: building\n    color: [1, 2, 3]\n"
            "  - raw_id: 2\n    train_id: 1\n    name: road\n    color: [4, 5, 6]\n"
        )
        classes_file = root / "classes.yaml"
        classes_file.write_text(existing, encoding="utf-8")

        report = onboard_dataset(root)
        after = classes_file.read_text(encoding="utf-8")

        # The user's classes.yaml is left byte-for-byte intact.
        assert after == existing
        ontology = load_classes_file(classes_file)
        assert ontology.name == "user-ontology"
        assert [item.name for item in ontology.classes] == ["building", "road"]
        assert any(w.code == "classes-preserved" for w in report.warnings)

    def test_valid_existing_config_yaml_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))
        # Seed a valid classes.yaml (folder adapter requires one) plus a valid config.
        (root / "classes.yaml").write_text(
            "name: user-ontology\n"
            "classes:\n"
            "  - raw_id: 1\n    train_id: 0\n    name: building\n"
            "  - raw_id: 2\n    train_id: 1\n    name: road\n",
            encoding="utf-8",
        )
        user_config = (
            "schema_version: 1\n"
            "project:\n  name: user\n  seed: 7\n"
            "data:\n  adapter: folder\n  ontology: user-ontology\n  root: '.'\n  classes_yaml: classes.yaml\n"
            "model:\n  name: unet\n  backend: smp\n  in_channels: 3\n"
            "training:\n  batch_size: 2\n  epochs: 5\n  learning_rate: 0.01\n  num_workers: 0\n  device: cpu\n"
            "output:\n  root: artifacts\n"
        )
        config_file = root / "config.yaml"
        config_file.write_text(user_config, encoding="utf-8")

        report = onboard_dataset(root)
        after = config_file.read_text(encoding="utf-8")

        assert after == user_config
        assert any(w.code == "config-preserved" for w in report.warnings)

    def test_invalid_existing_classes_yaml_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))
        bad = "this is : not: [valid yaml for a classes file\n"
        classes_file = root / "classes.yaml"
        classes_file.write_text(bad, encoding="utf-8")

        with pytest.raises(OnboardingError, match="classes.yaml is invalid"):
            onboard_dataset(root)

        # The user's file must not have been clobbered.
        assert classes_file.read_text(encoding="utf-8") == bad

    def test_invalid_existing_config_yaml_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))
        (root / "classes.yaml").write_text(
            "name: user-ontology\n"
            "classes:\n"
            "  - raw_id: 1\n    train_id: 0\n    name: building\n",
            encoding="utf-8",
        )
        # schema_version present but an invalid adapter -> load fails.
        bad_config = (
            "schema_version: 1\n"
            "project:\n  name: user\n"
            "data:\n  adapter: nope\n  ontology: x\n  root: '.'\n  classes_yaml: classes.yaml\n"
        )
        config_file = root / "config.yaml"
        config_file.write_text(bad_config, encoding="utf-8")

        with pytest.raises(OnboardingError, match="config.yaml is invalid"):
            onboard_dataset(root)

        assert config_file.read_text(encoding="utf-8") == bad_config

    def test_existing_ontology_with_different_class_count_is_effective(self, tmp_path: Path) -> None:
        # Discovered raw IDs are (1, 2, 7) -> a draft would have 3 classes. The
        # user's classes.yaml declares only two (1, 2); the report must reflect
        # the *user's* ontology, not the draft that would be generated.
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))
        existing = (
            "name: user-ontology\n"
            "ignore_index: 255\n"
            "classes:\n"
            "  - raw_id: 1\n    train_id: 0\n    name: building\n    color: [1, 2, 3]\n"
            "  - raw_id: 2\n    train_id: 1\n    name: road\n    color: [4, 5, 6]\n"
        )
        classes_file = root / "classes.yaml"
        classes_file.write_text(existing, encoding="utf-8")

        report = onboard_dataset(root)
        ontology = load_classes_file(classes_file)

        # The user's file is preserved byte-for-byte and is the effective one.
        assert classes_file.read_text(encoding="utf-8") == existing
        assert ontology.name == "user-ontology"
        # Report uses the user's ontology (2 classes / raw IDs 1, 2), not the
        # 3-class draft that would cover discovered raw IDs 1, 2, 7.
        assert report.num_classes == ontology.num_classes == 2
        assert report.raw_ids == (1, 2)
        assert 7 not in report.raw_ids
        assert any(w.code == "classes-preserved" for w in report.warnings)

    def test_existing_ontology_metadata_coverage_uses_user_classes(self, tmp_path: Path) -> None:
        # User's ontology has raw IDs (1, 2, 9); discovered IDs are (1, 2). A
        # metadata sidecar covering only raw ID 1 must be flagged as partial
        # against the user's classes (2 of 3 covered), not against discovered
        # raw IDs (1 of 1 covered).
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))
        (root / "classes.yaml").write_text(
            "name: user-ontology\n"
            "ignore_index: 255\n"
            "classes:\n"
            "  - raw_id: 1\n    train_id: 0\n    name: building\n"
            "  - raw_id: 2\n    train_id: 1\n    name: road\n"
            "  - raw_id: 9\n    train_id: 2\n    name: water\n",
            encoding="utf-8",
        )
        (root / "class_metadata.json").write_text(
            json.dumps({"1": "building"}), encoding="utf-8"
        )

        report = onboard_dataset(root)

        partial = [w for w in report.warnings if w.code == "metadata-partial"]
        assert len(partial) == 1
        # The sidecar covers 1 of the user's 3 classes (raw 1 only), so the
        # coverage denominator is the user's class count (3), not the discovered
        # raw-ID count (2).
        assert "1 of 3" in partial[0].message
        assert any(w.code == "classes-preserved" for w in report.warnings)


# ---------------------------------------------------------------------------
# Config generation + validation
# ---------------------------------------------------------------------------
class TestConfigGeneration:
    def test_generated_config_validates_and_derives_num_classes(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))

        report = onboard_dataset(root)
        config = load_experiment_config(report.config_yaml, check_paths=True)

        assert config.data.adapter == "folder"
        assert config.data.classes_yaml == root / "classes.yaml"
        assert config.ontology.num_classes == 3
        assert config.num_classes == 3

    def test_config_has_expected_defaults(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        report = onboard_dataset(root)
        payload = yaml.safe_load(report.config_yaml.read_text(encoding="utf-8"))

        assert payload["schema_version"] == 1
        assert payload["project"]["seed"] == 42
        assert payload["data"]["adapter"] == "folder"
        assert payload["data"]["root"] == "."
        assert payload["data"]["classes_yaml"] == "classes.yaml"
        assert payload["model"]["in_channels"] == 3
        assert payload["training"]["device"] == "cpu"
        assert payload["output"]["root"] == "artifacts"

    def test_in_channels_inferred_from_grayscale(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        root.mkdir(parents=True, exist_ok=True)
        (root / "images" / "train" / "a.png").parent.mkdir(parents=True, exist_ok=True)
        _write_image_gray(root / "images" / "train" / "a.png")
        _write_mask(root / "masks" / "train" / "a.png", (1, 2))

        report = onboard_dataset(root)

        assert report.in_channels == 1
        payload = yaml.safe_load(report.config_yaml.read_text(encoding="utf-8"))
        assert payload["model"]["in_channels"] == 1

    def test_explicit_in_channels_honored(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        report = onboard_dataset(root, in_channels=4)

        assert report.in_channels == 4

    def test_custom_project_name_used(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        report = onboard_dataset(root, project_name="My Cool Dataset")

        assert report.project_name == "my-cool-dataset"
        payload = yaml.safe_load(report.config_yaml.read_text(encoding="utf-8"))
        assert payload["project"]["name"] == "my-cool-dataset"

    def test_invalid_in_channels_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        with pytest.raises(OnboardingError, match="in_channels"):
            onboard_dataset(root, in_channels=0)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class TestErrors:
    def test_no_labeled_masks_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _sample(root, "train", "a", mask=False)
        _sample(root, "val", "b", mask=False)

        with pytest.raises(OnboardingError, match="no labeled masks"):
            onboard_dataset(root)

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            onboard_dataset(tmp_path / "does-not-exist")

    def test_root_must_be_directory(self, tmp_path: Path) -> None:
        file = tmp_path / "afile.txt"
        file.write_text("not a dir")
        with pytest.raises(NotADirectoryError):
            onboard_dataset(file)


# ---------------------------------------------------------------------------
# Determinism + serialization
# ---------------------------------------------------------------------------
class TestDeterminismAndSerialization:
    def test_classes_and_config_are_deterministic(self, tmp_path: Path) -> None:
        # Two independent, identically-structured datasets (same leaf name, so
        # the derived project slug matches) must produce byte-identical
        # artifacts and reports.
        root_a = tmp_path / "a" / "ds"
        root_b = tmp_path / "b" / "ds"
        _valid_dataset(root_a, raw_ids=(1, 2, 7))
        _valid_dataset(root_b, raw_ids=(1, 2, 7))

        report_a = onboard_dataset(root_a)
        report_b = onboard_dataset(root_b)

        assert (root_a / "classes.yaml").read_text(encoding="utf-8") == (
            root_b / "classes.yaml"
        ).read_text(encoding="utf-8")
        assert (root_a / "config.yaml").read_text(encoding="utf-8") == (
            root_b / "config.yaml"
        ).read_text(encoding="utf-8")

        # Reports are identical except for the dataset-specific root paths.
        dict_a = report_a.to_dict()
        dict_b = report_b.to_dict()
        for key in ("root", "classes_yaml", "config_yaml"):
            dict_a.pop(key)
            dict_b.pop(key)
        assert dict_a == dict_b

    def test_report_is_json_serializable(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))

        payload = onboard_dataset(root).to_dict()
        text = json.dumps(payload, sort_keys=True)  # must not raise
        assert json.loads(text) == payload
        assert payload["schema_version"] == ONBOARDING_SCHEMA_VERSION

    def test_write_onboarding_report_round_trips(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2))

        report = onboard_dataset(root)
        out = write_onboarding_report(report, tmp_path / "report.json")

        assert out.is_file()
        assert json.loads(out.read_text(encoding="utf-8")) == report.to_dict()

    def test_warnings_are_sorted_and_deterministic(self, tmp_path: Path) -> None:
        root = tmp_path / "ds"
        _valid_dataset(root, raw_ids=(1, 2, 7))

        report = onboard_dataset(root)
        codes = [w.code for w in report.warnings]
        assert codes == sorted(codes, key=lambda c: c)


# ---------------------------------------------------------------------------
# build_draft_ontology unit behavior
# ---------------------------------------------------------------------------
class TestBuildDraftOntology:
    def test_empty_raw_ids_rejected(self) -> None:
        with pytest.raises(OnboardingError, match="no raw mask IDs"):
            build_draft_ontology((), None, name="x")

    def test_empty_name_rejected(self) -> None:
        with pytest.raises(OnboardingError, match="name"):
            build_draft_ontology((1, 2), None, name="   ")

    def test_train_ids_are_contiguous_and_sorted_by_raw(self) -> None:
        ontology, _ = build_draft_ontology((9, 1, 5), None, name="x")
        assert ontology.raw_to_train == {1: 0, 5: 1, 9: 2}

    def test_duplicate_raw_ids_are_deduplicated(self) -> None:
        # raw_ids are normally unique (derived from a set); a caller that passes
        # duplicates gets a deduplicated, still-valid ontology.
        ontology, _ = build_draft_ontology((1, 1, 2), None, name="x")
        assert ontology.num_classes == 2
        assert ontology.raw_to_train == {1: 0, 2: 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
