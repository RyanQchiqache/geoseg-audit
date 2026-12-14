"""Tests for the classes.yaml contract: parsing, validation, and round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerial_seg_lab.data.classes import (
    ClassesFileError,
    load_classes_file,
    ontology_to_yaml,
    parse_classes_document,
    write_classes_file,
)
from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology


def _sample_document(**overrides: object) -> dict:
    document = {
        "name": "custom-scene",
        "classes": [
            {"raw_id": 1, "train_id": 0, "name": "building", "color": [220, 20, 60]},
            {"raw_id": 2, "train_id": 1, "name": "road", "color": [102, 102, 156]},
        ],
    }
    document.update(overrides)
    return document


def _sample_ontology() -> LabelOntology:
    return LabelOntology(
        name="custom-scene",
        classes=(
            ClassDefinition(1, 0, "building", (220, 20, 60)),
            ClassDefinition(2, 1, "road", (102, 102, 156)),
        ),
        source="https://example.org/scene",
    )


def test_parse_valid_document_builds_ontology() -> None:
    ontology = parse_classes_document(_sample_document())

    assert isinstance(ontology, LabelOntology)
    assert ontology.name == "custom-scene"
    assert ontology.num_classes == 2
    assert ontology.ignore_index == 255
    assert ontology.classes[0] == ClassDefinition(1, 0, "building", (220, 20, 60))
    assert ontology.classes[1] == ClassDefinition(2, 1, "road", (102, 102, 156))


def test_parse_reuses_existing_types() -> None:
    ontology = parse_classes_document(_sample_document())

    assert all(isinstance(item, ClassDefinition) for item in ontology.classes)
    assert ontology.train_id_to_name == {0: "building", 1: "road"}
    assert ontology.train_id_to_color == {0: (220, 20, 60), 1: (102, 102, 156)}


def test_parse_defaults_color_when_omitted() -> None:
    document = _sample_document(
        classes=[
            {"raw_id": 1, "train_id": 0, "name": "building"},
            {"raw_id": 2, "train_id": 1, "name": "road"},
        ]
    )

    ontology = parse_classes_document(document)

    assert ontology.classes[0].color == (0, 0, 0)
    assert ontology.classes[1].color == (0, 0, 0)


def test_parse_optional_ignore_index() -> None:
    ontology = parse_classes_document(_sample_document(ignore_index=250))

    assert ontology.ignore_index == 250


def test_parse_optional_source() -> None:
    ontology = parse_classes_document(_sample_document(source="https://example.org/x"))

    assert ontology.source == "https://example.org/x"


def test_parse_records_provided_source_argument() -> None:
    ontology = parse_classes_document(_sample_document(), source="from-caller")

    assert ontology.source == "from-caller"


def test_parse_document_source_wins_over_argument() -> None:
    document = _sample_document(source="in-file")
    ontology = parse_classes_document(document, source="from-caller")

    assert ontology.source == "in-file"


class TestRejects:
    def test_root_must_be_mapping(self) -> None:
        with pytest.raises(ClassesFileError, match="root must be a mapping"):
            parse_classes_document(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_missing_name_is_rejected(self) -> None:
        document = _sample_document()
        del document["name"]
        with pytest.raises(ClassesFileError, match="name"):
            parse_classes_document(document)

    def test_empty_name_is_rejected(self) -> None:
        with pytest.raises(ClassesFileError, match="name"):
            parse_classes_document(_sample_document(name="   "))

    def test_missing_classes_is_rejected(self) -> None:
        document = _sample_document()
        del document["classes"]
        with pytest.raises(ClassesFileError, match="'classes'"):
            parse_classes_document(document)

    def test_empty_classes_is_rejected(self) -> None:
        with pytest.raises(ClassesFileError, match="'classes'"):
            parse_classes_document(_sample_document(classes=[]))

    def test_unknown_root_key_is_rejected(self) -> None:
        with pytest.raises(ClassesFileError, match="Unknown keys"):
            parse_classes_document(_sample_document(extras=True))

    def test_unknown_class_key_is_rejected(self) -> None:
        document = _sample_document(
            classes=[{"raw_id": 1, "train_id": 0, "name": "building", "weight": 1.0}]
        )
        with pytest.raises(ClassesFileError, match="Unknown keys in class #0"):
            parse_classes_document(document)

    def test_class_must_be_mapping(self) -> None:
        with pytest.raises(ClassesFileError, match="class #0 must be a mapping"):
            parse_classes_document(_sample_document(classes=["building"]))

    def test_missing_raw_id_is_rejected(self) -> None:
        document = _sample_document(
            classes=[
                {"train_id": 0, "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="raw_id"):
            parse_classes_document(document)

    def test_missing_name_in_class_is_rejected(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="name"):
            parse_classes_document(document)

    def test_raw_id_must_be_integer(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": "one", "train_id": 0, "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="raw_id"):
            parse_classes_document(document)

    def test_raw_id_must_not_be_negative(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": -1, "train_id": 0, "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="raw_id"):
            parse_classes_document(document)

    def test_raw_id_rejects_bool(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": True, "train_id": 0, "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="raw_id"):
            parse_classes_document(document)

    def test_duplicate_raw_ids_are_rejected(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0, "name": "building"},
                {"raw_id": 1, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="duplicate raw IDs"):
            parse_classes_document(document)

    def test_duplicate_names_are_rejected(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0, "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "Building"},
            ]
        )
        with pytest.raises(ClassesFileError, match="duplicate class names"):
            parse_classes_document(document)

    def test_train_ids_must_be_contiguous(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0, "name": "building"},
                {"raw_id": 2, "train_id": 2, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="contiguous"):
            parse_classes_document(document)

    def test_train_ids_must_start_at_zero(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 1, "name": "building"},
                {"raw_id": 2, "train_id": 2, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="contiguous"):
            parse_classes_document(document)

    def test_train_id_must_be_integer(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": "zero", "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="train_id"):
            parse_classes_document(document)

    def test_train_id_rejects_bool(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": False, "name": "building"},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="train_id"):
            parse_classes_document(document)

    def test_invalid_ignore_index_collision_with_raw_id(self) -> None:
        with pytest.raises(ClassesFileError, match="ignore_index"):
            parse_classes_document(_sample_document(ignore_index=1))

    def test_invalid_ignore_index_collision_with_train_id(self) -> None:
        with pytest.raises(ClassesFileError, match="ignore_index"):
            parse_classes_document(_sample_document(ignore_index=0))

    def test_negative_ignore_index_is_rejected(self) -> None:
        with pytest.raises(ClassesFileError, match="ignore_index"):
            parse_classes_document(_sample_document(ignore_index=-1))

    def test_ignore_index_must_be_integer(self) -> None:
        with pytest.raises(ClassesFileError, match="ignore_index"):
            parse_classes_document(_sample_document(ignore_index="255"))

    def test_color_must_have_three_channels(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0, "name": "building", "color": [1, 2]},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="color"):
            parse_classes_document(document)

    def test_color_channels_must_be_in_range(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0, "name": "building", "color": [0, 256, 0]},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="color"):
            parse_classes_document(document)

    def test_color_must_be_integer(self) -> None:
        document = _sample_document(
            classes=[
                {"raw_id": 1, "train_id": 0, "name": "building", "color": [0, "x", 0]},
                {"raw_id": 2, "train_id": 1, "name": "road"},
            ]
        )
        with pytest.raises(ClassesFileError, match="color"):
            parse_classes_document(document)


class TestRoundTrip:
    def test_write_load_round_trip_is_faithful(self, tmp_path: Path) -> None:
        ontology = _sample_ontology()
        path = tmp_path / "nested" / "classes.yaml"

        written = write_classes_file(ontology, path)

        assert written == path
        assert path.is_file()
        reloaded = load_classes_file(path)

        assert reloaded == ontology
        assert reloaded.name == ontology.name
        assert reloaded.classes == ontology.classes
        assert reloaded.ignore_index == ontology.ignore_index
        assert reloaded.source == ontology.source

    def test_ontology_to_yaml_is_stable(self) -> None:
        ontology = _sample_ontology()
        assert ontology_to_yaml(ontology) == ontology_to_yaml(ontology)

    def test_round_trip_preserves_non_default_ignore_index(self, tmp_path: Path) -> None:
        ontology = LabelOntology(
            name="three-classes",
            classes=(
                ClassDefinition(0, 0, "a", (1, 2, 3)),
                ClassDefinition(5, 1, "b", (4, 5, 6)),
                ClassDefinition(9, 2, "c", (7, 8, 9)),
            ),
            ignore_index=200,
            source="https://example.org/three",
        )

        reloaded = load_classes_file(write_classes_file(ontology, tmp_path / "c.yaml"))

        assert reloaded == ontology
        assert reloaded.ignore_index == 200
        assert reloaded.raw_to_train == {0: 0, 5: 1, 9: 2}

    def test_write_then_reload_uses_file_path_as_default_source(self, tmp_path: Path) -> None:
        ontology = LabelOntology(
            name="no-source",
            classes=(ClassDefinition(3, 0, "only", (9, 9, 9)),),
        )
        path = tmp_path / "c.yaml"

        reloaded = load_classes_file(write_classes_file(ontology, path))

        assert reloaded.name == ontology.name
        assert reloaded.classes == ontology.classes
        assert reloaded.source == path.as_posix()

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ClassesFileError, match="cannot read"):
            load_classes_file(tmp_path / "absent" / "classes.yaml")

    def test_load_invalid_yaml_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("name: [unclosed\n  classes: ", encoding="utf-8")
        with pytest.raises(ClassesFileError, match="invalid YAML"):
            load_classes_file(path)

    def test_load_scalar_document_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "scalar.yaml"
        path.write_text("just a string\n", encoding="utf-8")
        with pytest.raises(ClassesFileError, match="root must be a mapping"):
            load_classes_file(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
