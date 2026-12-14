"""Tests for the ontology-mapping contract: validation, relationships, round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerial_seg_lab.data.ontology_mapping import (
    MAPPING_SCHEMA_VERSION,
    RELATIONSHIP_EXACT,
    RELATIONSHIP_MERGE,
    RELATIONSHIP_PARTIAL,
    RELATIONSHIP_SOURCE_ONLY,
    RELATIONSHIP_TARGET_ONLY,
    RELATIONSHIP_UNKNOWN,
    REVIEW_APPROVED,
    REVIEW_PROPOSED,
    OntologyMapping,
    OntologyMappingError,
    Relationship,
    load_mapping_file,
    mapping_to_yaml,
    parse_mapping_document,
    write_mapping_file,
)


def _relationship(
    source_class: str,
    relationship: str,
    *,
    target_class: str | None = None,
    review_status: str = "unreviewed",
) -> dict:
    entry: dict = {"source_class": source_class, "relationship": relationship}
    if target_class is not None:
        entry["target_class"] = target_class
    if review_status != "unreviewed":
        entry["review_status"] = review_status
    return entry


def _sample_document(**overrides: object) -> dict:
    document = {
        "name": "flair-to-shared",
        "version": "v2",
        "source_ontology": "flair-12",
        "target_ontology": "shared-aerial-3",
        "provenance": "manual review 2026-12",
        "rationale": "conservative land-cover correspondence",
        "relationships": [
            _relationship("building", RELATIONSHIP_EXACT, target_class="building", review_status=REVIEW_APPROVED),
            _relationship("coniferous", RELATIONSHIP_MERGE, target_class="vegetation", review_status=REVIEW_PROPOSED),
            _relationship("deciduous", RELATIONSHIP_MERGE, target_class="vegetation"),
            _relationship("vineyard", RELATIONSHIP_PARTIAL, target_class="vegetation"),
            _relationship("water", RELATIONSHIP_SOURCE_ONLY),
            _relationship("plowed land", RELATIONSHIP_UNKNOWN),
        ],
        "target_only_classes": ["water"],
    }
    document.update(overrides)
    return document


def _sample_mapping() -> OntologyMapping:
    return parse_mapping_document(_sample_document())


def test_parse_valid_document_builds_mapping() -> None:
    mapping = _sample_mapping()

    assert isinstance(mapping, OntologyMapping)
    assert mapping.name == "flair-to-shared"
    assert mapping.version == "v2"
    assert mapping.source_ontology == "flair-12"
    assert mapping.target_ontology == "shared-aerial-3"
    assert mapping.provenance == "manual review 2026-12"
    assert mapping.rationale == "conservative land-cover correspondence"
    assert mapping.target_only_classes == ("water",)
    assert mapping.schema_version == MAPPING_SCHEMA_VERSION
    assert len(mapping.relationships) == 6


def test_relationship_fields_are_typed() -> None:
    mapping = _sample_mapping()
    first = mapping.relationships[0]

    assert isinstance(first, Relationship)
    assert first.source_class == "building"
    assert first.relationship == RELATIONSHIP_EXACT
    assert first.target_class == "building"
    assert first.review_status == REVIEW_APPROVED


def test_default_review_status_is_unreviewed() -> None:
    mapping = _sample_mapping()
    # index 2 (deciduous) had no explicit review_status.
    assert mapping.relationships[2].review_status == "unreviewed"


def test_retained_classes_excludes_source_only_and_unknown() -> None:
    mapping = _sample_mapping()

    assert mapping.retained_classes == ("building", "coniferous", "deciduous", "vineyard")


def test_computed_retained_coverage() -> None:
    mapping = _sample_mapping()
    # 4 retained of 6 distinct source classes.
    assert mapping.computed_retained_coverage == pytest.approx(4 / 6)


def test_explicit_retained_coverage_is_accepted() -> None:
    mapping = parse_mapping_document(_sample_document(retained_coverage=0.75))

    assert mapping.retained_coverage == 0.75


class TestRejects:
    def test_root_must_be_mapping(self) -> None:
        with pytest.raises(OntologyMappingError, match="root must be a mapping"):
            parse_mapping_document(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_missing_name_is_rejected(self) -> None:
        document = _sample_document()
        del document["name"]
        with pytest.raises(OntologyMappingError, match="name"):
            parse_mapping_document(document)

    def test_missing_version_is_rejected(self) -> None:
        document = _sample_document()
        del document["version"]
        with pytest.raises(OntologyMappingError, match="version"):
            parse_mapping_document(document)

    def test_missing_source_ontology_is_rejected(self) -> None:
        document = _sample_document()
        del document["source_ontology"]
        with pytest.raises(OntologyMappingError, match="source_ontology"):
            parse_mapping_document(document)

    def test_missing_target_ontology_is_rejected(self) -> None:
        document = _sample_document()
        del document["target_ontology"]
        with pytest.raises(OntologyMappingError, match="target_ontology"):
            parse_mapping_document(document)

    def test_empty_relationships_is_rejected(self) -> None:
        with pytest.raises(OntologyMappingError, match="'relationships'"):
            parse_mapping_document(_sample_document(relationships=[]))

    def test_missing_relationships_is_rejected(self) -> None:
        document = _sample_document()
        del document["relationships"]
        with pytest.raises(OntologyMappingError, match="'relationships'"):
            parse_mapping_document(document)

    def test_unknown_root_key_is_rejected(self) -> None:
        with pytest.raises(OntologyMappingError, match="Unknown keys"):
            parse_mapping_document(_sample_document(extras=True))

    def test_unknown_relationship_key_is_rejected(self) -> None:
        document = _sample_document(
            relationships=[_relationship("building", RELATIONSHIP_EXACT, target_class="building"), {"source_class": "x", "relationship": "exact", "target_class": "y", "weight": 1.0}]
        )
        with pytest.raises(OntologyMappingError, match="Unknown keys in relationship #1"):
            parse_mapping_document(document)

    def test_invalid_relationship_kind_is_rejected(self) -> None:
        with pytest.raises(OntologyMappingError, match="relationship"):
            parse_mapping_document(
                _sample_document(relationships=[_relationship("x", "bogus")])
            )

    def test_target_only_is_not_allowed_as_a_relationship(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_only"):
            parse_mapping_document(
                _sample_document(
                    relationships=[
                        _relationship("water", RELATIONSHIP_TARGET_ONLY, target_class="water")
                    ]
                )
            )

    def test_exact_requires_target_class(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_class"):
            parse_mapping_document(
                _sample_document(relationships=[_relationship("building", RELATIONSHIP_EXACT)])
            )

    def test_merge_requires_target_class(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_class"):
            parse_mapping_document(
                _sample_document(relationships=[_relationship("coniferous", RELATIONSHIP_MERGE)])
            )

    def test_partial_requires_target_class(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_class"):
            parse_mapping_document(
                _sample_document(relationships=[_relationship("vineyard", RELATIONSHIP_PARTIAL)])
            )

    def test_source_only_must_not_carry_target_class(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_class"):
            parse_mapping_document(
                _sample_document(
                    relationships=[_relationship("water", RELATIONSHIP_SOURCE_ONLY, target_class="water")]
                )
            )

    def test_unknown_must_not_carry_target_class(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_class"):
            parse_mapping_document(
                _sample_document(
                    relationships=[_relationship("x", RELATIONSHIP_UNKNOWN, target_class="y")]
                )
            )

    def test_duplicate_source_classes_are_rejected(self) -> None:
        document = _sample_document(
            relationships=[
                _relationship("building", RELATIONSHIP_EXACT, target_class="building"),
                _relationship("building", RELATIONSHIP_MERGE, target_class="vegetation"),
            ]
        )
        with pytest.raises(OntologyMappingError, match="more than one relationship"):
            parse_mapping_document(document)

    def test_duplicate_target_only_classes_are_rejected(self) -> None:
        with pytest.raises(OntologyMappingError, match="target_only_classes"):
            parse_mapping_document(_sample_document(target_only_classes=["water", "water"]))

    def test_invalid_review_status_is_rejected(self) -> None:
        document = _sample_document(
            relationships=[_relationship("building", RELATIONSHIP_EXACT, target_class="building")]
        )
        document["relationships"][0]["review_status"] = "maybe"
        with pytest.raises(OntologyMappingError, match="review_status"):
            parse_mapping_document(document)

    def test_retained_coverage_must_be_in_range(self) -> None:
        with pytest.raises(OntologyMappingError, match="retained_coverage"):
            parse_mapping_document(_sample_document(retained_coverage=1.5))

    def test_retained_coverage_rejects_bool(self) -> None:
        with pytest.raises(OntologyMappingError, match="retained_coverage"):
            parse_mapping_document(_sample_document(retained_coverage=True))

    def test_unsupported_schema_version_is_rejected(self) -> None:
        with pytest.raises(OntologyMappingError, match="schema_version"):
            parse_mapping_document(_sample_document(schema_version=99))


class TestRoundTrip:
    def test_write_load_round_trip_is_faithful(self, tmp_path: Path) -> None:
        mapping = _sample_mapping()
        path = tmp_path / "nested" / "ontology_mapping.yaml"

        written = write_mapping_file(mapping, path)

        assert written == path
        assert path.is_file()
        reloaded = load_mapping_file(path)

        assert reloaded.name == mapping.name
        assert reloaded.version == mapping.version
        assert reloaded.source_ontology == mapping.source_ontology
        assert reloaded.target_ontology == mapping.target_ontology
        assert reloaded.relationships == mapping.relationships
        assert reloaded.target_only_classes == mapping.target_only_classes
        assert reloaded.provenance == mapping.provenance
        assert reloaded.rationale == mapping.rationale
        assert reloaded.schema_version == mapping.schema_version

    def test_write_then_reload_uses_file_path_as_default_source(self, tmp_path: Path) -> None:
        mapping = _sample_mapping()
        path = tmp_path / "ontology_mapping.yaml"

        reloaded = load_mapping_file(write_mapping_file(mapping, path))

        assert reloaded.source == path.as_posix()

    def test_write_load_preserves_explicit_source(self, tmp_path: Path) -> None:
        mapping = parse_mapping_document(_sample_document(source="https://example.org/map"))
        path = tmp_path / "ontology_mapping.yaml"

        reloaded = load_mapping_file(write_mapping_file(mapping, path))

        assert reloaded.source == "https://example.org/map"

    def test_mapping_to_yaml_is_stable(self) -> None:
        mapping = _sample_mapping()
        assert mapping_to_yaml(mapping) == mapping_to_yaml(mapping)
        assert mapping_to_yaml(mapping).endswith("\n")

    def test_round_trip_preserves_explicit_retained_coverage(self, tmp_path: Path) -> None:
        mapping = parse_mapping_document(_sample_document(retained_coverage=0.66))
        path = tmp_path / "ontology_mapping.yaml"

        reloaded = load_mapping_file(write_mapping_file(mapping, path))

        assert reloaded.retained_coverage == 0.66

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(OntologyMappingError, match="cannot read"):
            load_mapping_file(tmp_path / "absent" / "ontology_mapping.yaml")

    def test_load_invalid_yaml_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("name: [unclosed\n  relationships: ", encoding="utf-8")
        with pytest.raises(OntologyMappingError, match="invalid YAML"):
            load_mapping_file(path)

    def test_load_scalar_document_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "scalar.yaml"
        path.write_text("just a string\n", encoding="utf-8")
        with pytest.raises(OntologyMappingError, match="root must be a mapping"):
            load_mapping_file(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
