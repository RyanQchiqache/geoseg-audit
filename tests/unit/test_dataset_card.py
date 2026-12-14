"""Tests for the dataset-card contract: parsing, validation, and round-trip."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from aerial_seg_lab.data.card import (
    CARD_SCHEMA_VERSION,
    DatasetCard,
    DatasetCardError,
    card_to_yaml,
    load_card_file,
    parse_card_document,
    write_card_file,
)


def _sample_document(**overrides: object) -> dict:
    document = {
        "name": "flair",
        "version": "1.0",
        "sensor": "airborne multispectral",
        "geography": "France",
        "annotation_source": "crowd-sourced",
        "season": "summer",
        "resolution": "0.30 m/pixel",
        "license": "CC-BY 4.0",
        "split_policy": "spatial-tile",
        "limitations": ["no night imagery", "cloudy frames excluded"],
    }
    document.update(overrides)
    return document


def _sample_card() -> DatasetCard:
    return DatasetCard(
        name="flair",
        version="1.0",
        sensor="airborne multispectral",
        geography="France",
        annotation_source="crowd-sourced",
        season="summer",
        resolution="0.30 m/pixel",
        license="CC-BY 4.0",
        split_policy="spatial-tile",
        limitations=("no night imagery", "cloudy frames excluded"),
    )


def _geo_metadata_overrides(**overrides: object) -> dict:
    """A valid set of the new optional geospatial/scene metadata fields."""
    fields = {
        "scene_group_id": "scene01",
        "sample_id_provenance": "normalized-relative-path",
        "crs": "EPSG:32631",
        "footprint": "POLYGON((2.35 48.85, 2.36 48.85, 2.36 48.86, 2.35 48.86, 2.35 48.85))",
        "geography_status": "known",
    }
    fields.update(overrides)
    return fields


def test_parse_valid_document_builds_card() -> None:
    card = parse_card_document(_sample_document())

    assert isinstance(card, DatasetCard)
    assert card.name == "flair"
    assert card.version == "1.0"
    assert card.sensor == "airborne multispectral"
    assert card.geography == "France"
    assert card.annotation_source == "crowd-sourced"
    assert card.season == "summer"
    assert card.resolution == "0.30 m/pixel"
    assert card.license == "CC-BY 4.0"
    assert card.split_policy == "spatial-tile"
    assert card.limitations == ("no night imagery", "cloudy frames excluded")
    assert card.schema_version == CARD_SCHEMA_VERSION


def test_parse_defaults_optional_fields_to_none() -> None:
    card = parse_card_document(
        {
            "name": "minimal",
            "version": "0.1",
            "sensor": "satellite",
            "geography": "Global",
            "annotation_source": "expert",
        }
    )

    assert card.season is None
    assert card.resolution is None
    assert card.license is None
    assert card.split_policy is None
    assert card.limitations == ()
    assert card.description is None
    assert card.url is None


def test_parse_records_provided_source_argument() -> None:
    card = parse_card_document(_sample_document(), source="from-caller")

    assert card.source == "from-caller"


def test_parse_document_source_wins_over_argument() -> None:
    card = parse_card_document(_sample_document(source="in-file"), source="from-caller")

    assert card.source == "in-file"


def test_parse_empty_limitations_list_is_accepted() -> None:
    card = parse_card_document(_sample_document(limitations=[]))

    assert card.limitations == ()


class TestRejects:
    def test_root_must_be_mapping(self) -> None:
        with pytest.raises(DatasetCardError, match="root must be a mapping"):
            parse_card_document(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_missing_name_is_rejected(self) -> None:
        document = _sample_document()
        del document["name"]
        with pytest.raises(DatasetCardError, match="name"):
            parse_card_document(document)

    def test_empty_name_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="name"):
            parse_card_document(_sample_document(name="   "))

    def test_missing_version_is_rejected(self) -> None:
        document = _sample_document()
        del document["version"]
        with pytest.raises(DatasetCardError, match="version"):
            parse_card_document(document)

    def test_missing_sensor_is_rejected(self) -> None:
        document = _sample_document()
        del document["sensor"]
        with pytest.raises(DatasetCardError, match="sensor"):
            parse_card_document(document)

    def test_missing_geography_is_rejected(self) -> None:
        document = _sample_document()
        del document["geography"]
        with pytest.raises(DatasetCardError, match="geography"):
            parse_card_document(document)

    def test_missing_annotation_source_is_rejected(self) -> None:
        document = _sample_document()
        del document["annotation_source"]
        with pytest.raises(DatasetCardError, match="annotation_source"):
            parse_card_document(document)

    def test_sensor_must_be_string(self) -> None:
        with pytest.raises(DatasetCardError, match="sensor"):
            parse_card_document(_sample_document(sensor=123))

    def test_unknown_root_key_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="Unknown keys"):
            parse_card_document(_sample_document(extras=True))

    def test_season_must_be_string_or_null(self) -> None:
        with pytest.raises(DatasetCardError, match="season"):
            parse_card_document(_sample_document(season=7))

    def test_limitations_must_be_a_list(self) -> None:
        with pytest.raises(DatasetCardError, match="limitations"):
            parse_card_document(_sample_document(limitations="not-a-list"))

    def test_limitations_entries_must_be_strings(self) -> None:
        with pytest.raises(DatasetCardError, match="limitations"):
            parse_card_document(_sample_document(limitations=["ok", 3]))

    def test_empty_limitation_entry_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="limitations"):
            parse_card_document(_sample_document(limitations=["   "]))

    def test_unsupported_schema_version_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="schema_version"):
            parse_card_document(_sample_document(schema_version=99))


class TestGeospatialMetadata:
    def test_old_card_without_new_fields_still_parses(self) -> None:
        card = parse_card_document(_sample_document())

        assert card.scene_group_id is None
        assert card.sample_id_provenance is None
        assert card.crs is None
        assert card.footprint is None
        assert card.geography_status is None

    def test_parse_valid_new_metadata(self) -> None:
        card = parse_card_document(
            _sample_document(**_geo_metadata_overrides())
        )

        assert card.scene_group_id == "scene01"
        assert card.sample_id_provenance == "normalized-relative-path"
        assert card.crs == "EPSG:32631"
        assert card.footprint.startswith("POLYGON(")
        assert card.geography_status == "known"

    def test_parse_explicit_unknown_metadata(self) -> None:
        card = parse_card_document(
            _sample_document(
                scene_group_id=None,
                sample_id_provenance=None,
                crs=None,
                footprint=None,
                geography_status="unknown",
            )
        )

        assert card.scene_group_id is None
        assert card.sample_id_provenance is None
        assert card.crs is None
        assert card.footprint is None
        assert card.geography_status == "unknown"

    def test_parse_explicit_unavailable_metadata(self) -> None:
        card = parse_card_document(
            _sample_document(geography_status="unavailable")
        )

        assert card.geography_status == "unavailable"

    def test_all_new_fields_nullable(self) -> None:
        card = parse_card_document(
            _sample_document(
                scene_group_id=None,
                sample_id_provenance=None,
                crs=None,
                footprint=None,
                geography_status=None,
            )
        )

        assert card.scene_group_id is None
        assert card.sample_id_provenance is None
        assert card.crs is None
        assert card.footprint is None
        assert card.geography_status is None

    def test_old_card_yaml_round_trips_to_none_fields(self, tmp_path: Path) -> None:
        card = _sample_card()
        path = tmp_path / "dataset_card.yaml"

        reloaded = load_card_file(write_card_file(card, path))

        assert reloaded.scene_group_id is None
        assert reloaded.sample_id_provenance is None
        assert reloaded.crs is None
        assert reloaded.footprint is None
        assert reloaded.geography_status is None


class TestGeospatialRejects:
    def test_invalid_geography_status_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="geography_status"):
            parse_card_document(_sample_document(geography_status="guessed"))

    def test_empty_geography_status_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="geography_status"):
            parse_card_document(_sample_document(geography_status="   "))

    def test_non_string_geography_status_is_rejected(self) -> None:
        with pytest.raises(DatasetCardError, match="geography_status"):
            parse_card_document(_sample_document(geography_status=7))

    def test_scene_group_id_must_be_string_or_null(self) -> None:
        with pytest.raises(DatasetCardError, match="scene_group_id"):
            parse_card_document(_sample_document(scene_group_id=42))

    def test_sample_id_provenance_must_be_string_or_null(self) -> None:
        with pytest.raises(DatasetCardError, match="sample_id_provenance"):
            parse_card_document(_sample_document(sample_id_provenance={"a": 1}))

    def test_crs_must_be_string_or_null(self) -> None:
        with pytest.raises(DatasetCardError, match="crs"):
            parse_card_document(_sample_document(crs=["EPSG:32631"]))

    def test_footprint_must_be_string_or_null(self) -> None:
        with pytest.raises(DatasetCardError, match="footprint"):
            parse_card_document(_sample_document(footprint={"ring": []}))


class TestGeospatialRoundTrip:
    def _full_geo_card(self) -> DatasetCard:
        return DatasetCard(
            name="flair",
            version="1.0",
            sensor="airborne multispectral",
            geography="France",
            annotation_source="crowd-sourced",
            season="summer",
            resolution="0.30 m/pixel",
            license="CC-BY 4.0",
            split_policy="spatial-tile",
            limitations=("no night imagery",),
            scene_group_id="scene01",
            sample_id_provenance="normalized-relative-path",
            crs="EPSG:32631",
            footprint="POLYGON((2.35 48.85, 2.36 48.85, 2.36 48.86, 2.35 48.86, 2.35 48.85))",
            geography_status="known",
        )

    def test_write_load_round_trip_preserves_new_fields(self, tmp_path: Path) -> None:
        card = self._full_geo_card()
        path = tmp_path / "dataset_card.yaml"

        reloaded = load_card_file(write_card_file(card, path))

        assert reloaded.scene_group_id == card.scene_group_id
        assert reloaded.sample_id_provenance == card.sample_id_provenance
        assert reloaded.crs == card.crs
        assert reloaded.footprint == card.footprint
        assert reloaded.geography_status == card.geography_status

    def test_card_to_yaml_is_deterministic_with_new_fields(self) -> None:
        card = self._full_geo_card()
        assert card_to_yaml(card) == card_to_yaml(card)
        assert card_to_yaml(card).endswith("\n")
        assert "geography_status: \"known\"" in card_to_yaml(card)

    def test_round_trip_is_byte_identical(self, tmp_path: Path) -> None:
        card = dataclasses.replace(self._full_geo_card(), source="dataset_card.yaml")
        path = tmp_path / "dataset_card.yaml"

        write_card_file(card, path)
        first = path.read_text(encoding="utf-8")
        reloaded = load_card_file(path)
        second = card_to_yaml(reloaded)

        assert first == second


class TestRoundTrip:
    def test_write_load_round_trip_is_faithful(self, tmp_path: Path) -> None:
        card = _sample_card()
        path = tmp_path / "nested" / "dataset_card.yaml"

        written = write_card_file(card, path)

        assert written == path
        assert path.is_file()
        reloaded = load_card_file(path)

        assert reloaded.name == card.name
        assert reloaded.version == card.version
        assert reloaded.sensor == card.sensor
        assert reloaded.geography == card.geography
        assert reloaded.annotation_source == card.annotation_source
        assert reloaded.season == card.season
        assert reloaded.resolution == card.resolution
        assert reloaded.license == card.license
        assert reloaded.split_policy == card.split_policy
        assert reloaded.limitations == card.limitations
        assert reloaded.schema_version == card.schema_version

    def test_write_load_round_trip_preserves_source_when_set(self, tmp_path: Path) -> None:
        card = dataclasses.replace(
            _sample_card(), source="https://example.org/flair"
        )
        path = tmp_path / "dataset_card.yaml"

        reloaded = load_card_file(write_card_file(card, path))

        assert reloaded.source == "https://example.org/flair"

    def test_write_then_reload_uses_file_path_as_default_source(self, tmp_path: Path) -> None:
        card = DatasetCard(
            name="minimal",
            version="0.1",
            sensor="satellite",
            geography="Global",
            annotation_source="expert",
        )
        path = tmp_path / "dataset_card.yaml"

        reloaded = load_card_file(write_card_file(card, path))

        assert reloaded.source == path.as_posix()

    def test_card_to_yaml_is_stable_and_deterministic(self) -> None:
        card = _sample_card()
        assert card_to_yaml(card) == card_to_yaml(card)
        assert card_to_yaml(card).endswith("\n")

    def test_card_to_yaml_is_byte_stable_across_constructions(self) -> None:
        a = _sample_card()
        b = DatasetCard(
            name=a.name,
            version=a.version,
            sensor=a.sensor,
            geography=a.geography,
            annotation_source=a.annotation_source,
            season=a.season,
            resolution=a.resolution,
            license=a.license,
            split_policy=a.split_policy,
            limitations=a.limitations,
        )
        assert card_to_yaml(a) == card_to_yaml(b)

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetCardError, match="cannot read"):
            load_card_file(tmp_path / "absent" / "dataset_card.yaml")

    def test_load_invalid_yaml_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("name: [unclosed\n  sensor: ", encoding="utf-8")
        with pytest.raises(DatasetCardError, match="invalid YAML"):
            load_card_file(path)

    def test_load_scalar_document_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "scalar.yaml"
        path.write_text("just a string\n", encoding="utf-8")
        with pytest.raises(DatasetCardError, match="root must be a mapping"):
            load_card_file(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
