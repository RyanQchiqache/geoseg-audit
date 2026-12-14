"""Tests for GSA-008: spatial metadata validation (CRS + footprint)."""

from __future__ import annotations

import json

import pytest

import aerial_seg_lab.data.spatial as spatial
from aerial_seg_lab.data.card import DatasetCard
from aerial_seg_lab.data.spatial import (
    SPATIAL_SCHEMA_VERSION,
    SPATIAL_STATUS_CRS_MISMATCH,
    SPATIAL_STATUS_INVALID_CRS,
    SPATIAL_STATUS_MALFORMED_GEOMETRY,
    SPATIAL_STATUS_MISSING,
    SPATIAL_STATUS_UNAVAILABLE,
    SPATIAL_STATUS_VALID,
    SpatialValidationResult,
    geo_available,
    validate_card_spatial,
    validate_spatial_metadata,
)

GEOG_CRS = "EPSG:4326"
PROJ_CRS = "EPSG:32633"
GEOG_FOOTPRINT = "POLYGON((2.35 48.85, 2.36 48.85, 2.36 48.86, 2.35 48.86, 2.35 48.85))"
PROJ_FOOTPRINT = "POLYGON((500000 5430000, 500010 5430000, 500010 5430010, 500000 5430010, 500000 5430000))"


# -- status helpers ------------------------------------------------------------


def _status(**kwargs: object) -> str:
    return validate_spatial_metadata(**kwargs).status  # type: ignore[arg-type]


def _card(**overrides: object) -> DatasetCard:
    base = dict(
        name="test",
        version="1.0",
        sensor="rgb",
        geography="France",
        annotation_source="auto",
    )
    base.update(overrides)
    return DatasetCard(**base)


# -- valid --------------------------------------------------------------------


def test_valid_geographic_crs_and_footprint() -> None:
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint=GEOG_FOOTPRINT)

    assert result.status == SPATIAL_STATUS_VALID
    assert result.ok is True
    assert result.is_error is False
    assert result.crs == GEOG_CRS
    assert result.footprint == GEOG_FOOTPRINT


def test_valid_projected_crs_and_footprint() -> None:
    result = validate_spatial_metadata(crs=PROJ_CRS, footprint=PROJ_FOOTPRINT)

    assert result.status == SPATIAL_STATUS_VALID
    assert result.ok is True


def test_valid_point_footprint() -> None:
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint="POINT(2.35 48.85)")

    assert result.status == SPATIAL_STATUS_VALID


def test_valid_geojson_footprint() -> None:
    gj = '{"type": "Polygon", "coordinates": [[[2.35, 48.85], [2.36, 48.85], [2.36, 48.86], [2.35, 48.86], [2.35, 48.85]]]}'
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint=gj)

    assert result.status == SPATIAL_STATUS_VALID


# -- missing ------------------------------------------------------------------


def test_missing_when_both_none() -> None:
    result = validate_spatial_metadata()

    assert result.status == SPATIAL_STATUS_MISSING
    assert result.ok is False
    assert result.crs is None
    assert result.footprint is None


def test_missing_when_crs_none() -> None:
    assert _status(crs=None, footprint=GEOG_FOOTPRINT) == SPATIAL_STATUS_MISSING


def test_missing_when_footprint_none() -> None:
    assert _status(crs=GEOG_CRS, footprint=None) == SPATIAL_STATUS_MISSING


# -- invalid_crs ---------------------------------------------------------------


def test_invalid_crs() -> None:
    result = validate_spatial_metadata(crs="not-a-real-crs-xyz", footprint=GEOG_FOOTPRINT)

    assert result.status == SPATIAL_STATUS_INVALID_CRS
    assert result.is_error is True
    assert result.ok is False


def test_invalid_crs_takes_priority_over_malformed() -> None:
    result = validate_spatial_metadata(crs="bogus", footprint="not-wkt")

    assert result.status == SPATIAL_STATUS_INVALID_CRS


# -- malformed_geometry --------------------------------------------------------


def test_malformed_wkt() -> None:
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint="not-valid-wkt")

    assert result.status == SPATIAL_STATUS_MALFORMED_GEOMETRY
    assert result.is_error is True


def test_malformed_geojson() -> None:
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint='{"type": "Bogus"}')

    assert result.status == SPATIAL_STATUS_MALFORMED_GEOMETRY


def test_empty_geometry_is_malformed() -> None:
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint="GEOMETRYCOLLECTION EMPTY")

    assert result.status == SPATIAL_STATUS_MALFORMED_GEOMETRY


# -- crs_mismatch --------------------------------------------------------------


def test_crs_mismatch_geographic_coords_under_projected_crs() -> None:
    result = validate_spatial_metadata(crs=PROJ_CRS, footprint=GEOG_FOOTPRINT)

    assert result.status == SPATIAL_STATUS_CRS_MISMATCH
    assert result.is_error is True


def test_crs_mismatch_out_of_bounds_geographic() -> None:
    result = validate_spatial_metadata(
        crs=GEOG_CRS,
        footprint="POLYGON((200 0, 201 0, 201 1, 200 1, 200 0))",
    )

    assert result.status == SPATIAL_STATUS_CRS_MISMATCH


# -- unavailable ---------------------------------------------------------------


def test_unavailable_when_deps_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spatial, "geo_available", lambda: False)

    result = validate_spatial_metadata(crs=GEOG_CRS, footprint=GEOG_FOOTPRINT)

    assert result.status == SPATIAL_STATUS_UNAVAILABLE
    assert result.ok is False


def test_unavailable_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spatial, "geo_available", lambda: False)

    result = validate_spatial_metadata(crs="bogus", footprint="bad")

    assert result.status == SPATIAL_STATUS_UNAVAILABLE


def test_missing_short_circuits_before_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spatial, "geo_available", lambda: False)

    result = validate_spatial_metadata()

    assert result.status == SPATIAL_STATUS_MISSING


# -- card integration ----------------------------------------------------------


def test_validate_card_spatial_valid() -> None:
    card = _card(crs=GEOG_CRS, footprint=GEOG_FOOTPRINT)
    result = validate_card_spatial(card)

    assert result.status == SPATIAL_STATUS_VALID


def test_validate_card_spatial_missing() -> None:
    card = _card()
    result = validate_card_spatial(card)

    assert result.status == SPATIAL_STATUS_MISSING


def test_validate_card_spatial_invalid_crs() -> None:
    card = _card(crs="bogus", footprint=GEOG_FOOTPRINT)
    result = validate_card_spatial(card)

    assert result.status == SPATIAL_STATUS_INVALID_CRS


# -- to_dict / serialisation ---------------------------------------------------


def test_to_dict_is_json_serialisable() -> None:
    result = validate_spatial_metadata(crs=GEOG_CRS, footprint=GEOG_FOOTPRINT)
    payload = result.to_dict()

    assert payload["schema_version"] == SPATIAL_SCHEMA_VERSION
    assert payload["status"] == SPATIAL_STATUS_VALID
    assert payload["ok"] is True
    json.dumps(payload)


def test_to_dict_missing() -> None:
    payload = validate_spatial_metadata().to_dict()

    assert payload["status"] == SPATIAL_STATUS_MISSING
    assert payload["ok"] is False
    assert payload["crs"] is None


def test_result_is_frozen() -> None:
    result = validate_spatial_metadata()

    with pytest.raises(AttributeError):
        result.status = SPATIAL_STATUS_VALID  # type: ignore[misc]


# -- determinism ---------------------------------------------------------------


def test_deterministic_results() -> None:
    a = validate_spatial_metadata(crs=GEOG_CRS, footprint=GEOG_FOOTPRINT)
    b = validate_spatial_metadata(crs=GEOG_CRS, footprint=GEOG_FOOTPRINT)

    assert a == b
    assert a.to_dict() == b.to_dict()


def test_deterministic_missing() -> None:
    assert validate_spatial_metadata().to_dict() == validate_spatial_metadata().to_dict()


# -- exports -------------------------------------------------------------------


def test_geo_available_reflects_installation() -> None:
    assert isinstance(geo_available(), bool)


def test_status_constants_are_distinct() -> None:
    statuses = {
        SPATIAL_STATUS_VALID,
        SPATIAL_STATUS_MISSING,
        SPATIAL_STATUS_UNAVAILABLE,
        SPATIAL_STATUS_INVALID_CRS,
        SPATIAL_STATUS_MALFORMED_GEOMETRY,
        SPATIAL_STATUS_CRS_MISMATCH,
    }

    assert len(statuses) == 6
