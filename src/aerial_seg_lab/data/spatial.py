"""Spatial metadata validation: typed CRS and footprint checks.

This module is the *auditing foundation* for geographic provenance. It inspects
the optional ``crs`` and ``footprint`` fields of a dataset card and reports a
clear, deterministic status; it does not change any training, evaluation, or
data-reading behaviour. It is deliberately dependency-light at import time:
``shapely`` and ``pyproj`` are only imported inside the validation functions,
so ordinary non-spatial RGB workflows stay importable without the optional
``[geo]`` dependency group.

Six statuses are produced (exactly one per call):

* ``valid`` -- both ``crs`` and ``footprint`` are present, parse cleanly, and
  the footprint coordinates are compatible with the CRS kind.
* ``missing`` -- fewer than both fields are present (neither, or only one); a
  complete spatial record requires both, so an incomplete record is reported,
  never treated as a pass.
* ``unavailable`` -- both fields are present but the optional
  ``shapely``/``pyproj`` dependencies are not installed, so validation cannot
  proceed.
* ``invalid_crs`` -- a ``crs`` is present but cannot be parsed.
* ``malformed_geometry`` -- a ``footprint`` is present but is unparseable or
  empty.
* ``crs_mismatch`` -- the footprint coordinates are incompatible with the
  declared CRS kind (e.g. degree-scale coordinates under a projected CRS, or
  out-of-bounds coordinates under a geographic CRS).

Missing evidence is always reported -- never treated as a pass. Spatial
information is never inferred from filenames. Spatial overlap, buffer, and
distance checks are intentionally NOT implemented here (GSA-009/010).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aerial_seg_lab.data.card import DatasetCard

#: Spatial-validation record schema version (stable, serialisable).
SPATIAL_SCHEMA_VERSION = 1

# Status identifiers (stable, serialisable strings).
SPATIAL_STATUS_VALID = "valid"
SPATIAL_STATUS_MISSING = "missing"
SPATIAL_STATUS_UNAVAILABLE = "unavailable"
SPATIAL_STATUS_INVALID_CRS = "invalid_crs"
SPATIAL_STATUS_MALFORMED_GEOMETRY = "malformed_geometry"
SPATIAL_STATUS_CRS_MISMATCH = "crs_mismatch"


@dataclass(frozen=True, slots=True)
class SpatialValidationResult:
    """A deterministic, serialisable spatial-metadata validation result."""

    status: str
    detail: str
    crs: str | None = None
    footprint: str | None = None

    @property
    def ok(self) -> bool:
        """True only when the metadata fully validated as ``valid``."""

        return self.status == SPATIAL_STATUS_VALID

    @property
    def is_error(self) -> bool:
        """True for the three hard-error statuses (invalid, malformed, mismatch)."""

        return self.status in (
            SPATIAL_STATUS_INVALID_CRS,
            SPATIAL_STATUS_MALFORMED_GEOMETRY,
            SPATIAL_STATUS_CRS_MISMATCH,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SPATIAL_SCHEMA_VERSION,
            "status": self.status,
            "detail": self.detail,
            "crs": self.crs,
            "footprint": self.footprint,
            "ok": self.ok,
        }


def geo_available() -> bool:
    """True when the optional ``shapely`` and ``pyproj`` dependencies are importable."""

    return find_spec("shapely") is not None and find_spec("pyproj") is not None


def _parse_crs(crs: str) -> Any:
    """Parse ``crs`` into a ``pyproj.CRS``; return ``None`` on any parse failure."""

    import pyproj

    try:
        return pyproj.CRS.from_user_input(crs)
    except Exception:  # noqa: BLE001 - any CRSError / parse failure -> invalid
        return None


def _parse_footprint(footprint: str) -> Any:
    """Parse a WKT or GeoJSON ``footprint`` into a Shapely geometry.

    Returns the geometry (which may be empty) or ``None`` when the text cannot
    be parsed at all.
    """

    import shapely

    text = footprint.strip()
    if text[:1] in ("{", "["):
        try:
            return shapely.from_geojson(text)
        except Exception:  # noqa: BLE001 - bad GeoJSON -> malformed
            return None
    try:
        return shapely.from_wkt(text)
    except Exception:  # noqa: BLE001 - bad WKT -> malformed
        return None


def _footprint_matches_crs(geometry: Any, crs: Any) -> bool:
    """True when the footprint coordinates are compatible with the CRS kind.

    A geographic CRS is expected to carry degree coordinates (longitude in
    ``[-180, 180]``, latitude in ``[-90, 90]``); a projected CRS is expected to
    carry planar (metre-scale) coordinates, so degree-scale values are a
    mismatch. Geometries with no coordinates are treated as compatible (their
    emptiness is reported separately as ``malformed_geometry``).
    """

    import shapely

    try:
        coords = shapely.get_coordinates(geometry)
    except Exception:  # noqa: BLE001 - no coordinates to compare -> compatible
        return True
    if coords.size == 0:
        return True

    x = coords[:, 0]
    y = coords[:, 1]
    if crs.is_geographic:
        return bool(
            (abs(x) <= 180.0).all()
            and (abs(y) <= 90.0).all()
        )
    # Projected CRS: degree-scale coordinates indicate a mismatch.
    return not (
        bool((abs(x) <= 180.0).all()) and bool((abs(y) <= 90.0).all())
    )


def validate_spatial_metadata(
    *,
    crs: str | None = None,
    footprint: str | None = None,
) -> SpatialValidationResult:
    """Validate optional CRS and footprint metadata and return a result.

    Statuses are resolved in a fixed priority order (first match wins):

    1. ``missing`` -- fewer than both fields are present (neither, or only one).
       A complete spatial record requires both a CRS and a footprint; an
       incomplete record is reported as missing, never treated as a pass.
    2. ``unavailable`` -- both fields present but ``shapely``/``pyproj`` are not
       installed.
    3. ``invalid_crs`` -- a ``crs`` is present but unparseable.
    4. ``malformed_geometry`` -- a ``footprint`` is present but unparseable or
       empty.
    5. ``crs_mismatch`` -- both parse but the coordinates are incompatible with
       the CRS kind.
    6. ``valid`` -- both parse and are consistent.

    No exception is raised for any of these data conditions; a result with the
    matching status is always returned.
    """

    has_crs = crs is not None
    has_footprint = footprint is not None

    if not (has_crs and has_footprint):
        if not has_crs and not has_footprint:
            detail = "no crs or footprint metadata provided; spatial validation skipped"
        elif has_crs:
            detail = "incomplete spatial metadata: only crs provided (both crs and footprint required)"
        else:
            detail = "incomplete spatial metadata: only footprint provided (both crs and footprint required)"
        return SpatialValidationResult(
            status=SPATIAL_STATUS_MISSING,
            detail=detail,
            crs=crs,
            footprint=footprint,
        )

    if not geo_available():
        return SpatialValidationResult(
            status=SPATIAL_STATUS_UNAVAILABLE,
            detail=(
                "crs/footprint metadata present but 'shapely'/'pyproj' are not "
                "installed; spatial validation unavailable"
            ),
            crs=crs,
            footprint=footprint,
        )

    parsed_crs = _parse_crs(crs) if has_crs else None
    if has_crs and parsed_crs is None:
        return SpatialValidationResult(
            status=SPATIAL_STATUS_INVALID_CRS,
            detail=f"crs {crs!r} could not be parsed",
            crs=crs,
            footprint=footprint,
        )

    if has_footprint:
        geometry = _parse_footprint(footprint)
        if geometry is None:
            return SpatialValidationResult(
                status=SPATIAL_STATUS_MALFORMED_GEOMETRY,
                detail="footprint could not be parsed as WKT or GeoJSON",
                crs=crs,
                footprint=footprint,
            )
        if geometry.is_empty:
            return SpatialValidationResult(
                status=SPATIAL_STATUS_MALFORMED_GEOMETRY,
                detail="footprint geometry is empty",
                crs=crs,
                footprint=footprint,
            )

    if has_crs and has_footprint and not _footprint_matches_crs(geometry, parsed_crs):
        return SpatialValidationResult(
            status=SPATIAL_STATUS_CRS_MISMATCH,
            detail=(
                "footprint coordinates are incompatible with the declared CRS kind "
                "(degree-scale coordinates under a projected CRS, or out-of-bounds "
                "coordinates under a geographic CRS)"
            ),
            crs=crs,
            footprint=footprint,
        )

    return SpatialValidationResult(
        status=SPATIAL_STATUS_VALID,
        detail="crs and footprint metadata are present, parse cleanly, and are consistent",
        crs=crs,
        footprint=footprint,
    )


def validate_card_spatial(card: "DatasetCard") -> SpatialValidationResult:
    """Validate a :class:`~aerial_seg_lab.data.card.DatasetCard`'s spatial fields.

    Reads the card's ``crs`` and ``footprint`` fields and delegates to
    :func:`validate_spatial_metadata`. A card with neither field yields a
    ``missing`` status (reported, never treated as a pass).
    """

    return validate_spatial_metadata(
        crs=card.crs,
        footprint=card.footprint,
    )


__all__ = [
    "SPATIAL_SCHEMA_VERSION",
    "SPATIAL_STATUS_CRS_MISMATCH",
    "SPATIAL_STATUS_INVALID_CRS",
    "SPATIAL_STATUS_MALFORMED_GEOMETRY",
    "SPATIAL_STATUS_MISSING",
    "SPATIAL_STATUS_UNAVAILABLE",
    "SPATIAL_STATUS_VALID",
    "SpatialValidationResult",
    "geo_available",
    "validate_card_spatial",
    "validate_spatial_metadata",
]
