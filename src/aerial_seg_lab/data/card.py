"""Dataset card contract.

A ``dataset_card.yaml`` is a versioned, typed record of *what* a dataset is and
*where it came from*, independent of its labels: the sensor that captured it,
its geography, the season of acquisition, the ground-sample resolution, the
annotation source, the license, the split policy, and any known limitations.

The parser is deliberately dependency-light (PyYAML only) and mirrors the
:class:`~aerial_seg_lab.data.classes` contract: a frozen, validated
dataclass with fail-fast field checks, a deterministic YAML serialisation, and a
faithful write/load round-trip. It never touches torch/cv2/rasterio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


CARD_SCHEMA_VERSION = 1

#: Top-level keys a dataset card may carry.
_ALLOWED_ROOT_KEYS = {
    "schema_version",
    "name",
    "version",
    "sensor",
    "geography",
    "season",
    "resolution",
    "annotation_source",
    "license",
    "split_policy",
    "limitations",
    "description",
    "url",
    "source",
    "scene_group_id",
    "sample_id_provenance",
    "crs",
    "footprint",
    "geography_status",
}

#: Permitted values for :attr:`DatasetCard.geography_status`.
#: Anything else (or an explicit null) is rejected / left unset; geography is
#: never inferred from filenames.
GEOGRAPHY_STATUSES = ("known", "unknown", "unavailable")


class DatasetCardError(ValueError):
    """Raised when a dataset card is malformed or internally inconsistent."""


@dataclass(frozen=True, slots=True)
class DatasetCard:
    """A typed, versioned description of one dataset's provenance and scope."""

    name: str
    version: str
    sensor: str
    geography: str
    annotation_source: str
    season: str | None = None
    resolution: str | None = None
    license: str | None = None
    split_policy: str | None = None
    limitations: tuple[str, ...] = field(default_factory=tuple)
    description: str | None = None
    url: str | None = None
    source: str | None = None
    scene_group_id: str | None = None
    sample_id_provenance: str | None = None
    crs: str | None = None
    footprint: str | None = None
    geography_status: str | None = None
    schema_version: int = CARD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise DatasetCardError("card name must not be empty")
        if not self.version.strip():
            raise DatasetCardError("card version must not be empty")
        if not self.sensor.strip():
            raise DatasetCardError("sensor must not be empty")
        if not self.geography.strip():
            raise DatasetCardError("geography must not be empty")
        if not self.annotation_source.strip():
            raise DatasetCardError("annotation_source must not be empty")
        if self.geography_status is not None and self.geography_status not in GEOGRAPHY_STATUSES:
            raise DatasetCardError(
                f"geography_status must be one of {list(GEOGRAPHY_STATUSES)} or null, "
                f"got {self.geography_status!r}"
            )


def _required_string(section: str, document: Mapping[str, Any], key: str) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetCardError(f"{section}.{key} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DatasetCardError(f"{key} must be null or a non-empty string")
    return value.strip()


def _geography_status(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in GEOGRAPHY_STATUSES:
        raise DatasetCardError(
            f"geography_status must be one of {list(GEOGRAPHY_STATUSES)} or null, "
            f"got {value!r}"
        )
    return value


def _string_list(value: Any, key: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise DatasetCardError(f"{key} must be a list of strings")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise DatasetCardError(f"{key}[{index}] must be a non-empty string")
        result.append(item.strip())
    return tuple(result)


def _reject_unknown(section: str, mapping: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise DatasetCardError(f"Unknown keys in {section}: {unknown}")


def parse_card_document(
    document: Mapping[str, Any],
    *,
    source: str | None = None,
) -> DatasetCard:
    """Validate a parsed dataset-card mapping and build a :class:`DatasetCard`."""

    if not isinstance(document, Mapping):
        raise DatasetCardError("dataset card root must be a mapping")
    _reject_unknown("dataset card root", document, _ALLOWED_ROOT_KEYS)

    schema_version = document.get("schema_version", CARD_SCHEMA_VERSION)
    if schema_version != CARD_SCHEMA_VERSION:
        raise DatasetCardError(
            f"Unsupported schema_version {schema_version!r}; expected {CARD_SCHEMA_VERSION}"
        )

    name = _required_string("card", document, "name")
    version = _required_string("card", document, "version")
    sensor = _required_string("card", document, "sensor")
    geography = _required_string("card", document, "geography")
    annotation_source = _required_string("card", document, "annotation_source")

    resolved_source = document.get("source")
    if resolved_source is None:
        resolved_source = source
    elif not isinstance(resolved_source, str):
        raise DatasetCardError("source must be a string or null")

    return DatasetCard(
        name=name,
        version=version,
        sensor=sensor,
        geography=geography,
        annotation_source=annotation_source,
        season=_optional_string(document.get("season"), "season"),
        resolution=_optional_string(document.get("resolution"), "resolution"),
        license=_optional_string(document.get("license"), "license"),
        split_policy=_optional_string(document.get("split_policy"), "split_policy"),
        limitations=_string_list(document.get("limitations"), "limitations"),
        description=_optional_string(document.get("description"), "description"),
        url=_optional_string(document.get("url"), "url"),
        source=resolved_source,
        scene_group_id=_optional_string(document.get("scene_group_id"), "scene_group_id"),
        sample_id_provenance=_optional_string(
            document.get("sample_id_provenance"), "sample_id_provenance"
        ),
        crs=_optional_string(document.get("crs"), "crs"),
        footprint=_optional_string(document.get("footprint"), "footprint"),
        geography_status=_geography_status(document.get("geography_status")),
        schema_version=CARD_SCHEMA_VERSION,
    )


def load_card_file(path: str | Path) -> DatasetCard:
    """Read a ``dataset_card.yaml`` file and build a validated :class:`DatasetCard`."""

    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as error:
        raise DatasetCardError(f"cannot read dataset card {file_path}: {error}") from error

    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise DatasetCardError(f"invalid YAML in {file_path}: {error}") from error

    return parse_card_document(document, source=file_path.as_posix())


def card_to_yaml(card: DatasetCard) -> str:
    """Serialise a :class:`DatasetCard` to a canonical, re-loadable YAML document.

    Key order is fixed and every field is emitted explicitly so
    ``load_card_file`` reproduces the card exactly.
    """

    def _quoted(value: str) -> str:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    lines: list[str] = [f"schema_version: {card.schema_version}"]
    lines.append(f"name: {_quoted(card.name)}")
    lines.append(f"version: {_quoted(card.version)}")
    lines.append(f"sensor: {_quoted(card.sensor)}")
    lines.append(f"geography: {_quoted(card.geography)}")
    lines.append(f"annotation_source: {_quoted(card.annotation_source)}")
    if card.season is not None:
        lines.append(f"season: {_quoted(card.season)}")
    if card.resolution is not None:
        lines.append(f"resolution: {_quoted(card.resolution)}")
    if card.license is not None:
        lines.append(f"license: {_quoted(card.license)}")
    if card.split_policy is not None:
        lines.append(f"split_policy: {_quoted(card.split_policy)}")
    if card.limitations:
        lines.append("limitations:")
        for item in card.limitations:
            lines.append(f"  - {_quoted(item)}")
    if card.description is not None:
        lines.append(f"description: {_quoted(card.description)}")
    if card.url is not None:
        lines.append(f"url: {_quoted(card.url)}")
    if card.source is not None:
        lines.append(f"source: {_quoted(card.source)}")
    if card.scene_group_id is not None:
        lines.append(f"scene_group_id: {_quoted(card.scene_group_id)}")
    if card.sample_id_provenance is not None:
        lines.append(f"sample_id_provenance: {_quoted(card.sample_id_provenance)}")
    if card.crs is not None:
        lines.append(f"crs: {_quoted(card.crs)}")
    if card.footprint is not None:
        lines.append(f"footprint: {_quoted(card.footprint)}")
    if card.geography_status is not None:
        lines.append(f"geography_status: {_quoted(card.geography_status)}")
    return "\n".join(lines) + "\n"


def write_card_file(card: DatasetCard, path: str | Path) -> Path:
    """Write ``card`` to ``path`` as a dataset-card file and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(card_to_yaml(card), encoding="utf-8")
    return out
