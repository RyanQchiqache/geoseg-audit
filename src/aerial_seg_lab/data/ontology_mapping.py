"""Versioned ontology-mapping contract.

A :class:`OntologyMapping` is a versioned, typed record of how the labels of one
source ontology correspond to the labels of one target ontology. It supports six
explicit relationship kinds:

``exact``       -- the source class maps one-to-one to a single target class.
``merge``       -- a source class collapses onto a target class shared with others.
``partial``     -- the source class corresponds only partially to one target class.
``source_only`` -- the source class has no target counterpart.
``target_only`` -- a target class with no source counterpart (target-side note).
``unknown``     -- the correspondence is unknown / not yet established.

Each relationship carries a provenance (who/what established it), a rationale
(why), and a reviewer status. The mapping's retained-label coverage is the
fraction of source classes that are retained (i.e. not ``source_only`` /
``unknown``) into the target space.

The parser is dependency-light (PyYAML only) and mirrors the
:class:`~aerial_seg_lab.data.classes` / :class:`~aerial_seg_lab.data.card`
contracts: frozen, validated dataclasses, deterministic YAML, faithful
round-trips. It never touches torch/cv2/rasterio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


MAPPING_SCHEMA_VERSION = 1

#: Recognised relationship kinds.
RELATIONSHIP_EXACT = "exact"
RELATIONSHIP_MERGE = "merge"
RELATIONSHIP_PARTIAL = "partial"
RELATIONSHIP_SOURCE_ONLY = "source_only"
RELATIONSHIP_TARGET_ONLY = "target_only"
RELATIONSHIP_UNKNOWN = "unknown"

#: Relationships that bind a source class to a target class (require target_class).
_TARGET_BINDING_RELATIONSHIPS = {
    RELATIONSHIP_EXACT,
    RELATIONSHIP_MERGE,
    RELATIONSHIP_PARTIAL,
}

#: Relationships that describe a source class with no/unclear target (no target_class).
_SOURCE_BINDING_RELATIONSHIPS = {RELATIONSHIP_SOURCE_ONLY, RELATIONSHIP_UNKNOWN}

#: All relationship kinds that may appear on a relationship record.
_ALL_RELATIONSHIPS = (
    RELATIONSHIP_EXACT,
    RELATIONSHIP_MERGE,
    RELATIONSHIP_PARTIAL,
    RELATIONSHIP_SOURCE_ONLY,
    RELATIONSHIP_TARGET_ONLY,
    RELATIONSHIP_UNKNOWN,
)

#: Reviewer statuses for a relationship.
REVIEW_UNREVIEWED = "unreviewed"
REVIEW_PROPOSED = "proposed"
REVIEW_APPROVED = "approved"
REVIEW_REJECTED = "rejected"
_VALID_REVIEW_STATUSES = {
    REVIEW_UNREVIEWED,
    REVIEW_PROPOSED,
    REVIEW_APPROVED,
    REVIEW_REJECTED,
}

#: Top-level keys an ontology-mapping may carry.
_ALLOWED_ROOT_KEYS = {
    "schema_version",
    "name",
    "version",
    "source_ontology",
    "target_ontology",
    "relationships",
    "target_only_classes",
    "provenance",
    "rationale",
    "retained_coverage",
    "source",
}

#: Per-relationship keys.
_ALLOWED_RELATIONSHIP_KEYS = {
    "source_class",
    "target_class",
    "relationship",
    "provenance",
    "rationale",
    "review_status",
}


class OntologyMappingError(ValueError):
    """Raised when an ontology mapping is malformed or internally inconsistent."""


@dataclass(frozen=True, slots=True)
class Relationship:
    """A single relationship between a source class and (optionally) a target class."""

    source_class: str
    relationship: str
    target_class: str | None = None
    provenance: str | None = None
    rationale: str | None = None
    review_status: str = REVIEW_UNREVIEWED

    def __post_init__(self) -> None:
        if not self.source_class.strip():
            raise OntologyMappingError("relationship.source_class must not be empty")
        if self.relationship not in _ALL_RELATIONSHIPS:
            raise OntologyMappingError(
                f"relationship must be one of {list(_ALL_RELATIONSHIPS)}; got {self.relationship!r}"
            )
        if self.review_status not in _VALID_REVIEW_STATUSES:
            raise OntologyMappingError(
                f"review_status must be one of {sorted(_VALID_REVIEW_STATUSES)}; "
                f"got {self.review_status!r}"
            )
        if self.relationship in _TARGET_BINDING_RELATIONSHIPS:
            if self.target_class is None or not self.target_class.strip():
                raise OntologyMappingError(
                    f"{self.relationship} relationships require a non-empty target_class"
                )
        elif self.relationship in _SOURCE_BINDING_RELATIONSHIPS:
            if self.target_class is not None and self.target_class.strip():
                raise OntologyMappingError(
                    f"{self.relationship} relationships must not carry a target_class"
                )
        else:  # target_only: a target-side note; not a per-source-class relationship.
            raise OntologyMappingError(
                "target_only is a target-side note; record it under 'target_only_classes' "
                "rather than as a relationship record"
            )


@dataclass(frozen=True, slots=True)
class OntologyMapping:
    """A versioned, reviewed mapping from a source ontology to a target ontology."""

    name: str
    version: str
    source_ontology: str
    target_ontology: str
    relationships: tuple[Relationship, ...]
    target_only_classes: tuple[str, ...] = field(default_factory=tuple)
    provenance: str | None = None
    rationale: str | None = None
    retained_coverage: float | None = None
    source: str | None = None
    schema_version: int = MAPPING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise OntologyMappingError("mapping name must not be empty")
        if not self.version.strip():
            raise OntologyMappingError("mapping version must not be empty")
        if not self.source_ontology.strip():
            raise OntologyMappingError("source_ontology must not be empty")
        if not self.target_ontology.strip():
            raise OntologyMappingError("target_ontology must not be empty")

        source_classes = [rel.source_class for rel in self.relationships]
        if len(source_classes) != len(set(source_classes)):
            raise OntologyMappingError(
                "a source class must not appear in more than one relationship record"
            )

        for index, item in enumerate(self.target_only_classes):
            if not isinstance(item, str) or not item.strip():
                raise OntologyMappingError(
                    f"target_only_classes[{index}] must be a non-empty string"
                )
        if len(self.target_only_classes) != len(set(self.target_only_classes)):
            raise OntologyMappingError("target_only_classes contains duplicates")

        if self.retained_coverage is not None:
            if isinstance(self.retained_coverage, bool) or not isinstance(
                self.retained_coverage, (int, float)
            ):
                raise OntologyMappingError("retained_coverage must be a number in [0, 1]")
            if not 0.0 <= float(self.retained_coverage) <= 1.0:
                raise OntologyMappingError("retained_coverage must be in [0, 1]")

    @property
    def retained_classes(self) -> tuple[str, ...]:
        """Source classes retained into the target space (not dropped)."""

        return tuple(
            rel.source_class
            for rel in self.relationships
            if rel.relationship not in (RELATIONSHIP_SOURCE_ONLY, RELATIONSHIP_UNKNOWN)
        )

    @property
    def computed_retained_coverage(self) -> float:
        """Fraction of source classes retained (not ``source_only`` / ``unknown``)."""

        source_classes = {rel.source_class for rel in self.relationships}
        total = len(source_classes)
        if total == 0:
            return 0.0
        retained = len(set(self.retained_classes))
        return float(retained) / float(total)


def _required_string(section: str, document: Mapping[str, Any], key: str) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value.strip():
        raise OntologyMappingError(f"{section}.{key} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise OntologyMappingError(f"{key} must be null or a non-empty string")
    return value.strip()


def _review_status(section: str, value: Any) -> str:
    if value is None:
        return REVIEW_UNREVIEWED
    if not isinstance(value, str) or value not in _VALID_REVIEW_STATUSES:
        raise OntologyMappingError(
            f"{section}.review_status must be one of {sorted(_VALID_REVIEW_STATUSES)}; "
            f"got {value!r}"
        )
    return value


def _coverage(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OntologyMappingError("retained_coverage must be a number in [0, 1]")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise OntologyMappingError("retained_coverage must be in [0, 1]")
    return number


def _string_list(value: Any, key: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise OntologyMappingError(f"{key} must be a list of strings")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise OntologyMappingError(f"{key}[{index}] must be a non-empty string")
        result.append(item.strip())
    return tuple(result)


def _reject_unknown(section: str, mapping: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise OntologyMappingError(f"Unknown keys in {section}: {unknown}")


def _parse_relationship(index: int, entry: Any) -> Relationship:
    if not isinstance(entry, Mapping):
        raise OntologyMappingError(f"relationship #{index} must be a mapping")
    _reject_unknown(f"relationship #{index}", entry, _ALLOWED_RELATIONSHIP_KEYS)

    source_class = _required_string(f"relationship #{index}", entry, "source_class")
    relationship = _required_string(f"relationship #{index}", entry, "relationship").casefold()
    if relationship not in _ALL_RELATIONSHIPS:
        raise OntologyMappingError(
            f"relationship #{index}.relationship must be one of {list(_ALL_RELATIONSHIPS)}; "
            f"got {relationship!r}"
        )
    target_class = _optional_string(entry.get("target_class"), "target_class")
    provenance = _optional_string(entry.get("provenance"), "provenance")
    rationale = _optional_string(entry.get("rationale"), "rationale")
    review_status = _review_status(f"relationship #{index}", entry.get("review_status"))

    try:
        return Relationship(
            source_class=source_class,
            relationship=relationship,
            target_class=target_class,
            provenance=provenance,
            rationale=rationale,
            review_status=review_status,
        )
    except OntologyMappingError as error:
        raise OntologyMappingError(f"relationship #{index}: {error}") from error


def parse_mapping_document(
    document: Mapping[str, Any],
    *,
    source: str | None = None,
) -> OntologyMapping:
    """Validate a parsed ontology-mapping and build an :class:`OntologyMapping`."""

    if not isinstance(document, Mapping):
        raise OntologyMappingError("ontology mapping root must be a mapping")
    _reject_unknown("ontology mapping root", document, _ALLOWED_ROOT_KEYS)

    schema_version = document.get("schema_version", MAPPING_SCHEMA_VERSION)
    if schema_version != MAPPING_SCHEMA_VERSION:
        raise OntologyMappingError(
            f"Unsupported schema_version {schema_version!r}; expected {MAPPING_SCHEMA_VERSION}"
        )

    name = _required_string("mapping", document, "name")
    version = _required_string("mapping", document, "version")
    source_ontology = _required_string("mapping", document, "source_ontology")
    target_ontology = _required_string("mapping", document, "target_ontology")

    relationships_raw = document.get("relationships")
    if not isinstance(relationships_raw, (list, tuple)) or not relationships_raw:
        raise OntologyMappingError("'relationships' must be a non-empty list")
    relationships = tuple(
        _parse_relationship(index, entry) for index, entry in enumerate(relationships_raw)
    )

    resolved_source = document.get("source")
    if resolved_source is None:
        resolved_source = source
    elif not isinstance(resolved_source, str):
        raise OntologyMappingError("source must be a string or null")

    return OntologyMapping(
        name=name,
        version=version,
        source_ontology=source_ontology,
        target_ontology=target_ontology,
        relationships=relationships,
        target_only_classes=_string_list(document.get("target_only_classes"), "target_only_classes"),
        provenance=_optional_string(document.get("provenance"), "provenance"),
        rationale=_optional_string(document.get("rationale"), "rationale"),
        retained_coverage=_coverage(document.get("retained_coverage")),
        source=resolved_source,
        schema_version=MAPPING_SCHEMA_VERSION,
    )


def load_mapping_file(path: str | Path) -> OntologyMapping:
    """Read an ``ontology_mapping.yaml`` file and build a validated mapping."""

    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as error:
        raise OntologyMappingError(f"cannot read ontology mapping {file_path}: {error}") from error

    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise OntologyMappingError(f"invalid YAML in {file_path}: {error}") from error

    return parse_mapping_document(document, source=file_path.as_posix())


def mapping_to_yaml(mapping: OntologyMapping) -> str:
    """Serialise an :class:`OntologyMapping` to a canonical, re-loadable YAML document.

    Key order is fixed and relationships keep their declaration order so
    ``load_mapping_file`` reproduces the mapping exactly.
    """

    def _quoted(value: str) -> str:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    lines: list[str] = [f"schema_version: {mapping.schema_version}"]
    lines.append(f"name: {_quoted(mapping.name)}")
    lines.append(f"version: {_quoted(mapping.version)}")
    lines.append(f"source_ontology: {_quoted(mapping.source_ontology)}")
    lines.append(f"target_ontology: {_quoted(mapping.target_ontology)}")
    if mapping.provenance is not None:
        lines.append(f"provenance: {_quoted(mapping.provenance)}")
    if mapping.rationale is not None:
        lines.append(f"rationale: {_quoted(mapping.rationale)}")
    if mapping.retained_coverage is not None:
        lines.append(f"retained_coverage: {mapping.retained_coverage!r}")
    lines.append("relationships:")
    for rel in mapping.relationships:
        lines.append(f"  - source_class: {_quoted(rel.source_class)}")
        lines.append(f"    relationship: {_quoted(rel.relationship)}")
        if rel.target_class is not None:
            lines.append(f"    target_class: {_quoted(rel.target_class)}")
        if rel.provenance is not None:
            lines.append(f"    provenance: {_quoted(rel.provenance)}")
        if rel.rationale is not None:
            lines.append(f"    rationale: {_quoted(rel.rationale)}")
        if rel.review_status != REVIEW_UNREVIEWED:
            lines.append(f"    review_status: {_quoted(rel.review_status)}")
    if mapping.target_only_classes:
        lines.append("target_only_classes:")
        for item in mapping.target_only_classes:
            lines.append(f"  - {_quoted(item)}")
    if mapping.source is not None:
        lines.append(f"source: {_quoted(mapping.source)}")
    return "\n".join(lines) + "\n"


def write_mapping_file(mapping: OntologyMapping, path: str | Path) -> Path:
    """Write ``mapping`` to ``path`` as an ontology-mapping file and return it."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(mapping_to_yaml(mapping), encoding="utf-8")
    return out
