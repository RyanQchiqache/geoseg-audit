"""Classes file contract.

A ``classes.yaml`` file is the dataset-owned label ontology for the folder
adapter. It is the single source of truth for the class names, the raw IDs
stored in the masks, the contiguous zero-based train IDs consumed by a model,
an optional ignore ID, and optional visualization colors.

The parser is deliberately dependency-light (PyYAML only) and reuses
:class:`~aerial_seg_lab.data.ontology.LabelOntology` /
:class:`~aerial_seg_lab.data.ontology.ClassDefinition` so a dynamic ontology is
indistinguishable from a built-in one once loaded. It never touches
torch/cv2/rasterio, keeping the framework importable without them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology

#: Top-level keys a classes file may carry.
_ALLOWED_ROOT_KEYS = {"name", "source", "ignore_index", "classes"}
#: Per-class keys. ``raw_id`` and ``name`` are required; ``train_id`` is
#: required in practice (validated for contiguity); ``color`` is optional.
_ALLOWED_CLASS_KEYS = {"raw_id", "train_id", "name", "color"}
#: Sentinel color applied when a class omits ``color``.
_DEFAULT_COLOR = (0, 0, 0)


class ClassesFileError(ValueError):
    """Raised when a classes file is malformed or internally inconsistent."""


def _integer(field: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ClassesFileError(f"{field} must be an integer, got {value!r}")
    return value


def _non_negative_int(field: str, value: Any) -> int:
    number = _integer(field, value)
    if number < 0:
        raise ClassesFileError(f"{field} must be non-negative, got {number}")
    return number


def _name(field: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ClassesFileError(f"{field} must be a non-empty string")
    return value


def _color(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ClassesFileError(f"color must be a 3-element RGB list, got {value!r}")
    channels = [_non_negative_int("color channel", channel) for channel in value]
    if any(channel > 255 for channel in channels):
        raise ClassesFileError(f"color channels must be in [0, 255], got {value!r}")
    return (channels[0], channels[1], channels[2])


def _reject_unknown(section: str, mapping: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ClassesFileError(f"Unknown keys in {section}: {unknown}")


def parse_classes_document(
    document: Mapping[str, Any],
    *,
    source: str | None = None,
) -> LabelOntology:
    """Validate a parsed classes mapping and build a ``LabelOntology`` from it.

    ``source`` records the provenance (e.g. a file path or adapter) of the
    ontology. When omitted, the ontology's ``source`` is ``None``.
    """

    if not isinstance(document, Mapping):
        raise ClassesFileError("classes root must be a mapping")
    _reject_unknown("classes file root", document, _ALLOWED_ROOT_KEYS)

    name = _name("name", document.get("name"))

    classes_raw = document.get("classes")
    if not isinstance(classes_raw, (list, tuple)) or not classes_raw:
        raise ClassesFileError("'classes' must be a non-empty list")

    classes: list[ClassDefinition] = []
    for index, entry in enumerate(classes_raw):
        if not isinstance(entry, Mapping):
            raise ClassesFileError(f"class #{index} must be a mapping")
        _reject_unknown(f"class #{index}", entry, _ALLOWED_CLASS_KEYS)

        raw_id = _non_negative_int(f"class #{index} raw_id", entry.get("raw_id"))
        train_id = _non_negative_int(f"class #{index} train_id", entry.get("train_id"))
        class_name = _name(f"class #{index} name", entry.get("name"))
        color = _color(entry["color"]) if "color" in entry else _DEFAULT_COLOR
        classes.append(ClassDefinition(raw_id, train_id, class_name, color))

    ignore_index = document.get("ignore_index", 255)
    if ignore_index is not None:
        ignore_index = _non_negative_int("ignore_index", ignore_index)

    resolved_source = document.get("source")
    if resolved_source is None:
        resolved_source = source
    elif not isinstance(resolved_source, str):
        raise ClassesFileError("source must be a string or null")

    try:
        return LabelOntology(
            name=name,
            classes=tuple(classes),
            ignore_index=ignore_index,
            source=resolved_source,
        )
    except ValueError as error:
        raise ClassesFileError(str(error)) from error


def load_classes_file(path: str | Path) -> LabelOntology:
    """Read a ``classes.yaml`` file and build a validated ``LabelOntology``."""

    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ClassesFileError(f"cannot read classes file {file_path}: {error}") from error

    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ClassesFileError(f"invalid YAML in {file_path}: {error}") from error

    return parse_classes_document(document, source=file_path.as_posix())


def ontology_to_yaml(ontology: LabelOntology) -> str:
    """Serialise a ``LabelOntology`` to a canonical, re-loadable classes file.

    Output preserves class order and every field (raw_id, train_id, name,
    color, ignore_index, source) so ``load_classes_file`` reproduces the
    ontology exactly.
    """

    lines: list[str] = []
    if ontology.source:
        source_value = ontology.source.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'source: "{source_value}"')
    lines.append(f"name: {ontology.name!r}")
    if ontology.ignore_index != 255:
        lines.append(f"ignore_index: {ontology.ignore_index}")
    lines.append("classes:")
    for item in ontology.classes:
        lines.append(f"  - raw_id: {item.raw_id}")
        lines.append(f"    train_id: {item.train_id}")
        lines.append(f"    name: {item.name!r}")
        lines.append(f"    color: [{item.color[0]}, {item.color[1]}, {item.color[2]}]")
    return "\n".join(lines) + "\n"


def write_classes_file(ontology: LabelOntology, path: str | Path) -> Path:
    """Write ``ontology`` to ``path`` as a classes file and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ontology_to_yaml(ontology), encoding="utf-8")
    return out
