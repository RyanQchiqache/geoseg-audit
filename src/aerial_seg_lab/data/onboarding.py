"""Dataset onboarding (Milestone 2): draft ``classes.yaml`` and ``config.yaml``.

This is *Milestone 2* of the dataset-onboarding workflow (see
``docs/DATASET_ONBOARDING_TILING_ROADMAP.md`` stage 1). It builds on the
ontology-free :func:`~aerial_seg_lab.data.intake.inspect_dataset` (Milestone 1)
and turns an already-structured folder dataset into a *reviewable* starting
point:

* a draft ``classes.yaml`` covering every raw mask ID the inspector discovered,
  with semantic names only when an optional metadata sidecar supplies them and
  clearly-marked placeholder names otherwise; and
* a default ``config.yaml`` (folder adapter) that is validated by
  :func:`~aerial_seg_lab.config.load_experiment_config` before it is reported
  as ready.

Hard rules enforced here:

* **Never invent semantic class names silently.** When a raw ID has no
  metadata-provided name it receives a placeholder of the form ``class_<raw_id>``
  and a warning is emitted so the generated file is obviously a draft.
* **Never change evaluation semantics.** The draft ontology is built purely from
  the discovered raw IDs (plus optional metadata); no labels are merged, split,
  or re-specified beyond assigning contiguous train IDs.
* **Raw ID 255 is reserved for the ignore value.** When 255 is present in the
  masks it is treated as ``ignore_index`` (the default ignore), never promoted to
  a semantic class, and metadata that tries to name it is ignored (with a
  warning). The generated ontology always uses ``ignore_index=255`` (unless 255
  would collide with a train ID, which is effectively impossible).
 * **Never clobber a user's files.** If a ``classes.yaml`` or ``config.yaml``
   already exists and validates, it is left untouched and a ``*-preserved``
   warning is emitted. If an existing file is present but invalid, onboarding
   fails clearly instead of replacing it. When the user already supplied a valid
   ``classes.yaml``, the report uses *that* ontology (its class count and raw
   IDs) rather than the draft, and metadata-coverage is computed against the
   classes the user declared.
 * **Reject duplicate metadata IDs.** Raw IDs are compared after integer
   normalisation, so ``1`` and ``01`` are the same ID; a sidecar that repeats an
   ID (in JSON, YAML, Markdown or plain text) is rejected with an
   :class:`OnboardingError` naming the source file and the duplicated ID.

Optional metadata may be supplied as JSON, YAML, Markdown (a ``| raw_id | name |``
table) or plain text (one ``<raw_id> <name>`` per line). The Markdown and plain
text formats support names only and reject ambiguous content rather than guessing.

Only Pillow/NumPy (via ``intake``) and PyYAML are required; torch/cv2/rasterio
are not imported, so the module stays part of the light ``data`` package.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence, Sequence

import yaml

from aerial_seg_lab.config.schema import ConfigError, load_experiment_config
from aerial_seg_lab.data.classes import load_classes_file, write_classes_file
from aerial_seg_lab.data.intake import inspect_dataset
from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology

#: Version of the onboarding-report schema (for forward compatibility).
ONBOARDING_SCHEMA_VERSION = 1

#: Candidate sidecar file names (in priority order) that may carry optional
#: per-raw-ID class metadata. None is required; the first that exists is used.
#: JSON and YAML may carry names and/or colors; Markdown (``.md``) and plain
#: text (``.txt``) carry names only.
METADATA_FILE_NAMES = (
    "class_metadata.json",
    "class_metadata.yaml",
    "class_metadata.yml",
    "classes.json",
    "label_metadata.json",
    "label_metadata.yaml",
    "label_metadata.yml",
    "class_metadata.md",
    "class_metadata.txt",
    "label_metadata.md",
    "label_metadata.txt",
)

#: Placeholder-name prefix applied to raw IDs without a metadata-provided name.
#: A generated name starting with this prefix is *always* a draft to confirm.
PLACEHOLDER_PREFIX = "class_"

#: Default ignore value. Raw ID 255 is reserved for the ignore/background label
#: and is never promoted to a semantic class during onboarding.
DEFAULT_IGNORE_INDEX = 255


class OnboardingError(ValueError):
    """Raised when a dataset cannot be onboarded to a draft configuration."""


@dataclass(frozen=True, slots=True)
class OnboardingWarning:
    """A single, machine-readable note about an inferred or unconfirmed choice."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True, slots=True)
class ClassMeta:
    """Optional metadata for one raw ID: a semantic name and/or an RGB color."""

    name: str | None = None
    color: tuple[int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class ClassMetadata:
    """The parsed optional metadata sidecar (``None`` when no sidecar was found)."""

    source: Path
    entries: Mapping[int, ClassMeta] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OnboardingReport:
    """Aggregate, deterministic result of onboarding a folder dataset."""

    root: Path
    project_name: str
    seed: int
    device: str
    in_channels: int
    num_classes: int
    raw_ids: tuple[int, ...]
    labeled_splits: tuple[str, ...]
    prediction_splits: tuple[str, ...]
    classes_yaml: Path
    config_yaml: Path
    warnings: tuple[OnboardingWarning, ...]
    metadata_source: Path | None = None
    schema_version: int = ONBOARDING_SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        # Onboarding either succeeds (files written and the config validated) or
        # raises; a returned report is therefore always "ok" by construction.
        return True

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "root": self.root.as_posix(),
            "project_name": self.project_name,
            "seed": self.seed,
            "device": self.device,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "raw_ids": list(self.raw_ids),
            "labeled_splits": list(self.labeled_splits),
            "prediction_splits": list(self.prediction_splits),
            "classes_yaml": self.classes_yaml.as_posix(),
            "config_yaml": self.config_yaml.as_posix(),
            "metadata_source": self.metadata_source.as_posix() if self.metadata_source else None,
            "warnings": [warning.to_dict() for warning in self.warnings],
            "ok": self.ok,
        }


# ---------------------------------------------------------------------------
# Optional class metadata
# ---------------------------------------------------------------------------


def _parse_color(value: Any) -> tuple[int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    channels: list[int] = []
    for channel in value:
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0 or channel > 255:
            return None
        channels.append(channel)
    return (channels[0], channels[1], channels[2])


def _check_duplicates(ids: Sequence[int], path: Path) -> None:
    """Reject a sidecar whose (integer-normalised) raw IDs repeat.

    Raw IDs are compared after ``int()`` normalisation, so keys such as ``1``
    and ``01`` (or the YAML keys ``1`` and ``"01"``) are the same raw ID. A
    repeated normalised ID is a duplicate; the error names the source file and
    the duplicated raw ID.
    """

    seen: set[int] = set()
    for raw_id in ids:
        if raw_id in seen:
            raise OnboardingError(
                f"duplicate raw ID {raw_id} in {path}; raw IDs must be unique "
                f"after integer normalisation"
            )
        seen.add(raw_id)


def _metadata_entries(document: Any, path: Path) -> dict[int, ClassMeta]:
    """Extract ``raw_id -> ClassMeta`` from a parsed metadata document.

    Duplicate raw IDs (after integer normalisation) are rejected, because a
    dict keyed by the normalised ID would otherwise silently drop one of them.
    """

    if not isinstance(document, Mapping):
        raise OnboardingError("class metadata must be a mapping of raw ID to name or {name, color}")

    entries: dict[int, ClassMeta] = {}
    normalised_ids: list[int] = []
    for key, value in document.items():
        try:
            raw_id = int(key)
        except (TypeError, ValueError) as error:
            raise OnboardingError(f"class metadata key {key!r} is not a raw ID integer") from error
        if raw_id < 0:
            raise OnboardingError(f"class metadata raw ID must be non-negative, got {raw_id}")
        normalised_ids.append(raw_id)

        name: str | None = None
        color: tuple[int, int, int] | None = None
        if isinstance(value, str):
            name = value.strip() or None
        elif isinstance(value, Mapping):
            raw_name = value.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                name = raw_name.strip()
            color = _parse_color(value.get("color"))
        else:
            raise OnboardingError(
                f"class metadata for raw ID {raw_id} must be a name string or a "
                f"{{name, color}} mapping, got {type(value).__name__}"
            )
        entries[raw_id] = ClassMeta(name=name, color=color)
    _check_duplicates(normalised_ids, path)
    return entries


def _parse_name_line(line: str, path: Path, line_number: int) -> tuple[int, str] | None:
    """Parse one ``<raw_id> <name>`` plain-text line (strict).

    Blank lines and ``#`` comments are skipped. Returns ``None`` for those.
    """

    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split(None, 1)
    if len(parts) != 2:
        raise OnboardingError(
            f"invalid metadata line {line_number} in {path}: expected '<raw_id> <name>', "
            f"got {line!r} -- ambiguous content is not interpreted"
        )
    raw_token, name = parts[0], parts[1].strip()
    try:
        raw_id = int(raw_token)
    except ValueError as error:
        raise OnboardingError(
            f"invalid raw ID {raw_token!r} on line {line_number} in {path}"
        ) from error
    if raw_id < 0:
        raise OnboardingError(f"raw ID must be non-negative on line {line_number} in {path}, got {raw_id}")
    if not name:
        raise OnboardingError(f"empty name for raw ID {raw_id} on line {line_number} in {path}")
    return raw_id, name


def _parse_markdown_table(text: str, path: Path) -> list[tuple[int, str]]:
    """Parse a Markdown ``| raw_id | name |`` table into ordered (raw_id, name) pairs.

    Blank lines, ``#`` headings, a header row (e.g. ``| ID | Name |``) and a
    separator row (``|----|-----|``) are recognised and skipped. Any other
    line that is not a well-formed ``| <id> <name> |`` data row is rejected
    rather than guessed. The result is an ordered list (not a mapping) so that
    duplicated raw IDs are preserved and can be detected by the caller.
    """

    entries: list[tuple[int, str]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not (line.startswith("|") and line.endswith("|") and line.count("|") >= 3):
            raise OnboardingError(
                f"invalid metadata line {line_number} in {path}: expected a "
                f"'| <raw_id> | <name> |' table row, got {line!r}"
            )
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        # Separator row: every cell is dashes/colons (e.g. ``----``, ``:---``).
        if all(cell and set(cell) <= set("-: ") for cell in cells):
            continue
        if len(cells) != 2:
            raise OnboardingError(
                f"invalid metadata line {line_number} in {path}: expected exactly two "
                f"cells ('raw_id', 'name'), got {len(cells)}"
            )
        raw_token, name = cells[0], cells[1]
        if not raw_token.isdigit():
            # A non-numeric first cell is the header row (e.g. ``ID``); skip it.
            continue
        raw_id = int(raw_token)
        if not name:
            raise OnboardingError(f"empty name for raw ID {raw_id} on line {line_number} in {path}")
        entries.append((raw_id, name))
    return entries


def _name_only_entries(pairs: Sequence[tuple[int, str]]) -> dict[int, ClassMeta]:
    """Convert ordered (raw_id, name) pairs to the shared ``raw_id -> ClassMeta`` shape.

    Callers must reject duplicate raw IDs first (a mapping would collapse them).
    """

    return {raw_id: ClassMeta(name=name, color=None) for raw_id, name in pairs}


def read_class_metadata(root: str | Path) -> ClassMetadata | None:
    """Read the first existing optional metadata sidecar under ``root``, if any.

    JSON and YAML sidecars may carry names and/or colors. Markdown (``.md``)
    and plain-text (``.txt``) sidecars carry names only, using documented simple
    formats; ambiguous content is rejected rather than interpreted.

    Returns ``None`` when no candidate file is present. Raises
    :class:`OnboardingError` when a sidecar exists but is unreadable or
    structurally invalid, so a broken sidecar is never silently ignored.
    """

    base = Path(root)
    for candidate in METADATA_FILE_NAMES:
        path = base / candidate
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        suffix = candidate.rsplit(".", 1)[-1].casefold()
        if suffix == "json":
            try:
                document = json.loads(text)
            except json.JSONDecodeError as error:
                raise OnboardingError(f"invalid JSON in {path}: {error}") from error
            return ClassMetadata(source=path, entries=_metadata_entries(document, path))
        if suffix in {"yaml", "yml"}:
            try:
                document = yaml.safe_load(text)
            except yaml.YAMLError as error:
                raise OnboardingError(f"invalid YAML in {path}: {error}") from error
            return ClassMetadata(source=path, entries=_metadata_entries(document, path))
        if suffix == "md":
            pairs = _parse_markdown_table(text, path)
            _check_duplicates([raw_id for raw_id, _ in pairs], path)
            return ClassMetadata(source=path, entries=_name_only_entries(pairs))
        if suffix == "txt":
            pairs: list[tuple[int, str]] = []
            for line_number, line in enumerate(text.splitlines(), start=1):
                parsed = _parse_name_line(line, path, line_number)
                if parsed is None:
                    continue
                pairs.append(parsed)
            _check_duplicates([raw_id for raw_id, _ in pairs], path)
            return ClassMetadata(source=path, entries=_name_only_entries(pairs))
        raise OnboardingError(f"unsupported metadata format {suffix!r} in {path}")
    return None


# ---------------------------------------------------------------------------
# Draft ontology construction
# ---------------------------------------------------------------------------


def _placeholder_color(train_id: int) -> tuple[int, int, int]:
    """A deterministic, visually-distinct placeholder color for ``train_id``."""

    return (
        ((train_id + 1) * 41) % 256,
        (train_id * 73 + 17) % 256,
        (train_id * 127 + 5) % 256,
    )


def _choose_ignore_index(raw_ids: tuple[int, ...], train_ids: tuple[int, ...]) -> int:
    """Smallest ID >= 255 that collides with neither raw nor train IDs."""

    used = set(raw_ids) | set(train_ids)
    candidate = 255
    while candidate in used:
        candidate += 1
    return candidate


def build_draft_ontology(
    raw_ids: tuple[int, ...],
    metadata: ClassMetadata | None,
    *,
    name: str,
) -> tuple[LabelOntology, list[OnboardingWarning]]:
    """Build a draft :class:`LabelOntology` from discovered raw IDs.

    Raw IDs are assigned contiguous train IDs in ascending order. A semantic
    name is used only when *metadata* supplies one; otherwise a clearly-marked
    placeholder ``class_<raw_id>`` is emitted (and flagged by a warning).

    Raw ID :data:`DEFAULT_IGNORE_INDEX` (255) is reserved for the ignore value:
    it is never promoted to a semantic class, and any metadata that tries to
    name it is ignored (with a ``reserved-ignore-id`` warning). The generated
    ontology therefore uses ``ignore_index=255`` unless that would collide with
    a train ID (effectively impossible, since train IDs are ``0..n-1``).
    """

    if not name.strip():
        raise OnboardingError("ontology name must not be empty")
    if not raw_ids:
        raise OnboardingError("no raw mask IDs discovered; nothing to build an ontology from")

    warnings: list[OnboardingWarning] = []
    entries = metadata.entries if metadata is not None else {}

    # Train IDs are assigned in ascending raw-ID order (deduplicated), so the
    # result is deterministic regardless of the caller's input order.
    ordered_raw_ids = tuple(sorted(set(raw_ids)))

    # Reserve the default ignore value: it is never a semantic class.
    if DEFAULT_IGNORE_INDEX in ordered_raw_ids:
        warnings.append(
            OnboardingWarning(
                code="reserved-ignore-id",
                message=(
                    f"raw ID {DEFAULT_IGNORE_INDEX} is the default ignore/background "
                    f"label and is not treated as a semantic class "
                    f"(ignore_index={DEFAULT_IGNORE_INDEX})"
                ),
            )
        )
        if DEFAULT_IGNORE_INDEX in entries:
            warnings.append(
                OnboardingWarning(
                    code="reserved-ignore-id",
                    message=(
                        f"metadata supplies a name for raw ID {DEFAULT_IGNORE_INDEX}, "
                        f"which is reserved for ignore/background; the name is ignored"
                    ),
                )
            )

    class_raw_ids = [raw_id for raw_id in ordered_raw_ids if raw_id != DEFAULT_IGNORE_INDEX]
    if not class_raw_ids:
        raise OnboardingError(
            "no semantic classes: every discovered raw ID is the reserved "
            f"ignore value {DEFAULT_IGNORE_INDEX}; a dataset needs at least one class"
        )

    classes: list[ClassDefinition] = []
    for train_id, raw_id in enumerate(class_raw_ids):
        meta = entries.get(raw_id)
        if meta is not None and meta.name is not None:
            class_name = meta.name
        else:
            class_name = f"{PLACEHOLDER_PREFIX}{raw_id}"
            warnings.append(
                OnboardingWarning(
                    code="placeholder-name",
                    message=(
                        f"raw ID {raw_id} has no semantic name; draft class named "
                        f"{class_name!r} -- confirm before training"
                    ),
                )
            )
        color = meta.color if (meta is not None and meta.color is not None) else _placeholder_color(train_id)
        classes.append(ClassDefinition(raw_id=raw_id, train_id=train_id, name=class_name, color=color))

    train_ids = tuple(range(len(classes)))
    ignore_index = _choose_ignore_index(class_raw_ids, train_ids)
    if ignore_index != DEFAULT_IGNORE_INDEX:
        warnings.append(
            OnboardingWarning(
                code="ignore-index-moved",
                message=(
                    f"ignore_index {DEFAULT_IGNORE_INDEX} collides with a train ID; using "
                    f"{ignore_index} instead"
                ),
            )
        )

    ontology = LabelOntology(
        name=name,
        classes=tuple(classes),
        ignore_index=ignore_index,
    )
    return ontology, warnings


# ---------------------------------------------------------------------------
# Config generation
# ---------------------------------------------------------------------------


def _project_slug(name: str | None, root: Path) -> str:
    if name and name.strip():
        candidate = name.strip()
    else:
        candidate = root.name or "dataset"
    slug = re.sub(r"[^A-Za-z0-9]+", "-", candidate).strip("-").lower()
    return slug or "dataset"


def _infer_in_channels(inspection, warnings: list[OnboardingWarning]) -> int:
    channels: set[int] = set()
    for split in inspection.splits:
        channels.update(split.image_channels)
    if not channels:
        warnings.append(
            OnboardingWarning(
                code="in-channels-default",
                message="no image channels discovered; defaulting in_channels to 3",
            )
        )
        return 3
    if len(channels) == 1:
        return next(iter(channels))
    chosen = max(channels)
    warnings.append(
        OnboardingWarning(
            code="in-channels-mixed",
            message=(
                f"mixed image channel counts {sorted(channels)}; using in_channels={chosen} "
                f"-- confirm the model input matches the dataset"
            ),
        )
    )
    return chosen


def _config_payload(
    *,
    project_name: str,
    seed: int,
    device: str,
    in_channels: int,
    ontology_name: str,
) -> dict[str, Any]:
    """A default folder-adapter config, all paths relative to the config file."""

    return {
        "schema_version": 1,
        "project": {"name": project_name, "seed": seed},
        "data": {
            "adapter": "folder",
            "ontology": ontology_name,
            "root": ".",
            "classes_yaml": "classes.yaml",
        },
        "model": {
            "name": "unet",
            "backend": "smp",
            "in_channels": in_channels,
        },
        "training": {
            "batch_size": 4,
            "epochs": 20,
            "learning_rate": 0.0003,
            "num_workers": 0,
            "device": device,
        },
        "output": {"root": "artifacts"},
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def onboard_dataset(
    root: str | Path,
    *,
    project_name: str | None = None,
    seed: int = 42,
    device: str = "cpu",
    in_channels: int | None = None,
) -> OnboardingReport:
    """Onboard a folder dataset: write a draft ``classes.yaml`` and ``config.yaml``.

    The function inspects ``root`` (reusing :func:`inspect_dataset`), builds a
    draft ontology from the discovered raw mask IDs (honouring an optional
    metadata sidecar), writes both files under ``root``, and validates the
    generated config with :func:`load_experiment_config` (``check_paths=True``)
    so a returned report is guaranteed to be a loadable starting point.

    Raises :class:`OnboardingError` when the dataset has no labeled masks, and
    :class:`ConfigError` (from the config loader) if the generated config would
    not validate.
    """

    base = Path(root).expanduser().resolve(strict=False)
    if not base.exists():
        raise FileNotFoundError(f"Dataset root not found: {base}")
    if not base.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {base}")

    inspection = inspect_dataset(base)

    raw_id_set: set[int] = set()
    labeled_splits: list[str] = []
    prediction_splits: list[str] = []
    for split in inspection.splits:
        if split.is_labeled:
            labeled_splits.append(split.name)
            raw_id_set.update(split.raw_mask_ids)
        else:
            prediction_splits.append(split.name)
    raw_ids = tuple(sorted(raw_id_set))

    if not labeled_splits or not raw_ids:
        raise OnboardingError(
            "no labeled masks discovered (expected masks/<split>/ with non-empty "
            "masks); onboarding needs at least one labeled sample to draft classes"
        )

    warnings: list[OnboardingWarning] = []

    if in_channels is None:
        effective_channels = _infer_in_channels(inspection, warnings)
    else:
        if isinstance(in_channels, bool) or not isinstance(in_channels, int) or in_channels < 1:
            raise OnboardingError(f"in_channels must be a positive integer, got {in_channels!r}")
        effective_channels = in_channels

    metadata = read_class_metadata(base)
    slug = _project_slug(project_name, base)

    # --- classes.yaml: preserve a valid existing file; fail on an invalid one ---
    # When the user already supplied a valid ontology it stays the *effective*
    # one (report, coverage, config) and no draft is built or written at all.
    classes_path = base / "classes.yaml"
    if classes_path.is_file():
        try:
            effective_ontology = load_classes_file(classes_path)
        except Exception as error:  # noqa: BLE001 - normalise any loader failure
            raise OnboardingError(
                f"existing classes.yaml is invalid; not overwriting it: {error}"
            ) from error
        warnings.append(
            OnboardingWarning(
                code="classes-preserved",
                message="existing classes.yaml is valid; preserved (not overwritten)",
            )
        )
    else:
        effective_ontology, ontology_warnings = build_draft_ontology(
            raw_ids, metadata, name=f"{slug}-draft"
        )
        warnings.extend(ontology_warnings)
        write_classes_file(effective_ontology, classes_path)

    # Metadata coverage is measured against the effective ontology's classes
    # (the user's, when preserved; otherwise the draft), not the discovered
    # raw IDs, so a user-supplied ontology is never reported via the draft.
    class_raw_ids = [item.raw_id for item in effective_ontology.classes]
    if metadata is not None:
        if not metadata.entries:
            warnings.append(
                OnboardingWarning(
                    code="metadata-empty",
                    message="metadata sidecar present but empty; all classes use placeholder names",
                )
            )
        else:
            uncovered = [raw_id for raw_id in class_raw_ids if raw_id not in metadata.entries]
            if uncovered:
                warnings.append(
                    OnboardingWarning(
                        code="metadata-partial",
                        message=(
                            f"metadata sidecar covers {len(metadata.entries)} of "
                            f"{len(class_raw_ids)} class IDs"
                        ),
                    )
                )

    # --- config.yaml: preserve a valid existing file; fail on an invalid one ---
    config_path = base / "config.yaml"
    if config_path.is_file():
        try:
            load_experiment_config(config_path, check_paths=True)
        except Exception as error:  # noqa: BLE001 - normalise any loader failure
            raise OnboardingError(
                f"existing config.yaml is invalid; not overwriting it: {error}"
            ) from error
        warnings.append(
            OnboardingWarning(
                code="config-preserved",
                message="existing config.yaml is valid; preserved (not overwritten)",
            )
        )
    else:
        payload = _config_payload(
            project_name=slug,
            seed=seed,
            device=device,
            in_channels=effective_channels,
            ontology_name=effective_ontology.name,
        )
        config_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        # Validate the generated config against the real schema (paths resolved).
        load_experiment_config(config_path, check_paths=True)

    warnings.sort(key=lambda warning: (warning.code, warning.message))

    return OnboardingReport(
        root=base,
        project_name=slug,
        seed=seed,
        device=device,
        in_channels=effective_channels,
        num_classes=effective_ontology.num_classes,
        raw_ids=tuple(item.raw_id for item in effective_ontology.classes),
        labeled_splits=tuple(labeled_splits),
        prediction_splits=tuple(prediction_splits),
        classes_yaml=classes_path,
        config_yaml=config_path,
        warnings=tuple(warnings),
        metadata_source=metadata.source if metadata is not None else None,
    )


def write_onboarding_report(report: OnboardingReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as deterministic JSON and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


__all__ = [
    "ONBOARDING_SCHEMA_VERSION",
    "METADATA_FILE_NAMES",
    "PLACEHOLDER_PREFIX",
    "DEFAULT_IGNORE_INDEX",
    "OnboardingError",
    "OnboardingWarning",
    "ClassMeta",
    "ClassMetadata",
    "OnboardingReport",
    "read_class_metadata",
    "build_draft_ontology",
    "onboard_dataset",
    "write_onboarding_report",
]
