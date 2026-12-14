"""Leakage auditing: split hygiene and train/val/test separation checks.

This module is the *auditing foundation* for reproducible benchmarking. It does
not change any training, evaluation, or data-reading behaviour; it only inspects
a dataset inventory and reports findings. It is deliberately dependency-light
(hashlib, pathlib, typing) so it stays importable without torch/cv2/rasterio.

It covers five deterministic checks:

* ``exact_duplicate`` -- two or more samples whose image bytes are byte-for-byte
  identical (cryptographic SHA-256 over the raw file bytes).
* ``pair_id`` -- image/mask pairing problems within a split: a sample ID that
  appears more than once, or an image without a matching mask / mask without a
  matching image.
* ``cross_split_group`` / ``parent_group_overlap`` -- when optional source-scene
  or group identifiers are supplied, verify that no single group (nor any shared
  parent/ancestor of a hierarchical group such as ``"scene-A/tile-01"``) spans
  more than one split.
* ``missing_group`` / ``unavailable_group`` -- surface samples that lack a group
  assignment (``missing_group``) and, when no group map is provided at all,
  record that group metadata is unavailable (``unavailable_group``). Both are
  reported -- never treated as safe.
* ``perceptual_near_duplicate`` -- *optional*, behind a clear dependency
  boundary: requires the third-party ``imagehash`` package. When it is not
  installed the check is reported as skipped (an ``info`` finding) rather than
  raising, so the rest of the audit still runs deterministically.

Findings carry a severity (``error`` / ``warning`` / ``info``) and the affected
sample IDs (qualified as ``"<split>:<sample_id>"``). Reports are fully
deterministic: findings are ordered by check, then by affected sample ID.
Spatial/geographic leakage is intentionally NOT implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Mapping, Sequence

from aerial_seg_lab.data import folder as _folder

AUDIT_SCHEMA_VERSION = 1

# Check identifiers (stable, serialisable strings).
CHECK_EXACT_DUPLICATE = "exact_duplicate"
CHECK_PAIR_ID = "pair_id"
CHECK_CROSS_SPLIT_GROUP = "cross_split_group"
CHECK_PARENT_GROUP_OVERLAP = "parent_group_overlap"
CHECK_MISSING_GROUP = "missing_group"
CHECK_UNAVAILABLE_GROUP = "unavailable_group"
CHECK_PERCEPTUAL_NEAR_DUPLICATE = "perceptual_near_duplicate"

# Severities, ordered from most to least severe.
SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"
_SEVERITY_RANK = {SEVERITY_ERROR: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}


class LeakageAuditError(ValueError):
    """Raised when a leakage-audit argument is malformed."""


def qualify(split: str, sample_id: str) -> str:
    """Return the stable qualified sample ID ``"<split>:<sample_id>"``."""

    return f"{split}:{sample_id}"


@dataclass(frozen=True, slots=True)
class LeakageAuditFinding:
    """A single deterministic leakage finding."""

    check: str
    severity: str
    sample_ids: tuple[str, ...]
    detail: str
    splits: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "severity": self.severity,
            "sample_ids": list(self.sample_ids),
            "splits": list(self.splits),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class LeakageAuditReport:
    """A deterministic, serialisable leakage-audit result."""

    schema_version: int
    findings: tuple[LeakageAuditFinding, ...]
    source: str | None = None

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == SEVERITY_ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == SEVERITY_WARNING)

    @property
    def info_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == SEVERITY_INFO)

    @property
    def ok(self) -> bool:
        """True when the audit produced no ``error``-severity findings."""

        return self.error_count == 0

    @property
    def checks_performed(self) -> tuple[str, ...]:
        return tuple(sorted({f.check for f in self.findings}))

    @property
    def affected_sample_ids(self) -> tuple[str, ...]:
        seen: set[str] = set()
        for finding in self.findings:
            seen.update(finding.sample_ids)
        return tuple(sorted(seen))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ok": self.ok,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "checks": list(self.checks_performed),
            "affected_sample_ids": list(self.affected_sample_ids),
            "source": self.source,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True, slots=True)
class SplitInventory:
    """The image/mask files of one split, keyed by relative sample ID."""

    name: str
    image_paths: Mapping[str, Path]
    mask_paths: Mapping[str, Path]


@dataclass(frozen=True, slots=True)
class DatasetInventory:
    """A dataset's per-split file inventory (no decoding performed)."""

    root: Path
    splits: tuple[SplitInventory, ...]


def build_inventory(
    root: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> DatasetInventory:
    """Build a :class:`DatasetInventory` from a folder dataset root.

    Reuses the folder adapter's extension rules and relative-sample-ID
    normalisation so the audit's notion of an ID is identical to the adapter's.
    No images or masks are decoded.
    """

    root_path = Path(root)
    if splits is None:
        splits = list(_folder._KNOWN_SPLITS)
    images_root = root_path / "images"
    masks_root = root_path / "masks"

    inventories: list[SplitInventory] = []
    for name in splits:
        images_dir = images_root / name
        masks_dir = masks_root / name if masks_root.is_dir() else None
        image_paths: dict[str, Path] = {}
        mask_paths: dict[str, Path] = {}
        if images_dir.is_dir():
            for path in sorted(images_dir.rglob("*")):
                if path.is_file() and _folder._is_image(path):
                    image_paths.setdefault(
                        _folder._relative_sample_id(path, images_dir), path
                    )
        if masks_dir is not None and masks_dir.is_dir():
            for path in sorted(masks_dir.rglob("*")):
                if path.is_file() and _folder._is_mask(path):
                    mask_paths.setdefault(
                        _folder._relative_sample_id(path, masks_dir), path
                    )
        inventories.append(
            SplitInventory(name=name, image_paths=image_paths, mask_paths=mask_paths)
        )

    return DatasetInventory(root=root_path, splits=tuple(inventories))


def _all_image_samples(inventory: DatasetInventory) -> dict[str, Path]:
    """Map qualified ID -> image path across every split."""

    out: dict[str, Path] = {}
    for split in inventory.splits:
        for sample_id, path in split.image_paths.items():
            out[qualify(split.name, sample_id)] = path
    return out


def audit_exact_duplicates(inventory: DatasetInventory) -> tuple[LeakageAuditFinding, ...]:
    """Flag samples whose image bytes are identical (SHA-256 over raw file bytes)."""

    hashes: dict[str, list[str]] = {}
    for qualified_id, path in _all_image_samples(inventory).items():
        try:
            digest = _sha256_file(path)
        except (OSError, LeakageAuditError):
            continue
        hashes.setdefault(digest, []).append(qualified_id)

    findings: list[LeakageAuditFinding] = []
    for digest in sorted(hashes):
        ids = hashes[digest]
        if len(ids) < 2:
            continue
        ids = tuple(sorted(ids))
        splits = tuple(sorted({_split_of(qid) for qid in ids}))
        findings.append(
            LeakageAuditFinding(
                check=CHECK_EXACT_DUPLICATE,
                severity=SEVERITY_ERROR,
                sample_ids=ids,
                detail=f"{len(ids)} image(s) share SHA-256 {digest[:16]}...",
                splits=splits,
            )
        )
    return tuple(findings)


def audit_pair_ids(inventory: DatasetInventory) -> tuple[LeakageAuditFinding, ...]:
    """Flag duplicate or mismatched image/mask pair IDs within each labeled split.

    A *duplicate* pair ID is a relative sample ID that resolves to more than one
    file (e.g. ``a.png`` and ``a.jpg`` both mapping to ``a``). A *mismatched*
    pair ID is an image without a matching mask, or a mask without a matching
    image. Prediction-only splits (no masks) have no pairing contract to check.
    """

    findings: list[LeakageAuditFinding] = []
    for split in inventory.splits:
        if not split.mask_paths:
            # Prediction-only split: no pairing contract to check.
            continue

        image_ids = set(split.image_paths)
        mask_ids = set(split.mask_paths)

        # Mismatched IDs: image without mask, or mask without image.
        mismatched = tuple(
            sorted(qualify(split.name, s) for s in (image_ids ^ mask_ids))
        )
        if mismatched:
            findings.append(
                LeakageAuditFinding(
                    check=CHECK_PAIR_ID,
                    severity=SEVERITY_WARNING,
                    sample_ids=mismatched,
                    detail=(
                        f"split {split.name!r}: {len(mismatched)} image/mask pair ID(s) "
                        "without a matching counterpart"
                    ),
                    splits=(split.name,),
                )
            )
    return tuple(findings)


def detect_duplicate_pair_ids(
    root: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> tuple[LeakageAuditFinding, ...]:
    """Detect relative sample IDs that resolve to more than one file per split.

    The inventory (and the folder adapter) de-duplicate by sample ID, so an ID
    that maps to two files (``a.png`` and ``a.jpg``) is only visible by scanning
    the directory directly. Each such ID is reported once per labeled split.
    """

    root_path = Path(root)
    if splits is None:
        splits = list(_folder._KNOWN_SPLITS)
    images_root = root_path / "images"
    masks_root = root_path / "masks"

    findings: list[LeakageAuditFinding] = []
    for name in splits:
        image_dir = images_root / name
        mask_dir = masks_root / name if masks_root.is_dir() else None
        if not (mask_dir is not None and mask_dir.is_dir()):
            # Only labeled splits carry a pairing contract.
            continue

        duplicates: set[str] = set()
        if image_dir.is_dir():
            duplicates.update(_dir_id_duplicates(image_dir, _folder._is_image))
        if mask_dir is not None and mask_dir.is_dir():
            duplicates.update(_dir_id_duplicates(mask_dir, _folder._is_mask))

        if duplicates:
            findings.append(
                LeakageAuditFinding(
                    check=CHECK_PAIR_ID,
                    severity=SEVERITY_WARNING,
                    sample_ids=tuple(sorted(qualify(name, s) for s in duplicates)),
                    detail=(
                        f"split {name!r}: {len(duplicates)} sample ID(s) resolve to "
                        "more than one file"
                    ),
                    splits=(name,),
                )
            )
    return tuple(findings)


def _dir_id_duplicates(directory: Path, predicate) -> set[str]:
    counts: dict[str, int] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not predicate(path):
            continue
        key = _folder._relative_sample_id(path, directory)
        counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count > 1}


def _group_ancestors(group: str) -> tuple[str, ...]:
    """Return the strict parent/ancestor prefixes of a hierarchical group ID.

    A group such as ``"scene-A/tile-01"`` has ancestor ``"scene-A"``;
    ``"a/b/c"`` has ``("a", "a/b")``. The group itself is not included, and
    empty segments are ignored. Non-hierarchical group IDs have no ancestors.
    """

    parts = [part for part in group.split("/") if part]
    return tuple("/".join(parts[:i]) for i in range(1, len(parts)))


def _group_split_map(
    inventory: DatasetInventory,
    group_map: Mapping[str, str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build ``group -> splits`` and ``group -> members`` maps for assigned samples."""

    group_splits: dict[str, set[str]] = {}
    group_members: dict[str, set[str]] = {}
    for qualified_id in sorted(_all_image_samples(inventory)):
        group = group_map.get(qualified_id)
        if group is None:
            continue
        group_splits.setdefault(group, set()).add(_split_of(qualified_id))
        group_members.setdefault(group, set()).add(qualified_id)
    return group_splits, group_members


def audit_groups(
    inventory: DatasetInventory,
    group_map: Mapping[str, str] | None,
) -> tuple[LeakageAuditFinding, ...]:
    """Verify groups (and their parents) do not cross splits.

    ``group_map`` maps a qualified sample ID (``"<split>:<sample_id>"``) to a
    group identifier. When it is ``None`` the group checks are skipped and a
    single ``info`` finding (``unavailable_group``) records that no group
    metadata was provided -- it is reported, not treated as safe.

    When a map is supplied two group-leakage checks run:

    * ``cross_split_group`` -- a group present in more than one split.
    * ``parent_group_overlap`` -- a shared parent/ancestor of a hierarchical
      group (e.g. ``"scene-A"`` of ``"scene-A/tile-01"``) present in more than
      one split. Groups that already span splits are attributed to
      ``cross_split_group`` and not re-reported as parent overlap.

    Samples that lack a group assignment (a partial map) surface as a
    ``missing_group`` warning.
    """

    if group_map is None:
        return (
            LeakageAuditFinding(
                check=CHECK_UNAVAILABLE_GROUP,
                severity=SEVERITY_INFO,
                sample_ids=(),
                detail=(
                    "no group metadata provided; cross-split group checks skipped "
                    "(reported as unavailable, not treated as safe)"
                ),
            ),
        )

    group_splits, group_members = _group_split_map(inventory, group_map)
    findings: list[LeakageAuditFinding] = []

    # Direct cross-split groups (a group present in more than one split).
    cross_split_groups = {
        group for group, splits in group_splits.items() if len(splits) > 1
    }
    for group in sorted(cross_split_groups):
        splits = group_splits[group]
        findings.append(
            LeakageAuditFinding(
                check=CHECK_CROSS_SPLIT_GROUP,
                severity=SEVERITY_ERROR,
                sample_ids=tuple(sorted(group_members[group])),
                detail=(
                    f"group {group!r} spans {len(splits)} splits: "
                    f"{', '.join(sorted(splits))}"
                ),
                splits=tuple(sorted(splits)),
            )
        )

    # Parent/ancestor overlap: a shared hierarchical parent spanning splits.
    parent_splits: dict[str, set[str]] = {}
    for group, splits in group_splits.items():
        for parent in _group_ancestors(group):
            parent_splits.setdefault(parent, set()).update(splits)
    for parent in sorted(parent_splits, key=str):
        splits = parent_splits[parent]
        if len(splits) < 2:
            continue
        members = {
            qid
            for group, _splits in group_splits.items()
            if parent in _group_ancestors(group)
            for qid in group_members[group]
        }
        findings.append(
            LeakageAuditFinding(
                check=CHECK_PARENT_GROUP_OVERLAP,
                severity=SEVERITY_ERROR,
                sample_ids=tuple(sorted(members)),
                detail=(
                    f"parent group {parent!r} spans {len(splits)} splits: "
                    f"{', '.join(sorted(splits))}"
                ),
                splits=tuple(sorted(splits)),
            )
        )

    # Samples without a group assignment (incomplete group metadata).
    all_ids = set(_all_image_samples(inventory))
    unassigned = tuple(
        sorted(qualified_id for qualified_id in all_ids if group_map.get(qualified_id) is None)
    )
    if unassigned:
        splits = tuple(sorted({_split_of(q) for q in unassigned}))
        findings.append(
            LeakageAuditFinding(
                check=CHECK_MISSING_GROUP,
                severity=SEVERITY_WARNING,
                sample_ids=unassigned,
                detail=f"{len(unassigned)} sample(s) have no group assignment",
                splits=splits,
            )
        )

    return tuple(findings)


def perceptual_available() -> bool:
    """True when the optional ``imagehash`` dependency is importable."""

    return find_spec("imagehash") is not None


def audit_perceptual(
    inventory: DatasetInventory,
    *,
    threshold: int = 5,
) -> tuple[LeakageAuditFinding, ...]:
    """Detect near-duplicate images with perceptual hashing (optional dependency).

    Requires the third-party ``imagehash`` package. When it is not installed the
    check is reported as an ``info`` finding (skipped), so the audit still runs
    and stays deterministic without the extra dependency.
    """

    if not perceptual_available():
        return (
            LeakageAuditFinding(
                check=CHECK_PERCEPTUAL_NEAR_DUPLICATE,
                severity=SEVERITY_INFO,
                sample_ids=(),
                detail="perceptual hashing skipped: 'imagehash' is not installed",
            ),
        )

    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise LeakageAuditError("threshold must be a non-negative integer")

    import imagehash  # type: ignore[import-not-found]

    hashes: dict[str, imagehash.ImageHash] = {}
    for qualified_id, path in sorted(_all_image_samples(inventory).items()):
        try:
            hashes[qualified_id] = imagehash.phash(path)
        except Exception:  # noqa: BLE001 - unreadable/unsupported image: skip
            continue

    findings: list[LeakageAuditFinding] = []
    reported: set[frozenset[tuple[str, str]]] = set()
    ids = sorted(hashes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            if hashes[a] - hashes[b] <= threshold:
                key = frozenset({a, b})
                if key in reported:
                    continue
                reported.add(key)
                splits = tuple(sorted({_split_of(a), _split_of(b)}))
                findings.append(
                    LeakageAuditFinding(
                        check=CHECK_PERCEPTUAL_NEAR_DUPLICATE,
                        severity=SEVERITY_WARNING,
                        sample_ids=(a, b),
                        detail=(
                            f"perceptual Hamming distance "
                            f"{hashes[a] - hashes[b]} <= {threshold}"
                        ),
                        splits=splits,
                    )
                )
    return tuple(findings)


def run_leakage_audit(
    root: str | Path,
    *,
    splits: Sequence[str] | None = None,
    group_map: Mapping[str, str] | None = None,
    perceptual_threshold: int = 5,
    run_perceptual: bool = True,
    source: str | None = None,
) -> LeakageAuditReport:
    """Audit a folder dataset root and return a deterministic report.

    Runs every enabled check: exact byte-identical duplicates, duplicate and
    mismatched pair IDs, group checks (cross-split + missing), and -- when the
    optional ``imagehash`` dependency is present -- perceptual near-duplicates.
    ``source`` records the provenance of the audit (e.g. a config path).
    """

    inventory = build_inventory(root, splits=splits)
    findings: list[LeakageAuditFinding] = []
    findings.extend(audit_exact_duplicates(inventory))
    findings.extend(audit_pair_ids(inventory))
    findings.extend(detect_duplicate_pair_ids(root, splits=splits))
    findings.extend(audit_groups(inventory, group_map))
    if run_perceptual:
        findings.extend(audit_perceptual(inventory, threshold=perceptual_threshold))

    # Deterministic ordering: severity (error first), then check, then sample IDs.
    findings.sort(
        key=lambda f: (
            _SEVERITY_RANK.get(f.severity, 99),
            f.check,
            f.sample_ids,
            f.detail,
        )
    )
    return LeakageAuditReport(
        schema_version=AUDIT_SCHEMA_VERSION,
        findings=tuple(findings),
        source=source,
    )


# -- serialisation ------------------------------------------------------------


def report_to_yaml(report: LeakageAuditReport) -> str:
    """Serialise a :class:`LeakageAuditReport` to a deterministic YAML document."""

    lines: list[str] = []
    lines.append(f"schema_version: {report.schema_version}")
    if report.source:
        src = report.source.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'source: "{src}"')
    lines.append(f"ok: {_bool(report.ok)}")
    lines.append(f"error_count: {report.error_count}")
    lines.append(f"warning_count: {report.warning_count}")
    lines.append(f"info_count: {report.info_count}")
    checks = list(report.checks_performed)
    if checks:
        lines.append("checks:")
        for name in checks:
            lines.append(f'  - {_quoted(name)}')
    affected = list(report.affected_sample_ids)
    if affected:
        lines.append("affected_sample_ids:")
        for sample_id in affected:
            lines.append(f"  - {_quoted(sample_id)}")
    findings = report.findings
    if findings:
        lines.append("findings:")
        for finding in findings:
            lines.append(f'  - check: {_quoted(finding.check)}')
            lines.append(f"    severity: {_quoted(finding.severity)}")
            if finding.sample_ids:
                lines.append("    sample_ids:")
                for sample_id in finding.sample_ids:
                    lines.append(f"      - {_quoted(sample_id)}")
            else:
                lines.append("    sample_ids: []")
            if finding.splits:
                lines.append("    splits:")
                for name in finding.splits:
                    lines.append(f"      - {_quoted(name)}")
            else:
                lines.append("    splits: []")
            lines.append(f"    detail: {_quoted(finding.detail)}")
    else:
        lines.append("findings: []")
    return "\n".join(lines) + "\n"


def write_report_file(report: LeakageAuditReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as YAML (creating parents) and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_to_yaml(report), encoding="utf-8")
    return out


# -- helpers ------------------------------------------------------------------


def _split_of(qualified_id: str) -> str:
    return qualified_id.split(":", 1)[0]


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quoted(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _bool(value: bool) -> str:
    return "true" if value else "false"


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "CHECK_CROSS_SPLIT_GROUP",
    "CHECK_EXACT_DUPLICATE",
    "CHECK_MISSING_GROUP",
    "CHECK_PAIR_ID",
    "CHECK_PARENT_GROUP_OVERLAP",
    "CHECK_PERCEPTUAL_NEAR_DUPLICATE",
    "CHECK_UNAVAILABLE_GROUP",
    "DatasetInventory",
    "LeakageAuditError",
    "LeakageAuditFinding",
    "LeakageAuditReport",
    "SEVERITY_ERROR",
    "SEVERITY_INFO",
    "SEVERITY_WARNING",
    "SplitInventory",
    "audit_exact_duplicates",
    "audit_groups",
    "audit_pair_ids",
    "audit_perceptual",
    "build_inventory",
    "detect_duplicate_pair_ids",
    "perceptual_available",
    "qualify",
    "report_to_yaml",
    "run_leakage_audit",
    "write_report_file",
]
