"""Dataset staging (Milestone 3): safe folder/ZIP intake and staging.

This is *Milestone 3* of the dataset-onboarding workflow (see
``docs/DATASET_ONBOARDING_TILING_ROADMAP.md``). It sits in front of the
ontology-free :func:`~aerial_seg_lab.data.intake.inspect_dataset` (Milestone 1)
and :func:`~aerial_seg_lab.data.onboarding.onboard_dataset` (Milestone 2):

* accept an **existing dataset directory** or a **ZIP archive** as the source;
* for a directory: validate it is a directory and, by default, *preserve the
  source without copying* (the source path becomes the dataset root);
* for a ZIP: extract **only into a newly-created staging directory** under a
  safe staging base, refusing to ever extract into the repository or the user's
  data directory.

The ZIP extractor is deliberately *not* ``zipfile.ZipFile.extractall``. It is a
hand-written, defensive extractor that:

* rejects absolute member paths and ``..`` path traversal;
* rejects symlink (and hard-link) archive entries;
* rejects duplicate member paths;
* enforces configurable **archive-size**, **extracted-size**, and **file-count**
  limits (guarding against zip-bomb expansion);
* verifies, for every member, that the destination path resolves back inside the
  staging directory before writing.

After staging, the detected dataset root is handed to ``inspect_dataset`` (and,
optionally, ``onboard_dataset``). The result is a deterministic, JSON-
serializable :class:`StagingReport`.

Hard rules enforced here:

* **Never delete user files.** Only the staging directory this module created
  under the staging base may be cleaned up (via :func:`cleanup_staging`).
* **Never overwrite existing files.** ``onboard_dataset`` (Milestone 2) already
  preserves a valid ``classes.yaml``/``config.yaml`` and refuses to replace an
  invalid one; staging reuses it rather than writing those files itself.
* **No tiling / reconstruction / CLI.** Those are later roadmap stages.
* **No torch / cv2 / rasterio.** Only the standard library (plus the already
  torch-free ``intake`` and ``onboarding`` modules) is used.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from aerial_seg_lab.data.intake import inspect_dataset
from aerial_seg_lab.data.onboarding import OnboardingError, onboard_dataset

#: Version of the staging-report schema (for forward compatibility).
STAGING_SCHEMA_VERSION = 1

#: Default maximum size of the archive file on disk (bytes).
DEFAULT_MAX_ARCHIVE_BYTES = 100 * 1024 * 1024  # 100 MiB

#: Default maximum total extracted (uncompressed) size (bytes).
DEFAULT_MAX_EXTRACTED_BYTES = 500 * 1024 * 1024  # 500 MiB

#: Default maximum number of extracted files.
DEFAULT_MAX_FILE_COUNT = 20_000

#: Prefix for the deterministic staging-directory name.
_STAGING_DIR_PREFIX = "aerial_seg_staging_"

#: Windows absolute-path marker (e.g. ``C:\`` or ``C:/``).
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


class StagingError(ValueError):
    """Raised when a dataset source cannot be staged safely."""


class UnsupportedArchiveError(StagingError):
    """Raised when the source is a file that is not a ZIP archive."""


class MalformedArchiveError(StagingError):
    """Raised when a ZIP archive is structurally invalid."""


@dataclass(frozen=True, slots=True)
class StagingReport:
    """Deterministic, JSON-serializable result of staging a dataset source."""

    source_type: str
    source_path: str
    staging_path: str | None
    detected_dataset_root: str
    extracted_file_count: int
    extracted_byte_count: int
    inspection_summary: dict[str, Any] | None
    onboarding: dict[str, Any] | None
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = STAGING_SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "staging_path": self.staging_path,
            "detected_dataset_root": self.detected_dataset_root,
            "extracted_file_count": self.extracted_file_count,
            "extracted_byte_count": self.extracted_byte_count,
            "inspection_summary": self.inspection_summary,
            "onboarding": self.onboarding,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "ok": self.ok,
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload


# ---------------------------------------------------------------------------
# Source classification and path safety
# ---------------------------------------------------------------------------


def _resolve_source(source: str | Path) -> Path:
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Dataset source not found: {path}")
    return path.resolve(strict=False)


def _classify_source(path: Path) -> str:
    """Return ``"directory"`` or ``"zip"`` for ``path``; raise otherwise."""

    if path.is_dir():
        return "directory"
    if path.is_file():
        if _looks_like_zip(path):
            return "zip"
        raise UnsupportedArchiveError(
            f"unsupported archive type: {path} (only directory and ZIP sources are supported)"
        )
    raise FileNotFoundError(f"Dataset source is neither a directory nor a file: {path}")


def _looks_like_zip(path: Path) -> bool:
    try:
        return zipfile.is_zipfile(path)
    except (OSError, ValueError):
        return False


def _find_repo_root(start: Path) -> Path | None:
    """Walk up from ``start`` to the first ancestor containing a ``.git`` entry."""

    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _default_staging_base() -> Path:
    return Path(tempfile.gettempdir()) / "aerial_seg_lab_staging"


def _validate_staging_base(staging_root: Path, source: Path) -> None:
    """Create the staging base if needed and refuse unsafe locations.

    A missing base is created (parents included) — the same contract as
    ``mkdir -p``. An existing base that is not a directory, a base inside the
    repository, or a base inside the source dataset are all rejected.
    """

    staging_root = staging_root.resolve(strict=False)
    if staging_root.exists() and not staging_root.is_dir():
        raise StagingError(f"staging root is not a directory: {staging_root}")

    # Never extract into the repository.
    repo_root = _find_repo_root(Path.cwd())
    if repo_root is not None and staging_root.is_relative_to(repo_root):
        raise StagingError(
            f"staging root {staging_root} is inside the repository {repo_root}; "
            f"refusing to extract archives into the repository"
        )

    # Never extract into the user's own dataset directory.
    # For a directory source the dataset root IS the source; for a file source
    # the user-data location is the directory that contains the archive.
    if source.is_dir():
        if staging_root.is_relative_to(source):
            raise StagingError(
                f"staging root {staging_root} is inside the source dataset {source}; "
                f"refusing to extract into the user data directory"
            )
    else:
        data_dir = source.parent
        if staging_root == data_dir or staging_root.is_relative_to(data_dir):
            raise StagingError(
                f"staging root {staging_root} is inside the archive's data directory "
                f"{data_dir}; refusing to extract into the user data directory"
            )

    staging_root.mkdir(parents=True, exist_ok=True)


def _staging_dir_for(staging_root: Path, source: Path) -> Path:
    """A deterministic staging-directory path derived from the resolved source."""

    digest = hashlib.sha256(source.as_posix().encode("utf-8")).hexdigest()[:16]
    return staging_root / f"{_STAGING_DIR_PREFIX}{digest}"


def _reset_staging_dir(staging_root: Path, staging_dir: Path) -> None:
    """Remove a prior staging dir (only if it is inside ``staging_root``) and recreate it."""

    if staging_dir.exists():
        if not staging_dir.is_relative_to(staging_root):
            raise StagingError(f"refusing to touch {staging_dir} (outside staging base)")
        shutil.rmtree(staging_dir)
    staging_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir()


# ---------------------------------------------------------------------------
# Safe ZIP extraction
# ---------------------------------------------------------------------------


def _member_kind(external_attr: int) -> int:
    """The ``S_IF*`` file type stored in a ZIP member's external attributes."""

    return (external_attr >> 16) & 0o170000


def _normalize_member(name: str) -> list[str]:
    """Split an archive member name into clean relative parts (rejecting unsafe names)."""

    if name.startswith("/") or name.startswith("\\"):
        raise StagingError(f"absolute archive path is not allowed: {name!r}")
    if _WINDOWS_ABSOLUTE.match(name):
        raise StagingError(f"absolute archive path is not allowed: {name!r}")

    parts = [part for part in name.replace("\\", "/").split("/") if part not in ("", ".")]
    for part in parts:
        if part == "..":
            raise StagingError(f"path traversal ('..') is not allowed in archive path: {name!r}")
    return parts


def _safe_extract_zip(
    zip_path: Path,
    dest: Path,
    *,
    max_extracted_bytes: int,
    max_file_count: int,
) -> tuple[int, int]:
    """Defensively extract ``zip_path`` into ``dest``.

    Returns ``(file_count, byte_count)``. Raises :class:`StagingError`
    (or a subclass) on any unsafe or over-limit member.
    """

    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as error:
        raise MalformedArchiveError(f"malformed ZIP archive: {zip_path}: {error}") from error

    file_count = 0
    byte_count = 0
    seen: set[Path] = set()

    with archive:
        try:
            infos = archive.infolist()
        except zipfile.BadZipFile as error:
            raise MalformedArchiveError(f"malformed ZIP archive: {zip_path}: {error}") from error

        # Pre-flight: reject an obviously oversized file-count expansion.
        file_entries = [info for info in infos if not info.filename.endswith("/")]
        if len(file_entries) > max_file_count:
            raise StagingError(
                f"archive {zip_path.name} contains {len(file_entries)} files, "
                f"exceeding the file-count limit of {max_file_count}"
            )

        for info in file_entries:
            parts = _normalize_member(info.filename)
            if not parts:
                continue

            kind = _member_kind(info.external_attr)
            if kind == stat.S_IFLNK:
                raise StagingError(f"symlink entry is not allowed: {info.filename!r}")
            if kind == stat.S_IFBLK or kind == stat.S_IFCHR or kind == stat.S_IFSOCK:
                raise StagingError(f"non-regular file entry is not allowed: {info.filename!r}")

            dest_path = dest.joinpath(*parts)
            if not dest_path.is_relative_to(dest):
                raise StagingError(f"archive path escapes staging directory: {info.filename!r}")

            if dest_path in seen:
                raise StagingError(f"duplicate archive path is not allowed: {info.filename!r}")
            seen.add(dest_path)

            if file_count >= max_file_count:
                raise StagingError(
                    f"extracted file count {file_count} exceeds the limit of {max_file_count}"
                )

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as handle, dest_path.open("wb") as out:
                while True:
                    chunk = handle.read(1024 * 1024)
                    if not chunk:
                        break
                    byte_count += len(chunk)
                    if byte_count > max_extracted_bytes:
                        raise StagingError(
                            f"extracted size {byte_count} bytes exceeds the limit of "
                            f"{max_extracted_bytes} bytes"
                        )
                    out.write(chunk)
            file_count += 1

    _scan_for_symlinks(dest)
    return file_count, byte_count


def _scan_for_symlinks(root: Path) -> None:
    """Raise if any symlink appears under ``root`` (defense-in-depth post-extraction)."""

    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise StagingError(f"symlink detected after extraction: {path.name!r}")


def _directory_file_stats(root: Path) -> tuple[int, int]:
    """Return ``(file_count, byte_count)`` for the regular files under ``root``."""

    file_count = 0
    byte_count = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            file_count += 1
            byte_count += path.stat().st_size
    return file_count, byte_count


# ---------------------------------------------------------------------------
# Dataset-root detection
# ---------------------------------------------------------------------------


def _detect_dataset_root(staging: Path) -> Path:
    """Detect whether a staging dir wraps one dataset root or holds the folders directly.

    A ZIP that contains exactly one top-level directory that itself holds an
    ``images/`` or ``masks/`` folder is treated as a single enclosing dataset
    root and peeled. Otherwise the dataset folders are assumed to sit directly
    at the staging root.
    """

    try:
        entries = sorted(staging.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return staging

    if len(entries) == 1 and entries[0].is_dir():
        candidate = entries[0]
        if (candidate / "images").is_dir() or (candidate / "masks").is_dir():
            return candidate
    return staging


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def stage_dataset(
    source: str | Path,
    *,
    staging_root: str | Path | None = None,
    copy_directory: bool = False,
    inspect: bool = True,
    onboard: bool = False,
    onboarding_kwargs: Mapping[str, Any] | None = None,
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_extracted_bytes: int = DEFAULT_MAX_EXTRACTED_BYTES,
    max_file_count: int = DEFAULT_MAX_FILE_COUNT,
) -> StagingReport:
    """Stage a dataset from a directory or ZIP archive and report on it.

    Parameters
    ----------
    source:
        An existing dataset directory, or a ZIP archive containing a dataset.
    staging_root:
        Base directory under which ZIPs are extracted. Defaults to a dedicated
        directory under the system temp folder. Must not be inside the
        repository or the source dataset directory.
    copy_directory:
        When ``True`` and ``source`` is a directory, copy it into a staging
        directory (returning a self-contained copy). When ``False`` (the
        default) the source directory is preserved in place and used directly.
    inspect:
        Run :func:`inspect_dataset` on the detected dataset root and embed the
        result in the report (default ``True``).
    onboard:
        Additionally run :func:`onboard_dataset` (Milestone 2) on the detected
        dataset root. Onboarding failures are captured in the report (staging
        itself succeeded) rather than raised.
    onboarding_kwargs:
        Optional keyword arguments forwarded to :func:`onboard_dataset`.
    max_archive_bytes / max_extracted_bytes / max_file_count:
        Safety limits for ZIP extraction.

    Returns a deterministic :class:`StagingReport`. Raises :class:`StagingError`
    (or a subclass) for unsafe / over-limit / unsupported sources.
    """

    resolved = _resolve_source(source)
    source_type = _classify_source(resolved)

    base = Path(staging_root).expanduser() if staging_root is not None else _default_staging_base()
    base = base.resolve(strict=False)
    _validate_staging_base(base, resolved)

    warnings: list[str] = []
    errors: list[str] = []
    staging_path: Path | None = None
    file_count = 0
    byte_count = 0

    if source_type == "zip":
        archive_size = resolved.stat().st_size
        if archive_size > max_archive_bytes:
            raise StagingError(
                f"archive size {archive_size} bytes exceeds the limit of {max_archive_bytes} bytes"
            )
        staging_path = _staging_dir_for(base, resolved)
        _reset_staging_dir(base, staging_path)
        file_count, byte_count = _safe_extract_zip(
            resolved,
            staging_path,
            max_extracted_bytes=max_extracted_bytes,
            max_file_count=max_file_count,
        )
        detected_root = _detect_dataset_root(staging_path)
    else:  # directory
        if copy_directory:
            staging_path = _staging_dir_for(base, resolved)
            _reset_staging_dir(base, staging_path)
            _copy_tree(resolved, staging_path)
            file_count, byte_count = _directory_file_stats(staging_path)
            detected_root = _detect_dataset_root(staging_path)
        else:
            staging_path = None
            detected_root = resolved
            warnings.append("directory source preserved in place (no copy created)")

    # Reuse the Milestone 1 inspection on the detected dataset root.
    inspection_summary: dict[str, Any] | None = None
    if inspect:
        try:
            inspection_summary = inspect_dataset(detected_root).to_dict()
        except Exception as error:  # noqa: BLE001 - capture, do not lose staging result
            errors.append(f"inspection failed: {type(error).__name__}: {error}")

    # Optionally reuse the Milestone 2 onboarding on the detected dataset root.
    onboarding_result: dict[str, Any] | None = None
    if onboard:
        kwargs = dict(onboarding_kwargs or {})
        try:
            onboarding_result = onboard_dataset(detected_root, **kwargs).to_dict()
        except (OnboardingError, FileNotFoundError, NotADirectoryError, ValueError) as error:
            onboarding_result = {"error": str(error), "type": type(error).__name__}
            errors.append(f"onboarding failed: {type(error).__name__}: {error}")

    return StagingReport(
        source_type=source_type,
        source_path=resolved.as_posix(),
        staging_path=staging_path.as_posix() if staging_path is not None else None,
        detected_dataset_root=detected_root.as_posix(),
        extracted_file_count=file_count,
        extracted_byte_count=byte_count,
        inspection_summary=inspection_summary,
        onboarding=onboarding_result,
        warnings=tuple(sorted(warnings)),
        errors=tuple(sorted(errors)),
    )


def _copy_tree(src: Path, dest: Path) -> None:
    """Copy the tree under ``src`` into ``dest`` (preserving relative structure)."""

    for path in sorted(src.rglob("*")):
        relative = path.relative_to(src)
        target = dest / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def cleanup_staging(path: str | Path, *, staging_root: str | Path | None = None) -> bool:
    """Safely remove a staging directory created by :func:`stage_dataset`.

    Only removes ``path`` if it is a directory located *strictly inside* the
    staging base (``staging_root``, or the default base). Anything outside the
    staging base is never touched, so user files and the repository are safe.

    Returns ``True`` when the directory was removed, ``False`` when it was
    refused or did not exist.
    """

    target = Path(path).expanduser().resolve(strict=False)
    base = Path(staging_root).expanduser() if staging_root is not None else _default_staging_base()
    base = base.resolve(strict=False)

    if not target.exists() or not target.is_dir():
        return False
    if not target.is_relative_to(base) or target == base:
        return False
    shutil.rmtree(target)
    return True


def write_staging_report(report: StagingReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as deterministic JSON and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


__all__ = [
    "STAGING_SCHEMA_VERSION",
    "DEFAULT_MAX_ARCHIVE_BYTES",
    "DEFAULT_MAX_EXTRACTED_BYTES",
    "DEFAULT_MAX_FILE_COUNT",
    "StagingError",
    "UnsupportedArchiveError",
    "MalformedArchiveError",
    "StagingReport",
    "stage_dataset",
    "cleanup_staging",
    "write_staging_report",
]
