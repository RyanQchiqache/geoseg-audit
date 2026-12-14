"""Run manifests: a small, serialisable record of how an experiment was run.

A manifest captures everything needed to reproduce and audit a result: the
resolved configuration, the code state (package version + git commit/dirty),
the ontology and mapping versions that define the label space, the seed/device,
and any metrics attached after the run. It is deliberately dependency-light
(numpy/yaml only, no torch) so it can be built and verified anywhere.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import aerial_seg_lab
from aerial_seg_lab.config.schema import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    ProjectConfig,
    TrainingConfig,
)
from aerial_seg_lab.data.shared import SharedLabelMapping

MANIFEST_SCHEMA_VERSION = 1


class ManifestError(ValueError):
    """Raised when a manifest cannot be built or verified."""


def _git_state(root: Path) -> dict[str, Any]:
    """Return {commit, dirty} for the git repo containing ``root`` (or nulls)."""

    if not (root / ".git").exists():
        return {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(porcelain)}
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return {"commit": None, "dirty": None}


def split_fingerprint(paths: Mapping[str, str | Path]) -> str:
    """Deterministic fingerprint of a named set of file/dir paths.

    Used to record which data split (e.g. the val CSV) a result was produced
    from, without embedding volatile absolute paths in the manifest.
    """

    digest = hashlib.sha256()
    for key in sorted(paths):
        digest.update(f"{key}:{Path(paths[key]).as_posix()}".encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class OntologyRef:
    name: str
    num_classes: int


@dataclass(frozen=True)
class MappingRef:
    name: str
    source: str
    target: str
    train_to_shared: Mapping[int, int] = field(default_factory=dict)


def _mapping_ref(mapping: SharedLabelMapping) -> MappingRef:
    return MappingRef(
        name=mapping.name,
        source=mapping.source.name,
        target=mapping.target.name,
        train_to_shared=dict(mapping.train_to_shared),
    )


def experiment_config_from_legacy(
    cfg: Any,
    *,
    model_name: str | None = None,
    config_path: str | Path | None = None,
) -> ExperimentConfig:
    """Build a portable ``ExperimentConfig`` from a legacy OmegaConf ``config.yaml``.

    The legacy config (``configs/config.yaml``) predates the strict framework
    schema and cannot be loaded by ``load_experiment_config``; this adapter maps
    its ``project``/``model``/``training``/``data`` sections onto the portable
    schema so that ``build_run_manifest`` can record the *resolved*
    configuration of a legacy evaluation run. Fields the legacy config does not
    carry (framework training hyper-parameters, output root) fall back to the
    schema defaults.
    """

    def _get(obj: Any, *keys: str) -> Any:
        for key in keys:
            if obj is None:
                return None
            if isinstance(obj, Mapping):
                obj = obj.get(key)
            else:
                obj = getattr(obj, key, None)
        return obj

    base = Path(config_path).expanduser().resolve(strict=False) if config_path else Path("configs/config.yaml")
    project_root = base.parent.parent

    name = (model_name or _get(cfg, "model", "name") or "unet").strip().casefold()
    backend = "huggingface" if name == "mask2former" else "smp"
    encoder_name = _get(cfg, "model", "smp", "encoder_name")
    encoder_weights = _get(cfg, "model", "smp", "encoder_weights")
    if backend == "huggingface":
        encoder_name = _get(cfg, "model", "hf", "checkpoint", name) or encoder_name
        encoder_weights = None
    in_channels = _get(cfg, "model", "smp", "in_channels")

    flair_raw = _get(cfg, "data", "flair")
    dlr_root = _get(_get(cfg, "data", "dlr"), "root_dir")
    data_root = _get(flair_raw, "base_dir") or str(project_root / "data" / "FLAIR")
    train_csv = _get(flair_raw, "train_csv")
    val_csv = _get(flair_raw, "val_csv")

    training_raw = cfg.training if hasattr(cfg, "training") else None
    seed = _get(cfg, "training", "random_seed")
    if seed is None:
        seed = _get(cfg, "project", "seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        seed = 42

    def _int(value: Any, default: int) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) else default

    return ExperimentConfig(
        schema_version=1,
        project=ProjectConfig(
            name=str(_get(cfg, "project", "name") or "legacy-config"),
            seed=seed,
        ),
        data=DataConfig(
            adapter="flair",
            ontology="flair-12",
            root=Path(data_root).expanduser().resolve(strict=False),
            train_csv=Path(train_csv).expanduser().resolve(strict=False) if train_csv else None,
            val_csv=Path(val_csv).expanduser().resolve(strict=False) if val_csv else None,
        ),
        model=ModelConfig(
            name=name,
            backend=backend,
            encoder_name=str(encoder_name) if encoder_name else None,
            encoder_weights=str(encoder_weights) if encoder_weights else None,
            in_channels=_int(in_channels, 3),
        ),
        training=TrainingConfig(
            batch_size=_int(_get(training_raw, "batch_size"), 4),
            epochs=_int(_get(training_raw, "num_epochs"), 20),
            learning_rate=float(_get(training_raw, "learning_rate") or 0.0003),
            num_workers=_int(_get(training_raw, "num_workers"), 4),
            device="auto",
        ),
        output=OutputConfig(root=project_root / "artifacts"),
        source_path=base,
    )


def build_run_manifest(
    *,
    config: ExperimentConfig,
    device: str,
    metrics: Mapping[str, Any] | None = None,
    shared_mapping: SharedLabelMapping | None = None,
    repository_root: Path | None = None,
    split_paths: Mapping[str, str | Path] | None = None,
    extras: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serialisable run manifest from a resolved config."""

    repository_root = Path(repository_root) if repository_root is not None else config.source_path.parent
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "package": {
            "name": "aerial-seg-lab",
            "version": aerial_seg_lab.__version__,
        },
        "code": _git_state(repository_root),
        "seed": config.project.seed,
        "device": device,
        "config": {
            "schema_version": config.schema_version,
            "source": config.source_path.as_posix(),
            "resolved": config.as_dict(),
        },
        "ontology": {
            "name": config.ontology.name,
            "num_classes": config.ontology.num_classes,
        },
        "shared_mapping": None,
        "split": None,
        "metrics": dict(metrics) if metrics else None,
        "extras": dict(extras) if extras else None,
    }

    if shared_mapping is not None:
        ref = _mapping_ref(shared_mapping)
        manifest["shared_mapping"] = {
            "name": ref.name,
            "source": ref.source,
            "target": ref.target,
            "train_to_shared": {str(k): v for k, v in sorted(ref.train_to_shared.items())},
        }

    if split_paths:
        manifest["split"] = {
            "paths": {key: Path(value).as_posix() for key, value in split_paths.items()},
            "fingerprint": split_fingerprint(split_paths),
        }

    return manifest


def manifest_to_json(manifest: Mapping[str, Any]) -> str:
    """Serialise a manifest to stable, pretty-printed JSON (sorted keys)."""

    return json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"


def write_run_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Write a manifest to ``path`` (creating parent dirs) and return the path."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest_to_json(manifest), encoding="utf-8")
    return out
