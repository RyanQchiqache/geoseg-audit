"""Portable, strict configuration schema for framework experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from aerial_seg_lab.data.classes import load_classes_file
from aerial_seg_lab.data.ontology import LabelOntology
from aerial_seg_lab.data.ontologies import get_ontology


class ConfigError(ValueError):
    """Raised when an experiment configuration is incomplete or inconsistent."""


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    name: str
    seed: int


@dataclass(frozen=True, slots=True)
class DataConfig:
    adapter: str
    ontology: str
    root: Path
    train_csv: Path | None = None
    val_csv: Path | None = None
    test_csv: Path | None = None
    #: Path to the dataset-owned ``classes.yaml`` ontology file. Required for the
    #: ``folder`` adapter (the custom ontology is resolved lazily from it); always
    #: ``None`` for the built-in ``flair``/``skyscapes`` adapters.
    classes_yaml: Path | None = None


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    backend: str
    encoder_name: str | None
    encoder_weights: str | None
    in_channels: int


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    batch_size: int
    epochs: int
    learning_rate: float
    num_workers: int
    device: str


@dataclass(frozen=True, slots=True)
class OutputConfig:
    root: Path


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    schema_version: int
    project: ProjectConfig
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    output: OutputConfig
    source_path: Path

    @property
    def ontology(self) -> LabelOntology:
        if self.data.adapter == "folder":
            if self.data.classes_yaml is None:
                raise ConfigError("data.classes_yaml is required for adapter 'folder'")
            return load_classes_file(self.data.classes_yaml)
        return get_ontology(self.data.ontology)

    @property
    def num_classes(self) -> int:
        return self.ontology.num_classes

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        return _paths_to_strings(value)


def _paths_to_strings(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _paths_to_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_paths_to_strings(item) for item in value]
    return value


def _mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"{key!r} must be a mapping")
    return value


def _reject_unknown(section: str, value: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"Unknown keys in {section}: {unknown}")


def _required_string(section: str, value: Mapping[str, Any], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty string")
    return item.strip()


def _integer(section: str, value: Mapping[str, Any], key: str, default: int, minimum: int) -> int:
    item = value.get(key, default)
    if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
        raise ConfigError(f"{section}.{key} must be an integer >= {minimum}")
    return item


def _positive_float(section: str, value: Mapping[str, Any], key: str, default: float) -> float:
    item = value.get(key, default)
    if isinstance(item, bool) or not isinstance(item, (int, float)) or float(item) <= 0:
        raise ConfigError(f"{section}.{key} must be a positive number")
    return float(item)


def _optional_string(section: str, value: Mapping[str, Any], key: str) -> str | None:
    item = value.get(key)
    if item is None:
        return None
    if not isinstance(item, str) or not item.strip():
        raise ConfigError(f"{section}.{key} must be null or a non-empty string")
    return item.strip()


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve(strict=False)


def _optional_data_path(root: Path, section: Mapping[str, Any], key: str) -> Path | None:
    value = _optional_string("data", section, key)
    return None if value is None else _resolve_path(root, value)


def _absolute_path(section: str, value: Mapping[str, Any], key: str) -> Path:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty path string")
    return Path(item.strip()).expanduser().resolve(strict=False)


def _optional_absolute_path(section: str, value: Mapping[str, Any], key: str) -> Path | None:
    item = value.get(key)
    if item is None:
        return None
    return _absolute_path(section, value, key)


def load_experiment_config(path: str | Path, *, check_paths: bool = False) -> ExperimentConfig:
    """Load and validate a versioned Aerial Seg Lab YAML configuration."""

    source_path = Path(path).expanduser().resolve(strict=False)
    if not source_path.is_file():
        raise ConfigError(f"Configuration file not found: {source_path}")

    try:
        loaded = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {source_path}: {error}") from error

    if not isinstance(loaded, Mapping):
        raise ConfigError("Configuration root must be a mapping")
    _reject_unknown(
        "configuration root",
        loaded,
        {"schema_version", "project", "data", "model", "training", "output"},
    )

    schema_version = loaded.get("schema_version")
    if schema_version != 1:
        if schema_version is None:
            raise ConfigError(
                "Missing schema_version. Legacy configs/config.yaml is not a portable framework "
                "config; start from configs/examples/*.yaml."
            )
        raise ConfigError(f"Unsupported schema_version {schema_version!r}; expected 1")

    project_raw = _mapping(loaded, "project")
    _reject_unknown("project", project_raw, {"name", "seed"})
    project = ProjectConfig(
        name=_required_string("project", project_raw, "name"),
        seed=_integer("project", project_raw, "seed", 42, 0),
    )

    data_raw = _mapping(loaded, "data")
    _reject_unknown(
        "data",
        data_raw,
        {"adapter", "ontology", "root", "train_csv", "val_csv", "test_csv", "classes_yaml"},
    )
    adapter = _required_string("data", data_raw, "adapter").casefold()
    if adapter not in {"flair", "skyscapes", "folder"}:
        raise ConfigError("data.adapter must be one of: flair, skyscapes, folder")
    ontology_name = _required_string("data", data_raw, "ontology").casefold()
    if adapter != "folder":
        try:
            get_ontology(ontology_name)
        except KeyError as error:
            raise ConfigError(str(error)) from error
    root_value = _required_string("data", data_raw, "root")
    root = _resolve_path(source_path.parent, root_value)
    classes_yaml = _optional_data_path(root, data_raw, "classes_yaml")
    if adapter == "folder" and classes_yaml is None:
        raise ConfigError("data.classes_yaml is required when data.adapter is 'folder'")
    data = DataConfig(
        adapter=adapter,
        ontology=ontology_name,
        root=root,
        train_csv=_optional_data_path(root, data_raw, "train_csv"),
        val_csv=_optional_data_path(root, data_raw, "val_csv"),
        test_csv=_optional_data_path(root, data_raw, "test_csv"),
        classes_yaml=classes_yaml,
    )
    if adapter == "flair" and (data.train_csv is None or data.val_csv is None):
        raise ConfigError("FLAIR configs require data.train_csv and data.val_csv")

    model_raw = _mapping(loaded, "model")
    _reject_unknown(
        "model", model_raw, {"name", "backend", "encoder_name", "encoder_weights", "in_channels"}
    )
    backend = _required_string("model", model_raw, "backend").casefold()
    if backend not in {"smp", "huggingface"}:
        raise ConfigError("model.backend must be one of: smp, huggingface")
    model = ModelConfig(
        name=_required_string("model", model_raw, "name").casefold(),
        backend=backend,
        encoder_name=_optional_string("model", model_raw, "encoder_name"),
        encoder_weights=_optional_string("model", model_raw, "encoder_weights"),
        in_channels=_integer("model", model_raw, "in_channels", 3, 1),
    )

    training_raw = _mapping(loaded, "training")
    _reject_unknown(
        "training",
        training_raw,
        {"batch_size", "epochs", "learning_rate", "num_workers", "device"},
    )
    device = str(training_raw.get("device", "auto")).casefold()
    if device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("training.device must be one of: auto, cpu, cuda")
    training = TrainingConfig(
        batch_size=_integer("training", training_raw, "batch_size", 4, 1),
        epochs=_integer("training", training_raw, "epochs", 20, 1),
        learning_rate=_positive_float("training", training_raw, "learning_rate", 0.0003),
        num_workers=_integer("training", training_raw, "num_workers", 0, 0),
        device=device,
    )

    output_raw = _mapping(loaded, "output")
    _reject_unknown("output", output_raw, {"root"})
    output = OutputConfig(
        root=_resolve_path(source_path.parent, _required_string("output", output_raw, "root"))
    )

    config = ExperimentConfig(
        schema_version=1,
        project=project,
        data=data,
        model=model,
        training=training,
        output=output,
        source_path=source_path,
    )
    _validate_adapter_ontology(config)
    if config.data.adapter == FOLDER_ADAPTER:
        _validate_folder_ontology(config)
    if check_paths:
        _validate_paths(config)
    return config


def experiment_config_from_dict(
    payload: Mapping[str, Any],
    *,
    source_path: str | Path,
) -> ExperimentConfig:
    """Rebuild a validated :class:`ExperimentConfig` from its resolved dict form.

    This is the inverse of :meth:`ExperimentConfig.as_dict`: it reconstructs the
    typed config from the ``config.json`` that a run directory stores, so the
    evaluation workflow can recover the exact model, ontology and data layout
    that produced the artifacts without the original YAML file. All path fields
    are absolute in the stored form (``as_dict`` serialises resolved paths), so
    they are accepted as-is. The same consistency checks that run at YAML load
    time (adapter/ontology pairing, folder ontology resolution) are re-applied.
    """

    if not isinstance(payload, Mapping):
        raise ConfigError("resolved config must be a mapping")
    if payload.get("schema_version") != 1:
        raise ConfigError(
            f"Unsupported schema_version {payload.get('schema_version')!r}; expected 1"
        )

    project_raw = _mapping(payload, "project")
    _reject_unknown("project", project_raw, {"name", "seed"})
    project = ProjectConfig(
        name=_required_string("project", project_raw, "name"),
        seed=_integer("project", project_raw, "seed", 42, 0),
    )

    data_raw = _mapping(payload, "data")
    _reject_unknown(
        "data",
        data_raw,
        {"adapter", "ontology", "root", "train_csv", "val_csv", "test_csv", "classes_yaml"},
    )
    adapter = _required_string("data", data_raw, "adapter").casefold()
    if adapter not in {"flair", "skyscapes", "folder"}:
        raise ConfigError("data.adapter must be one of: flair, skyscapes, folder")
    data = DataConfig(
        adapter=adapter,
        ontology=_required_string("data", data_raw, "ontology").casefold(),
        root=_absolute_path("data", data_raw, "root"),
        train_csv=_optional_absolute_path("data", data_raw, "train_csv"),
        val_csv=_optional_absolute_path("data", data_raw, "val_csv"),
        test_csv=_optional_absolute_path("data", data_raw, "test_csv"),
        classes_yaml=_optional_absolute_path("data", data_raw, "classes_yaml"),
    )
    if adapter == "folder" and data.classes_yaml is None:
        raise ConfigError("data.classes_yaml is required when data.adapter is 'folder'")

    model_raw = _mapping(payload, "model")
    _reject_unknown(
        "model", model_raw, {"name", "backend", "encoder_name", "encoder_weights", "in_channels"}
    )
    model = ModelConfig(
        name=_required_string("model", model_raw, "name").casefold(),
        backend=_required_string("model", model_raw, "backend").casefold(),
        encoder_name=_optional_string("model", model_raw, "encoder_name"),
        encoder_weights=_optional_string("model", model_raw, "encoder_weights"),
        in_channels=_integer("model", model_raw, "in_channels", 3, 1),
    )

    training_raw = _mapping(payload, "training")
    _reject_unknown(
        "training",
        training_raw,
        {"batch_size", "epochs", "learning_rate", "num_workers", "device"},
    )
    device = str(training_raw.get("device", "auto")).casefold()
    if device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("training.device must be one of: auto, cpu, cuda")
    training = TrainingConfig(
        batch_size=_integer("training", training_raw, "batch_size", 4, 1),
        epochs=_integer("training", training_raw, "epochs", 20, 1),
        learning_rate=_positive_float("training", training_raw, "learning_rate", 0.0003),
        num_workers=_integer("training", training_raw, "num_workers", 0, 0),
        device=device,
    )

    output_raw = _mapping(payload, "output")
    _reject_unknown("output", output_raw, {"root"})
    output = OutputConfig(root=_absolute_path("output", output_raw, "root"))

    config = ExperimentConfig(
        schema_version=1,
        project=project,
        data=data,
        model=model,
        training=training,
        output=output,
        source_path=Path(source_path).expanduser().resolve(strict=False),
    )
    _validate_adapter_ontology(config)
    if config.data.adapter == FOLDER_ADAPTER:
        _validate_folder_ontology(config)
    return config


FOLDER_ADAPTER = "folder"


def _validate_adapter_ontology(config: ExperimentConfig) -> None:
    if config.data.adapter == FOLDER_ADAPTER:
        # The folder ontology is the custom classes.yaml, resolved lazily by the
        # ``ontology`` property; the built-in name check does not apply.
        return
    expected = {"flair": "flair-12", "skyscapes": "skyscapes-dense-20"}
    if config.data.ontology != expected[config.data.adapter]:
        raise ConfigError(
            f"data.adapter {config.data.adapter!r} currently requires ontology "
            f"{expected[config.data.adapter]!r}, got {config.data.ontology!r}"
        )


def _validate_folder_ontology(config: ExperimentConfig) -> None:
    """Fail fast when the folder's classes.yaml cannot be resolved to an ontology.

    Triggering the lazy ``ontology`` property loads and validates the classes
    file (existence, valid YAML, well-formed ontology) so a broken ontology is a
    configuration error at load time rather than later in the pipeline. Any
    loader failure (missing file, invalid YAML, malformed ontology) is normalised
    to a :class:`ConfigError`.
    """

    try:
        config.ontology
    except Exception as error:  # noqa: BLE001 - normalise loader failures to ConfigError
        raise ConfigError(f"cannot resolve data.classes_yaml: {error}") from error


def _validate_paths(config: ExperimentConfig) -> None:
    missing: list[Path] = []
    if not config.data.root.is_dir():
        missing.append(config.data.root)
    if config.data.adapter == "flair":
        for path in (config.data.train_csv, config.data.val_csv, config.data.test_csv):
            if path is not None and not path.is_file():
                missing.append(path)
    elif config.data.adapter == FOLDER_ADAPTER and config.data.root.is_dir():
        # A folder dataset requires an images/ tree holding at least one split;
        # a masks/ tree is optional (its absence makes every split prediction-only).
        images_root = config.data.root / "images"
        if not images_root.is_dir():
            missing.append(images_root)
        elif not any(entry.is_dir() for entry in images_root.iterdir()):
            missing.append(images_root)
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise ConfigError(f"Required data paths do not exist:\n{formatted}")

