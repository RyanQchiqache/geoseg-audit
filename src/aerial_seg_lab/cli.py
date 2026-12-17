"""Command-line entry point for framework diagnostics and metadata inspection."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import shutil
import shlex
import yaml
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from aerial_seg_lab import __version__
from aerial_seg_lab.config import ConfigError, ExperimentConfig, load_experiment_config
from aerial_seg_lab.data import (
    DEFAULT_MAX_ARCHIVE_BYTES,
    DEFAULT_MAX_EXTRACTED_BYTES,
    DEFAULT_MAX_FILE_COUNT,
    TilingError,
)
from aerial_seg_lab.data.ontologies import BUILTIN_ONTOLOGIES, get_ontology

if TYPE_CHECKING:
    from aerial_seg_lab.models import EvaluateResult, PredictResult, TrainResult


def _optional_module_version(module_name: str) -> str | None:
    if find_spec(module_name) is None:
        return None
    module = __import__(module_name)
    return str(getattr(module, "__version__", "unknown"))


def doctor_report() -> dict[str, object]:
    """Collect non-mutating environment diagnostics."""

    torch_version = _optional_module_version("torch")
    cuda_available = None
    if torch_version is not None:
        import torch

        cuda_available = bool(torch.cuda.is_available())

    return {
        "framework_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "numpy_version": _optional_module_version("numpy"),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "built_in_ontologies": sorted(BUILTIN_ONTOLOGIES),
    }


def _ontology_report(name: str) -> dict[str, object]:
    ontology = get_ontology(name)
    return {
        "name": ontology.name,
        "num_classes": ontology.num_classes,
        "ignore_index": ontology.ignore_index,
        "source": ontology.source,
        "classes": [
            {
                "raw_id": item.raw_id,
                "train_id": item.train_id,
                "name": item.name,
                "color": list(item.color),
            }
            for item in ontology.classes
        ],
    }


def _data_validate_report(config: ExperimentConfig) -> dict[str, object]:
    """Validate every declared folder split and return a deterministic report dict."""

    from aerial_seg_lab.data import FolderAdapter

    root = config.data.root
    images_root = root / "images"
    # Discover all declared splits from the images/ tree (the folder adapter
    # would otherwise only check the well-known train/val/test names).
    splits = tuple(
        sorted(
            entry.name for entry in images_root.iterdir() if entry.is_dir()
        )
    ) if images_root.is_dir() else ()

    adapter = FolderAdapter(root, config.ontology, splits=list(splits))
    report = adapter.report()
    ontology = config.ontology

    split_reports: list[dict[str, object]] = []
    for split in report.splits:
        split_reports.append(
            {
                "name": split.name,
                "role": split.role,
                "labeled": split.is_labeled,
                "prediction_only": split.is_prediction_only,
                "num_images": split.num_images,
                "num_masks": split.num_masks,
                "num_labeled": split.num_labeled,
                "pairing_errors": [
                    *split.missing_images,
                    *split.missing_masks,
                    *split.duplicate_ids,
                ],
                "dimension_errors": [*split.shape_mismatches],
                "invalid_label_errors": [*split.invalid_masks],
            }
        )

    from aerial_seg_lab.data.leakage_audit import run_leakage_audit

    audit = run_leakage_audit(root, run_perceptual=False)

    return {
        "adapter": config.data.adapter,
        "root": str(root),
        "splits": split_reports,
        "split_names": list(report.split_names),
        "sample_counts": dict(report.sample_counts),
        "error_count": report.error_count,
        "ok": report.ok,
        "leakage_audit": audit.to_dict(),
        "ontology": {
            "name": ontology.name,
            "num_classes": ontology.num_classes,
            "ignore_index": ontology.ignore_index,
            "raw_ids": [item.raw_id for item in ontology.classes],
        },
    }


def _init_report(
    source: str | Path,
    *,
    output: str | Path | None = None,
    staging_root: str | Path | None,
    copy_directory: bool,
    project_name: str | None,
    seed: int,
    device: str,
    in_channels: int | None,
    max_archive_bytes: int,
    max_extracted_bytes: int,
    max_file_count: int,
) -> dict[str, object]:
    """Run staging -> inspection -> onboarding and combine the reports.

    The public staging/inspection/onboarding APIs are reused verbatim; this only
    sequences them and gathers their (already deterministic, timestamp-free)
    report dicts. ``onboard_dataset`` raises on a malformed dataset, so the
    caller maps the domain error to a non-zero exit.
    """

    from aerial_seg_lab.data import inspect_dataset, onboard_dataset, stage_dataset

    staging = stage_dataset(
        source,
        staging_root=staging_root,
        copy_directory=copy_directory,
        inspect=False,
        onboard=False,
        max_archive_bytes=max_archive_bytes,
        max_extracted_bytes=max_extracted_bytes,
        max_file_count=max_file_count,
    )
    root = Path(staging.detected_dataset_root)
    if output is not None:
        destination = Path(output).expanduser().resolve()
        root = root.resolve()
        if destination != root:
            if destination.is_relative_to(root) or root.is_relative_to(destination):
                raise ValueError("Project output and source must not contain one another")
            if destination.exists():
                raise ValueError("Project output already exists; initialize that project in place to preserve it")
            if any(path.is_symlink() for path in root.rglob('*')):
                raise ValueError("Project copying does not support symbolic links")
            shutil.copytree(root, destination)
            root = destination
    inspection = inspect_dataset(root)
    if not inspection.ok:
        raise ValueError("Dataset inspection failed; correct pairing and dimensions before initialization")
    onboarding = onboard_dataset(
        root,
        project_name=project_name,
        seed=seed,
        device=device,
        in_channels=in_channels,
    )
    payload: dict[str, object] = {
        "command": "init",
        "ok": True,
        "dataset_root": root.as_posix(),
        "classes_yaml": onboarding.classes_yaml.as_posix(),
        "config_yaml": onboarding.config_yaml.as_posix(),
        "staging": staging.to_dict(),
        "inspection": inspection.to_dict(),
        "onboarding": onboarding.to_dict(),
    }
    report_path = root / "initialization_manifest.json"
    payload["manifest_path"] = str(report_path)
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _prepare_report(
    config_path: str,
    *,
    tile_size: int,
    overlap: float | None,
    stride: int | None,
    image_pad_value: int,
    mask_pad_value: int,
    reject_small: bool,
    output_root: str | Path | None,
    splits: tuple[str, ...] | None,
) -> dict[str, object]:
    """Validate a config, validate its folder splits, optionally tile, and record.

    Reuses the existing config loader, folder adapter, tiling service and the
    :func:`_data_validate_report` audit helper; emits a deterministic preparation
    manifest with no timestamps or machine-specific values.
    """

    from aerial_seg_lab.data import TilingReport, tile_dataset

    config = load_experiment_config(config_path, check_paths=True)
    if config.data.adapter != "folder":
        raise ConfigError(
            f"prepare supports the 'folder' adapter only, got {config.data.adapter!r}"
        )
    root = config.data.root
    data_report = _data_validate_report(config)
    if not data_report["ok"]:
        raise ConfigError("Dataset validation failed; no tiles produced")

    tiling_report: TilingReport | None = None
    if tile_size is not None:
        tiling_report = tile_dataset(
            root,
            tile_size=tile_size,
            overlap=overlap,
            stride=stride,
            image_pad_value=image_pad_value,
            mask_pad_value=mask_pad_value,
            reject_small=reject_small,
            output_root=output_root,
            splits=list(splits) if splits is not None else None,
        )

    prepared_config = config.source_path
    artifact_root = config.source_path.parent
    if tiling_report is not None:
        if not tiling_report.ok or not tiling_report.tiles:
            raise ConfigError("Tiling failed or produced no tiles; no prepared config written")
        artifact_root = Path(tiling_report.output_root).resolve()
        prepared_config = artifact_root / "prepared_config.yaml"
        document = config.as_dict()
        document.pop("source_path", None)
        document["data"]["root"] = str(artifact_root)
        document["data"]["classes_yaml"] = str(config.data.classes_yaml.resolve())
        serialized = yaml.safe_dump(document, sort_keys=True)
        if prepared_config.exists() and prepared_config.read_text() != serialized:
            raise ConfigError("Existing prepared_config.yaml differs; choose another output directory")
        prepared_config.write_text(serialized, encoding="utf-8")
        load_experiment_config(prepared_config, check_paths=True)

    payload: dict[str, object] = {
        "command": "prepare",
        "prepared_config": str(prepared_config),
        "training_command": "aerial-seg train --config " + shlex.quote(str(prepared_config)),
        "config": str(config.source_path),
        "project_name": config.project.name,
        "adapter": config.data.adapter,
        "dataset_root": root.as_posix(),
        "ontology": {
            "name": config.ontology.name,
            "num_classes": config.ontology.num_classes,
            "ignore_index": config.ontology.ignore_index,
            "raw_ids": [item.raw_id for item in config.ontology.classes],
        },
        "data": data_report,
        "tiling": tiling_report.to_dict() if tiling_report is not None else None,
        "ok": bool(data_report["ok"]) and (tiling_report is None or tiling_report.ok),
    }
    report_path = artifact_root / "preparation_manifest.json"
    payload["manifest_path"] = str(report_path)
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _train_summary(result: "TrainResult") -> dict[str, object]:
    """Deterministic, machine-readable run summary for the ``train`` command."""

    val_metrics = result.val_metrics
    return {
        "status": "ok",
        "run_dir": str(result.run_dir),
        "config": str(result.config_path),
        "metrics": str(result.metrics_path),
        "checkpoint": str(result.checkpoint_path),
        "manifest": str(result.manifest_path),
        "model_name": result.model_name,
        "backend": result.backend,
        "num_classes": result.num_classes,
        "epochs": result.epochs,
        "final_train_loss": result.final_train_loss,
        "device": result.device,
        "seed": result.seed,
        "val_metrics": dict(val_metrics) if val_metrics is not None else None,
    }


def _evaluate_summary(result: "EvaluateResult") -> dict[str, object]:
    """Deterministic, machine-readable evaluation summary for the ``evaluate`` command."""

    return {
        "status": "ok",
        "run_dir": str(result.run_dir),
        "config": str(result.config_path),
        "checkpoint": str(result.checkpoint_path),
        "metrics": str(result.metrics_path),
        "manifest": str(result.manifest_path),
        "split": result.split,
        "model_name": result.model_name,
        "backend": result.backend,
        "num_classes": result.num_classes,
        "num_samples": result.num_samples,
        "device": result.device,
        "seed": result.seed,
        "metrics_values": dict(result.metrics),
    }


def _predict_summary(result: "PredictResult") -> dict[str, object]:
    """Deterministic, machine-readable prediction summary for the ``predict`` command."""

    return {
        "status": "ok",
        "input_image": str(result.input_image),
        "output_dir": str(result.output_dir),
        "run_dir": str(result.run_dir),
        "checkpoint": str(result.checkpoint_path),
        "config": str(result.config_path),
        "model_name": result.model_name,
        "backend": result.backend,
        "in_channels": result.in_channels,
        "num_classes": result.num_classes,
        "image_shape": list(result.image_shape),
        "mask_path": str(result.mask_path),
        "preview_path": str(result.preview_path) if result.preview_path is not None else None,
        "summary": str(result.summary_path),
        "device": result.device,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aerial-seg",
        description="Reproducible aerial semantic segmentation tools.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Show environment diagnostics without changing it.")
    doctor.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    ontology = commands.add_parser("ontology", help="Inspect built-in label ontologies.")
    ontology_commands = ontology.add_subparsers(dest="ontology_command", required=True)
    ontology_commands.add_parser("list", help="List available ontologies.")
    show = ontology_commands.add_parser("show", help="Show raw and training IDs for one ontology.")
    show.add_argument("name", help="Ontology name, for example flair-12.")

    config = commands.add_parser("config", help="Validate portable experiment configuration.")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    validate = config_commands.add_parser("validate", help="Validate and resolve one YAML config.")
    validate.add_argument("path", help="Path to a schema_version 1 YAML config.")
    validate.add_argument(
        "--check-paths",
        action="store_true",
        help="Also require the configured dataset paths to exist.",
    )

    data = commands.add_parser("data", help="Validate dataset folders against their ontology.")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    data_validate = data_commands.add_parser(
        "validate", help="Validate every declared split of a folder dataset."
    )
    data_validate.add_argument(
        "--config", required=True, help="Path to a schema_version 1 YAML config."
    )

    init = commands.add_parser(
        "init", help="Stage, inspect and onboard a dataset: draft classes.yaml and config.yaml."
    )
    init.add_argument(
        "--dataset", required=True, help="A dataset directory or a ZIP archive of one."
    )
    init.add_argument("--output", help="New persistent project directory; source files are copied unchanged.")
    init.add_argument(
        "--staging-root",
        default=None,
        help="Base directory for extracting archives. Defaults to a system temp dir; "
        "must not be inside the repository or the dataset.",
    )
    init.add_argument(
        "--copy-directory",
        action="store_true",
        help="Copy a directory dataset into the staging area (default: use it in place).",
    )
    init.add_argument(
        "--project-name", default=None, help="Project name for the generated config."
    )
    init.add_argument(
        "--seed", type=int, default=42, help="Seed for the generated config (default: 42)."
    )
    init.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="Device recorded in the generated config (default: cpu).",
    )
    init.add_argument(
        "--in-channels",
        type=int,
        default=None,
        help="Override the number of input channels (default: inferred from images).",
    )
    init.add_argument("--max-archive-bytes", type=int, default=None)
    init.add_argument("--max-extracted-bytes", type=int, default=None)
    init.add_argument("--max-file-count", type=int, default=None)

    prepare = commands.add_parser(
        "prepare", help="Validate a config and its dataset, optionally tile it, and emit a manifest."
    )
    prepare.add_argument(
        "--config", required=True, help="Path to a schema_version 1 YAML config."
    )
    prepare.add_argument(
        "--tile-size", type=int, default=None, help="Square tile edge length in pixels. Omit to skip tiling."
    )
    prepare.add_argument(
        "--overlap",
        type=float,
        default=None,
        help="Fractional overlap in [0, 1). Mutually exclusive with --stride.",
    )
    prepare.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Explicit step between tile origins in pixels. Mutually exclusive with --overlap.",
    )
    prepare.add_argument("--image-pad-value", type=int, default=0)
    prepare.add_argument("--mask-pad-value", type=int, default=255)
    prepare.add_argument(
        "--reject-small",
        action="store_true",
        help="Reject images smaller than the tile size instead of padding them up.",
    )
    prepare.add_argument(
        "--output-root",
        default=None,
        help="Directory for tiles (default: <dataset_root>/tiles).",
    )
    prepare.add_argument(
        "--split",
        action="append",
        default=None,
        help="Split name to tile; repeatable (default: all splits).",
    )

    train = commands.add_parser(
        "train", help="Train the model named in a validated config."
    )
    train.add_argument(
        "--config", required=True, help="Path to a schema_version 1 YAML config."
    )

    evaluate = commands.add_parser(
        "evaluate", help="Evaluate a saved run on one of its labeled splits."
    )
    evaluate.add_argument(
        "--run", required=True, help="Run directory produced by the 'train' command."
    )
    evaluate.add_argument(
        "--split",
        default="val",
        help="Labeled split to evaluate (default: val).",
    )

    predict = commands.add_parser(
        "predict", help="Score one unlabeled image with a saved run checkpoint."
    )
    predict.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a saved run checkpoint (a 'model.ckpt' inside a run directory).",
    )
    predict.add_argument(
        "--input",
        required=True,
        help="Path to a single input image to score.",
    )
    predict.add_argument(
        "--output",
        required=True,
        help="Directory to write the predicted mask, preview and JSON summary.",
    )
    predict.add_argument(
        "--device",
        default=None,
        choices=("cpu", "cuda"),
        help="Device to run inference on (default: the run's configured device).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "doctor":
        report = doctor_report()
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            for key, value in report.items():
                print(f"{key}: {value}")
        return 0

    if args.command == "ontology" and args.ontology_command == "list":
        for name in sorted(BUILTIN_ONTOLOGIES):
            item = BUILTIN_ONTOLOGIES[name]
            print(f"{name}\t{item.num_classes} classes")
        return 0

    if args.command == "ontology" and args.ontology_command == "show":
        try:
            print(json.dumps(_ontology_report(args.name), indent=2))
        except KeyError as error:
            print(str(error), file=sys.stderr)
            return 2
        return 0

    if args.command == "config" and args.config_command == "validate":
        try:
            config = load_experiment_config(args.path, check_paths=args.check_paths)
        except ConfigError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 2
        report = config.as_dict()
        report["num_classes"] = config.num_classes
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "data" and args.data_command == "validate":
        try:
            config = load_experiment_config(args.config, check_paths=True)
        except ConfigError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 2
        if config.data.adapter != "folder":
            print(
                f"data validate supports the 'folder' adapter only, got "
                f"{config.data.adapter!r}",
                file=sys.stderr,
            )
            return 2
        report = _data_validate_report(config)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 2

    if args.command == "init":
        from aerial_seg_lab.data import (
            MalformedArchiveError,
            OnboardingError,
            StagingError,
            UnsupportedArchiveError,
        )

        try:
            report = _init_report(
                args.dataset,
                output=args.output,
                staging_root=args.staging_root,
                copy_directory=args.copy_directory,
                project_name=args.project_name,
                seed=args.seed,
                device=args.device,
                in_channels=args.in_channels,
                max_archive_bytes=args.max_archive_bytes or DEFAULT_MAX_ARCHIVE_BYTES,
                max_extracted_bytes=args.max_extracted_bytes or DEFAULT_MAX_EXTRACTED_BYTES,
                max_file_count=args.max_file_count or DEFAULT_MAX_FILE_COUNT,
            )
        except (
            ValueError,
            OSError,
            StagingError,
            UnsupportedArchiveError,
            MalformedArchiveError,
            OnboardingError,
            FileNotFoundError,
            NotADirectoryError,
        ) as error:
            print(f"Init error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "prepare":
        try:
            report = _prepare_report(
                args.config,
                tile_size=args.tile_size,
                overlap=args.overlap,
                stride=args.stride,
                image_pad_value=args.image_pad_value,
                mask_pad_value=args.mask_pad_value,
                reject_small=args.reject_small,
                output_root=args.output_root,
                splits=tuple(args.split) if args.split else None,
            )
        except ConfigError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 2
        except TilingError as error:
            print(f"Tiling error: {error}", file=sys.stderr)
            return 2
        except (FileNotFoundError, NotADirectoryError, ValueError) as error:
            print(f"Prepare error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 2

    if args.command == "train":
        # The training engine (and the models subpackage) require torch; the rest
        # of the CLI stays torch-optional, so import lazily here.
        from aerial_seg_lab.models import ModelError, TrainingError, train as _train

        try:
            config = load_experiment_config(args.config, check_paths=True)
        except ConfigError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 2
        if config.data.adapter != "folder":
            print(
                "train supports the 'folder' adapter only, got "
                f"{config.data.adapter!r}",
                file=sys.stderr,
            )
            return 2
        try:
            result = _train(config)
        except (TrainingError, ModelError) as error:
            print(f"Training error: {error}", file=sys.stderr)
            return 2
        except Exception as error:  # noqa: BLE001 - any training setup/runtime failure
            print(f"Training error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(_train_summary(result), indent=2, sort_keys=True))
        return 0

    if args.command == "evaluate":
        # The evaluation path rebuilds a model and loads a checkpoint; it requires
        # torch, so import lazily to keep the rest of the CLI torch-optional.
        from aerial_seg_lab.models import (
            EvaluationError,
            ModelError,
            evaluate_run,
        )

        try:
            result = evaluate_run(args.run, split=args.split)
        except (EvaluationError, ModelError) as error:
            print(f"Evaluation error: {error}", file=sys.stderr)
            return 2
        except Exception as error:  # noqa: BLE001 - any evaluation setup/runtime failure
            print(f"Evaluation error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(_evaluate_summary(result), indent=2, sort_keys=True))
        return 0

    if args.command == "predict":
        # The prediction path rebuilds a model and loads a checkpoint; it requires
        # torch, so import lazily to keep the rest of the CLI torch-optional.
        from aerial_seg_lab.models import (
            ModelError,
            PredictionError,
            predict as _predict,
        )

        try:
            result = _predict(
                args.checkpoint,
                args.input,
                args.output,
                device=args.device,
            )
        except (PredictionError, ModelError) as error:
            print(f"Prediction error: {error}", file=sys.stderr)
            return 2
        except Exception as error:  # noqa: BLE001 - any prediction setup/runtime failure
            print(f"Prediction error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(_predict_summary(result), indent=2, sort_keys=True))
        return 0

    raise AssertionError(f"Unhandled command: {args}")


if __name__ == "__main__":
    raise SystemExit(main())

