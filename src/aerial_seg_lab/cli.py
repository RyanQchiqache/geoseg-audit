"""Command-line entry point for framework diagnostics and metadata inspection."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.util import find_spec

from aerial_seg_lab import __version__
from aerial_seg_lab.config import ConfigError, load_experiment_config
from aerial_seg_lab.data.ontologies import BUILTIN_ONTOLOGIES, get_ontology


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

    raise AssertionError(f"Unhandled command: {args}")


if __name__ == "__main__":
    raise SystemExit(main())

