"""Tests for run manifest building, serialisation, and determinism."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerial_seg_lab.config.schema import ExperimentConfig, load_experiment_config
from aerial_seg_lab.data.mappings import FLAIR_12_TO_SHARED_AERIAL_3
from aerial_seg_lab.manifest import (
    build_run_manifest,
    manifest_to_json,
    split_fingerprint,
    write_run_manifest,
)


@pytest.fixture()
def config(tmp_path: Path) -> ExperimentConfig:
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "schema_version: 1\n"
        "project:\n"
        "  name: smoke\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: flair\n"
        "  ontology: flair-12\n"
        "  root: /data/flair\n"
        "  train_csv: train.csv\n"
        "  val_csv: val.csv\n"
        "model:\n"
        "  name: unet\n"
        "  backend: smp\n"
        "  encoder_name: resnet34\n"
        "  encoder_weights: imagenet\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 1\n"
        "  learning_rate: 0.001\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: /out\n",
        encoding="utf-8",
    )
    return load_experiment_config(cfg_file)


def test_manifest_records_core_fields(config: ExperimentConfig) -> None:
    manifest = build_run_manifest(config=config, device="cpu", metrics={"mIoU": 0.5})

    assert manifest["schema_version"] == 1
    assert manifest["seed"] == 7
    assert manifest["device"] == "cpu"
    assert manifest["ontology"] == {"name": "flair-12", "num_classes": 12}
    assert manifest["metrics"] == {"mIoU": 0.5}
    assert manifest["shared_mapping"] is None
    assert manifest["package"]["name"] == "aerial-seg-lab"
    assert manifest["code"] == {"commit": None, "dirty": None}


def test_manifest_records_shared_mapping(config: ExperimentConfig) -> None:
    manifest = build_run_manifest(
        config=config,
        device="cpu",
        shared_mapping=FLAIR_12_TO_SHARED_AERIAL_3,
    )

    ref = manifest["shared_mapping"]
    assert ref["name"] == FLAIR_12_TO_SHARED_AERIAL_3.name
    assert ref["source"] == "flair-12"
    assert ref["target"] == "shared-aerial-3"
    # Keys serialised as strings, sorted, and round-trippable to ints.
    assert ref["train_to_shared"] == {str(k): v for k, v in sorted(FLAIR_12_TO_SHARED_AERIAL_3.train_to_shared.items())}


def test_split_fingerprint_is_deterministic_and_order_independent() -> None:
    a = split_fingerprint({"val": "a/b/val.csv", "train": "a/b/train.csv"})
    b = split_fingerprint({"train": "a/b/train.csv", "val": "a/b/val.csv"})
    assert a == b
    assert len(a) == 64
    c = split_fingerprint({"val": "a/b/OTHER.csv"})
    assert c != a


def test_split_paths_recorded_in_manifest(config: ExperimentConfig) -> None:
    manifest = build_run_manifest(
        config=config,
        device="cpu",
        split_paths={"val": config.data.val_csv, "train": config.data.train_csv},
    )

    assert manifest["split"]["fingerprint"] == split_fingerprint(
        {"val": config.data.val_csv, "train": config.data.train_csv}
    )
    assert set(manifest["split"]["paths"]) == {"train", "val"}


def test_manifest_json_is_stable_and_writable(config: ExperimentConfig, tmp_path: Path) -> None:
    manifest = build_run_manifest(config=config, device="cpu", metrics={"a": 1, "b": 2})

    first = manifest_to_json(manifest)
    second = manifest_to_json(manifest)
    assert first == second
    assert first.endswith("\n")

    out = tmp_path / "nested" / "manifest.json"
    write_run_manifest(manifest, out)
    assert out.is_file()
    assert out.read_text(encoding="utf-8") == first
