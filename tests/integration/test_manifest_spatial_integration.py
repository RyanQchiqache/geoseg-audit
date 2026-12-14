"""Tests: spatial-validation block embedded in the run manifest.

Verifies the *manifest integration* of the GSA-008 milestone: when a
:class:`~aerial_seg_lab.data.spatial.SpatialValidationResult` is supplied to
``build_run_manifest`` it is embedded as a ``spatial_validation`` block; when
omitted the key is ``None`` and the manifest shape is otherwise unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerial_seg_lab.config.schema import ExperimentConfig, load_experiment_config
from aerial_seg_lab.data.spatial import (
    SPATIAL_SCHEMA_VERSION,
    validate_spatial_metadata,
)
from aerial_seg_lab.manifest import build_run_manifest, manifest_to_json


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


class TestSpatialValidationBlock:
    def test_block_is_embedded_when_supplied(self, config: ExperimentConfig) -> None:
        result = validate_spatial_metadata(
            crs="EPSG:4326",
            footprint="POLYGON((2.35 48.85, 2.36 48.85, 2.36 48.86, 2.35 48.86, 2.35 48.85))",
        )
        manifest = build_run_manifest(config=config, device="cpu", spatial_validation=result)

        block = manifest["spatial_validation"]
        assert block is not None
        assert block["schema_version"] == SPATIAL_SCHEMA_VERSION
        assert block["status"] == "valid"
        assert block["ok"] is True
        assert block["crs"] == "EPSG:4326"

    def test_block_is_none_when_omitted(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")
        assert manifest["spatial_validation"] is None

    def test_missing_status_is_embedded(self, config: ExperimentConfig) -> None:
        result = validate_spatial_metadata()
        manifest = build_run_manifest(config=config, device="cpu", spatial_validation=result)

        block = manifest["spatial_validation"]
        assert block["status"] == "missing"
        assert block["ok"] is False


class TestBackwardCompatibility:
    def test_omitting_spatial_preserves_shape(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")
        assert manifest["spatial_validation"] is None
        assert manifest["dataset_card"] is None
        assert manifest["leakage_audit"] is None
        assert manifest["seed"] == 7
        assert manifest["device"] == "cpu"


class TestSerialisation:
    def test_manifest_with_spatial_is_json_stable(self, config: ExperimentConfig) -> None:
        result = validate_spatial_metadata(
            crs="EPSG:4326",
            footprint="POLYGON((2.35 48.85, 2.36 48.85, 2.36 48.86, 2.35 48.86, 2.35 48.85))",
        )
        manifest = build_run_manifest(config=config, device="cpu", spatial_validation=result)

        first = manifest_to_json(manifest)
        second = manifest_to_json(manifest)
        assert first == second
        assert first.endswith("\n")
        parsed = json.loads(first)
        assert parsed["spatial_validation"]["schema_version"] == SPATIAL_SCHEMA_VERSION


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
