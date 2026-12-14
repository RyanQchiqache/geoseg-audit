"""Tests: dataset-card and ontology-mapping blocks embedded in the run manifest.

These tests verify the *manifest integration* of the metadata milestone:
when a :class:`DatasetCard` and :class:`OntologyMapping` are supplied to
``build_run_manifest`` they are embedded as ``dataset_card`` /
``ontology_mapping`` blocks; when omitted both are ``None`` and the manifest
is unchanged from the pre-metadata form.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerial_seg_lab.config.schema import ExperimentConfig, load_experiment_config
from aerial_seg_lab.data.card import DatasetCard, parse_card_document
from aerial_seg_lab.data.ontology_mapping import (
    OntologyMapping,
    parse_mapping_document,
)
from aerial_seg_lab.manifest import (
    build_run_manifest,
    manifest_to_json,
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


def _card() -> DatasetCard:
    return parse_card_document(
        {
            "name": "flair",
            "version": "1.0",
            "sensor": "airborne multispectral",
            "geography": "France",
            "annotation_source": "crowd-sourced",
            "season": "summer",
            "limitations": ["no night imagery"],
        }
    )


def _mapping() -> OntologyMapping:
    return parse_mapping_document(
        {
            "name": "flair-to-shared",
            "version": "v2",
            "source_ontology": "flair-12",
            "target_ontology": "shared-aerial-3",
            "relationships": [
                {"source_class": "building", "relationship": "exact", "target_class": "building", "review_status": "approved"},
                {"source_class": "coniferous", "relationship": "merge", "target_class": "vegetation"},
                {"source_class": "water", "relationship": "source_only"},
            ],
            "target_only_classes": ["water"],
        }
    )


class TestDatasetCardBlock:
    def test_card_is_embedded_when_supplied(self, config: ExperimentConfig) -> None:
        card = _card()
        manifest = build_run_manifest(config=config, device="cpu", dataset_card=card)

        block = manifest["dataset_card"]
        assert block["name"] == "flair"
        assert block["version"] == "1.0"
        assert block["sensor"] == "airborne multispectral"
        assert block["geography"] == "France"
        assert block["annotation_source"] == "crowd-sourced"
        assert block["season"] == "summer"
        assert block["limitations"] == ["no night imagery"]
        assert block["schema_version"] == card.schema_version

    def test_card_block_is_none_when_omitted(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")

        assert manifest["dataset_card"] is None

    def test_card_geospatial_fields_are_embedded(self, config: ExperimentConfig) -> None:
        card = parse_card_document(
            {
                "name": "flair",
                "version": "1.0",
                "sensor": "airborne multispectral",
                "geography": "France",
                "annotation_source": "crowd-sourced",
                "scene_group_id": "scene01",
                "sample_id_provenance": "normalized-relative-path",
                "crs": "EPSG:32631",
                "footprint": "POLYGON((2.35 48.85, 2.36 48.85, 2.36 48.86, 2.35 48.86, 2.35 48.85))",
                "geography_status": "known",
            }
        )
        manifest = build_run_manifest(config=config, device="cpu", dataset_card=card)

        block = manifest["dataset_card"]
        assert block["scene_group_id"] == "scene01"
        assert block["sample_id_provenance"] == "normalized-relative-path"
        assert block["crs"] == "EPSG:32631"
        assert block["footprint"].startswith("POLYGON(")
        assert block["geography_status"] == "known"
        assert json.loads(manifest_to_json(manifest))["dataset_card"]["crs"] == "EPSG:32631"

    def test_card_geospatial_fields_default_to_none_when_omitted(
        self, config: ExperimentConfig
    ) -> None:
        card = _card()
        manifest = build_run_manifest(config=config, device="cpu", dataset_card=card)

        block = manifest["dataset_card"]
        assert block["scene_group_id"] is None
        assert block["sample_id_provenance"] is None
        assert block["crs"] is None
        assert block["footprint"] is None
        assert block["geography_status"] is None


class TestOntologyMappingBlock:
    def test_mapping_is_embedded_when_supplied(self, config: ExperimentConfig) -> None:
        mapping = _mapping()
        manifest = build_run_manifest(
            config=config, device="cpu", ontology_mapping=mapping
        )

        block = manifest["ontology_mapping"]
        assert block["name"] == "flair-to-shared"
        assert block["version"] == "v2"
        assert block["source_ontology"] == "flair-12"
        assert block["target_ontology"] == "shared-aerial-3"
        assert block["target_only_classes"] == ["water"]
        assert len(block["relationships"]) == 3
        first = block["relationships"][0]
        assert first["source_class"] == "building"
        assert first["relationship"] == "exact"
        assert first["target_class"] == "building"
        assert first["review_status"] == "approved"

    def test_mapping_block_records_computed_retained_coverage(self, config: ExperimentConfig) -> None:
        mapping = _mapping()
        manifest = build_run_manifest(
            config=config, device="cpu", ontology_mapping=mapping
        )

        block = manifest["ontology_mapping"]
        # 2 of 3 source classes retained (exact + merge), water is source_only.
        assert block["computed_retained_coverage"] == pytest.approx(2 / 3)

    def test_mapping_block_is_none_when_omitted(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")

        assert manifest["ontology_mapping"] is None


class TestBackwardCompatibility:
    def test_omitting_metadata_preserves_pre_metadata_shape(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")

        assert manifest["dataset_card"] is None
        assert manifest["ontology_mapping"] is None
        assert manifest["shared_mapping"] is None
        # Core fields unaffected.
        assert manifest["seed"] == 7
        assert manifest["device"] == "cpu"
        assert manifest["ontology"] == {"name": "flair-12", "num_classes": 12}

    def test_metadata_and_shared_mapping_coexist(self, config: ExperimentConfig) -> None:
        from aerial_seg_lab.data.mappings import FLAIR_12_TO_SHARED_AERIAL_3

        manifest = build_run_manifest(
            config=config,
            device="cpu",
            dataset_card=_card(),
            ontology_mapping=_mapping(),
            shared_mapping=FLAIR_12_TO_SHARED_AERIAL_3,
        )

        assert manifest["dataset_card"] is not None
        assert manifest["ontology_mapping"] is not None
        assert manifest["shared_mapping"] is not None


class TestSerialisation:
    def test_manifest_with_metadata_is_json_serialisable_and_stable(
        self, config: ExperimentConfig
    ) -> None:
        manifest = build_run_manifest(
            config=config,
            device="cpu",
            dataset_card=_card(),
            ontology_mapping=_mapping(),
        )

        first = manifest_to_json(manifest)
        second = manifest_to_json(manifest)
        assert first == second
        assert first.endswith("\n")
        # The embedded blocks round-trip through JSON.
        import json

        parsed = json.loads(first)
        assert parsed["dataset_card"]["name"] == "flair"
        assert parsed["ontology_mapping"]["name"] == "flair-to-shared"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
