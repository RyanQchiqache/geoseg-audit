"""Tests: leakage-audit block embedded in the run manifest.

Verifies the *manifest integration* of the leakage-audit milestone: when a
:class:`~aerial_seg_lab.data.leakage_audit.LeakageAuditReport` is supplied to
``build_run_manifest`` it is embedded as a ``leakage_audit`` block; when omitted
the key is ``None`` and the manifest is byte-for-byte identical to the
pre-audit form.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.config.schema import ExperimentConfig, load_experiment_config
from aerial_seg_lab.data.leakage_audit import (
    CHECK_PARENT_GROUP_OVERLAP,
    run_leakage_audit,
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


def _png_bytes(seed: int) -> bytes:
    import io

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _write_leaky_dataset(root: Path) -> None:
    """A tiny dataset with one cross-split exact duplicate and one missing mask."""

    import io

    shared = _png_bytes(7)
    # train/s0 and val/s0 share identical bytes -> cross-split exact duplicate.
    # train/s1 is unique but its mask is dropped -> mismatched pair ID.
    samples = (
        ("train", "s0", shared, True),
        ("val", "s0", shared, True),
        ("train", "s1", _png_bytes(2), False),
    )
    for split, stem, image_bytes, write_mask in samples:
        image_path = root / "images" / split / f"{stem}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(image_bytes)
        if write_mask:
            mask_path = root / "masks" / split / f"{stem}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(10_000 + (ord(split[0]) + ord(stem[-1])))
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 2, (8, 8), dtype=np.uint8), "L").save(
                buf, format="PNG"
            )
            mask_path.write_bytes(buf.getvalue())


def _write_parent_overlap_dataset(root: Path) -> None:
    """Unique bytes per split, but a shared hierarchical parent spanning splits."""

    for split in ("train", "val", "test"):
        image_path = root / "images" / split / "s0.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(_png_bytes(ord(split[0])))
        mask_path = root / "masks" / split / "s0.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.write_bytes(_png_bytes(ord(split[0]) + 500))


class TestLeakageAuditBlock:
    def test_audit_is_embedded_when_supplied(self, config: ExperimentConfig, tmp_path: Path) -> None:
        _write_leaky_dataset(tmp_path / "data")
        audit = run_leakage_audit(tmp_path / "data", run_perceptual=False)
        manifest = build_run_manifest(config=config, device="cpu", leakage_audit=audit)

        block = manifest["leakage_audit"]
        assert block is not None
        assert block["schema_version"] == audit.schema_version
        assert block["ok"] is audit.ok
        assert block["error_count"] == audit.error_count
        assert isinstance(block["findings"], list)
        # The exact-duplicate finding is present.
        assert any(f["check"] == "exact_duplicate" for f in block["findings"])

    def test_parent_group_overlap_finding_is_embedded(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        _write_parent_overlap_dataset(tmp_path / "data")
        group_map = {
            "train:s0": "scene-A/tile-01",
            "val:s0": "scene-A/tile-02",  # shared parent "scene-A" across splits
            "test:s0": "scene-B/tile-01",  # distinct parent -> no leakage
        }
        audit = run_leakage_audit(
            tmp_path / "data", run_perceptual=False, group_map=group_map
        )
        manifest = build_run_manifest(config=config, device="cpu", leakage_audit=audit)

        block = manifest["leakage_audit"]
        assert block["ok"] is False
        assert CHECK_PARENT_GROUP_OVERLAP in block["checks"]
        parent_findings = [
            f for f in block["findings"] if f["check"] == CHECK_PARENT_GROUP_OVERLAP
        ]
        assert len(parent_findings) == 1
        assert parent_findings[0]["sample_ids"] == ["train:s0", "val:s0"]
        # Distinct group IDs (not a direct cross-split collision).
        assert "cross_split_group" not in block["checks"]

    def test_audit_block_is_none_when_omitted(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")
        assert manifest["leakage_audit"] is None

    def test_audit_block_preserves_source(self, config: ExperimentConfig, tmp_path: Path) -> None:
        _write_leaky_dataset(tmp_path / "data")
        audit = run_leakage_audit(
            tmp_path / "data", run_perceptual=False, source="configs/exp.yaml"
        )
        manifest = build_run_manifest(config=config, device="cpu", leakage_audit=audit)
        assert manifest["leakage_audit"]["source"] == "configs/exp.yaml"


class TestBackwardCompatibility:
    def test_omitting_audit_preserves_shape(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config=config, device="cpu")
        assert manifest["leakage_audit"] is None
        assert manifest["dataset_card"] is None
        assert manifest["ontology_mapping"] is None
        # Core fields unaffected.
        assert manifest["seed"] == 7
        assert manifest["device"] == "cpu"

    def test_audit_coexists_with_other_metadata(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        from aerial_seg_lab.data.card import parse_card_document
        from aerial_seg_lab.data.ontology_mapping import parse_mapping_document

        _write_leaky_dataset(tmp_path / "data")
        audit = run_leakage_audit(tmp_path / "data", run_perceptual=False)
        card = parse_card_document(
            {
                "name": "flair",
                "version": "1.0",
                "sensor": "airborne",
                "geography": "France",
                "annotation_source": "crowd-sourced",
                "season": "summer",
                "limitations": [],
            }
        )
        mapping = parse_mapping_document(
            {
                "name": "flair-to-shared",
                "version": "v2",
                "source_ontology": "flair-12",
                "target_ontology": "shared-aerial-3",
                "relationships": [
                    {"source_class": "building", "relationship": "exact", "target_class": "building"}
                ],
            }
        )

        manifest = build_run_manifest(
            config=config,
            device="cpu",
            dataset_card=card,
            ontology_mapping=mapping,
            leakage_audit=audit,
        )
        assert manifest["dataset_card"] is not None
        assert manifest["ontology_mapping"] is not None
        assert manifest["leakage_audit"] is not None


class TestSerialisation:
    def test_manifest_with_audit_is_json_stable(self, config: ExperimentConfig, tmp_path: Path) -> None:
        _write_leaky_dataset(tmp_path / "data")
        audit = run_leakage_audit(tmp_path / "data", run_perceptual=False)
        manifest = build_run_manifest(config=config, device="cpu", leakage_audit=audit)

        first = manifest_to_json(manifest)
        second = manifest_to_json(manifest)
        assert first == second
        assert first.endswith("\n")
        parsed = json.loads(first)
        assert parsed["leakage_audit"]["schema_version"] == audit.schema_version


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
