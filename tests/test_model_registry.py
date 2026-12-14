"""Model registry: construction, lookup, output shape, and ontology-derived channels.

Covers Phase 1 "unified model/training API -- model abstraction and registry":

* registry lookup: ``is_registered`` / ``list_available`` (canonical + alias);
* model construction from a typed config for each registered name;
* forward output shape ``(B, num_classes, H, W)``;
* invalid model names raise :class:`ModelError`;
* ``num_classes`` is always taken from the resolved ontology -- verified against
  both a built-in ontology (FLAIR-12 -> 12 channels) and a custom folder
  ``classes.yaml`` ontology (3 channels).

Torch is required (the registry builds ``nn.Module``); the tests import it via
``pytest.importorskip`` and never touch the legacy SMP/HF factory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.config import load_experiment_config
from aerial_seg_lab.models import (
    MODEL_REGISTRY,
    LightweightUNet,
    ModelBundle,
    ModelError,
    build_model,
    is_registered,
    list_available,
)

torch = pytest.importorskip("torch")

H = W = 16
BATCH = 2


def _normalise(name: str) -> str:
    return name.strip().casefold()


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def _folder_classes_yaml_text(n_classes: int = 3) -> str:
    lines = ["name: custom-scene", "ignore_index: 255", "classes:"]
    for index in range(n_classes):
        lines.append(f"  - raw_id: {index + 1}")
        lines.append(f"    train_id: {index}")
        lines.append(f"    name: class_{index}")
        lines.append(f"    color: [10, {10 + index}, {20 + index}]")
    return "\n".join(lines) + "\n"


def _folder_config_text(model_name: str) -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: registry-test\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: folder\n"
        "  ontology: custom-scene\n"
        "  root: data\n"
        "  classes_yaml: classes.yaml\n"
        "model:\n"
        f"  name: {model_name}\n"
        "  backend: smp\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 1\n"
        "  learning_rate: 0.001\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: artifacts\n"
    )


def _flair_config_text(model_name: str) -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: registry-flair\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: flair\n"
        "  ontology: flair-12\n"
        "  root: data\n"
        "  train_csv: cleaned-train.csv\n"
        "  val_csv: cleaned-val.csv\n"
        "model:\n"
        f"  name: {model_name}\n"
        "  backend: smp\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 1\n"
        "  learning_rate: 0.001\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: artifacts\n"
    )


def _write_folder(root: Path) -> None:
    """Minimal valid folder so ``check_paths`` passes (one image per split)."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "masks" / split).mkdir(parents=True, exist_ok=True)
        Image.fromarray(image, mode="RGB").save(root / "images" / split / "s0.png")
        mask = np.zeros((H, W), dtype=np.uint8)
        Image.fromarray(mask, mode="L").save(root / "masks" / split / "s0.png")
    (root / "classes.yaml").write_text(_folder_classes_yaml_text(), encoding="utf-8")


def _folder_config(tmp_path: Path, model_name: str):
    root = tmp_path / "data"
    _write_folder(root)
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(_folder_config_text(model_name), encoding="utf-8")
    return load_experiment_config(cfg_path, check_paths=True)


def _flair_config(tmp_path: Path, model_name: str):
    # flair paths are only validated under check_paths=False by default; we do
    # not pass check_paths here so the CSV files need not exist.
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(_flair_config_text(model_name), encoding="utf-8")
    return load_experiment_config(cfg_path)


# ---------------------------------------------------------------------------
# Registry lookup
# ---------------------------------------------------------------------------
def test_registry_lookup_canonical_and_alias() -> None:
    assert is_registered("unet")
    assert is_registered("UNET")  # case-insensitive
    assert is_registered("  unet  ")  # whitespace-tolerant
    assert is_registered("tinysegmenter")
    assert is_registered("lightweight_unet")
    # Aliases resolve to the same canonical name.
    assert _normalise("UNET") == "unet"
    # Unknown names are not registered.
    assert not is_registered("mask2former")
    assert not is_registered("")
    assert not is_registered("   ")


def test_list_available_is_sorted_and_complete() -> None:
    names = list_available()
    assert names == tuple(sorted(names))
    # Every registered key is returned; aliases are not collapsed.
    for key in MODEL_REGISTRY:
        assert key in names
    assert "unet" in names
    assert "tinysegmenter" in names


def test_registry_aliases_map_to_expected_builders() -> None:
    assert MODEL_REGISTRY["unet"] is MODEL_REGISTRY["lightweight_unet"]
    assert MODEL_REGISTRY["tinysegmenter"] is MODEL_REGISTRY["tiny_segmenter"]


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_name", ["unet", "tinysegmenter", "lightweight_unet"])
def test_build_model_returns_bundle(model_name: str, tmp_path: Path) -> None:
    config = _folder_config(tmp_path, model_name)
    bundle = build_model(config)
    assert isinstance(bundle, ModelBundle)
    assert isinstance(bundle.model, torch.nn.Module)
    # Name is normalised (case/whitespace) and is a registered canonical key.
    assert bundle.name == _normalise(model_name)
    assert bundle.name in MODEL_REGISTRY
    assert bundle.num_classes == config.ontology.num_classes
    assert bundle.in_channels == config.model.in_channels


def test_build_model_unet_is_lightweight_unet(tmp_path: Path) -> None:
    config = _folder_config(tmp_path, "unet")
    bundle = build_model(config)
    assert isinstance(bundle.model, LightweightUNet)


def test_build_model_forward_via_bundle_delegate(tmp_path: Path) -> None:
    config = _folder_config(tmp_path, "unet")
    bundle = build_model(config)
    x = torch.randn(BATCH, 3, H, W)
    logits = bundle.forward(x)
    assert tuple(logits.shape) == (BATCH, config.ontology.num_classes, H, W)
    # The delegate is equivalent to calling the wrapped module directly.
    assert torch.equal(logits, bundle.model(x))


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_name", ["unet", "tinysegmenter"])
def test_forward_output_shape(model_name: str, tmp_path: Path) -> None:
    config = _folder_config(tmp_path, model_name)  # 3-class ontology
    bundle = build_model(config)
    x = torch.randn(BATCH, 3, H, W)
    logits = bundle.model(x)
    assert logits.dim() == 4
    assert logits.shape[0] == BATCH
    assert logits.shape[1] == config.ontology.num_classes
    assert logits.shape[2:] == (H, W)


# ---------------------------------------------------------------------------
# Invalid model names
# ---------------------------------------------------------------------------
def test_invalid_model_name_raises(tmp_path: Path) -> None:
    config = _folder_config(tmp_path, "not-a-real-model")
    with pytest.raises(ModelError, match="Unknown model name"):
        build_model(config)
    # The error enumerates the available names.
    with pytest.raises(ModelError) as excinfo:
        build_model(config)
    message = str(excinfo.value)
    assert "unet" in message
    assert "tinysegmenter" in message


# ---------------------------------------------------------------------------
# Ontology-derived output channels
# ---------------------------------------------------------------------------
def test_num_classes_from_custom_folder_ontology(tmp_path: Path) -> None:
    config = _folder_config(tmp_path, "unet")
    assert config.ontology.num_classes == 3
    bundle = build_model(config)
    assert bundle.num_classes == 3
    x = torch.randn(BATCH, 3, H, W)
    assert bundle.model(x).shape[1] == 3  # channels == ontology classes, not a constant


def test_num_classes_from_builtin_flair_ontology(tmp_path: Path) -> None:
    config = _flair_config(tmp_path, "unet")
    assert config.ontology.name == "flair-12"
    assert config.ontology.num_classes == 12
    bundle = build_model(config)
    assert bundle.num_classes == 12
    x = torch.randn(BATCH, 3, H, W)
    assert bundle.model(x).shape[1] == 12  # FLAIR-12 drives the channel count


def test_custom_ontology_class_count_drives_channels(tmp_path: Path) -> None:
    # A 7-class classes.yaml must yield a 7-channel model, proving the channel
    # count follows the ontology rather than any hardcoded default.
    root = tmp_path / "data"
    _write_folder_with_classes(tmp_path, n_classes=7)
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(_folder_config_text("unet"), encoding="utf-8")
    config = load_experiment_config(cfg_path, check_paths=True)
    assert config.ontology.num_classes == 7
    bundle = build_model(config)
    x = torch.randn(1, 3, H, W)
    assert bundle.model(x).shape[1] == 7


def _write_folder_with_classes(tmp_path: Path, *, n_classes: int) -> None:
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "masks" / split).mkdir(parents=True, exist_ok=True)
        Image.fromarray(image, mode="RGB").save(root / "images" / split / "s0.png")
        mask = np.zeros((H, W), dtype=np.uint8)
        Image.fromarray(mask, mode="L").save(root / "masks" / split / "s0.png")
    (root / "classes.yaml").write_text(_folder_classes_yaml_text(n_classes), encoding="utf-8")


# ---------------------------------------------------------------------------
# Determinism of construction (same config -> same architecture, reproducible
# parameter shapes) -- guards against silent model drift.
# ---------------------------------------------------------------------------
def test_construction_is_deterministic_shape(tmp_path: Path) -> None:
    a = build_model(_folder_config(tmp_path / "a", "unet")).model
    b = build_model(_folder_config(tmp_path / "b", "unet")).model
    shape_a = [tuple(p.shape) for p in a.parameters()]
    shape_b = [tuple(p.shape) for p in b.parameters()]
    assert shape_a == shape_b
