"""Shared training engine integration (unified model/training API, part 2).

Exercises the generic ``train(config)`` end to end on synthetic data and CPU:

* config -> folder dataset (``build_folder_datasets``) -> registry model
  (``build_model``) -> training -> checkpoint -> reload -> validation metrics;
* the model is built *only* through the registry (never a concrete type);
* ``num_classes`` is derived exclusively from ``config.ontology.num_classes``;
* resolved config, metrics, checkpoint and manifest are written to the run dir;
* a checkpoint reload reproduces the validation metrics exactly;
* training is deterministic under a fixed seed;
* the engine never touches the legacy FLAIR / SkyScapes dataset classes.

Torch is required; tests import it via ``pytest.importorskip``. CPU-only, no
datasets, GPU, downloads, cv2 or rasterio.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.config import load_experiment_config
from aerial_seg_lab.data.ontology import LabelOntology
from aerial_seg_lab.models import (
    TrainingError,
    build_model,
    evaluate,
    load_checkpoint,
    restore_checkpoint,
    resolve_device,
    train,
)
from aerial_seg_lab.models.registry import ModelBundle
from aerial_seg_lab.models.training import build_folder_datasets

torch = pytest.importorskip("torch")
nn = torch.nn

SIZE = 32
NUM_CLASSES = 3
RAW_IDS = (1, 2, 3)
REGION_BOUNDS = ((0, 10), (10, 21), (21, 32))
CLASS_BIAS = {1: (1.6, 0.0, 0.0), 2: (0.0, 1.6, 0.0), 3: (0.0, 0.0, 1.6)}
NUM_TRAIN = 6
NUM_VAL = 4
EPOCHS = 2
BATCH = 2


# ---------------------------------------------------------------------------
# Fixtures / helpers (mirror the proven folder fixture)
# ---------------------------------------------------------------------------
def _classes_yaml_text() -> str:
    return (
        "name: custom-scene\n"
        "ignore_index: 255\n"
        "classes:\n"
        "  - raw_id: 1\n"
        "    train_id: 0\n"
        "    name: ground\n"
        "    color: [200, 30, 30]\n"
        "  - raw_id: 2\n"
        "    train_id: 1\n"
        "    name: roof\n"
        "    color: [30, 200, 30]\n"
        "  - raw_id: 3\n"
        "    train_id: 2\n"
        "    name: water\n"
        "    color: [30, 30, 200]\n"
    )


def _config_text(model_name: str = "unet") -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: train-engine\n"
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
        f"  batch_size: {BATCH}\n"
        f"  epochs: {EPOCHS}\n"
        "  learning_rate: 0.01\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: artifacts\n"
    )


def _flair_config_text() -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: train-engine-flair\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: flair\n"
        "  ontology: flair-12\n"
        "  root: data\n"
        "  train_csv: cleaned-train.csv\n"
        "  val_csv: cleaned-val.csv\n"
        "model:\n"
        "  name: unet\n"
        "  backend: smp\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 1\n"
        "  learning_rate: 0.01\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: artifacts\n"
    )


def _sample_arrays(index: int, *, ignore_patch: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1000 + index)
    h = w = SIZE
    mask = np.zeros((h, w), dtype=np.int64)
    image = np.zeros((h, w, 3), dtype=np.float64)
    for raw_id, (c0, c1) in zip(RAW_IDS, REGION_BOUNDS):
        mask[:, c0:c1] = raw_id
        image[:, c0:c1] = CLASS_BIAS[raw_id] + rng.normal(0.0, 0.05, (h, c1 - c0, 3))
    if ignore_patch:
        mask[h // 2 - 2 : h // 2 + 2, w // 2 - 2 : w // 2 + 2] = 255
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).round().astype(np.uint8), mask


def _write_png(path: Path, array: np.ndarray, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode=mode).save(path, format="PNG")


def _write_folder(root: Path) -> None:
    for split, count, ignore in (("train", NUM_TRAIN, False), ("val", NUM_VAL, True)):
        for index in range(count):
            image, mask = _sample_arrays(index, ignore_patch=ignore)
            _write_png(root / "images" / split / f"s{index}.png", image, "RGB")
            _write_png(root / "masks" / split / f"s{index}.png", mask.astype(np.uint8), "L")
    (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")


def _build_env(tmp_path: Path, model_name: str = "unet"):
    root = tmp_path / "data"
    _write_folder(root)
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(_config_text(model_name), encoding="utf-8")
    config = load_experiment_config(cfg_path, check_paths=True)
    return root, config


# ---------------------------------------------------------------------------
# Device selection (CPU and CUDA paths)
# ---------------------------------------------------------------------------
def test_resolve_device_cpu_and_auto() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("  CPU  ") == torch.device("cpu")  # tolerant
    auto = resolve_device("auto")
    assert auto.type in {"cpu", "cuda"}


def test_resolve_device_rejects_unknown() -> None:
    with pytest.raises(TrainingError, match="training.device"):
        resolve_device("tpu")


# ---------------------------------------------------------------------------
# Dataset build (generic folder adapter preserved)
# ---------------------------------------------------------------------------
def test_build_folder_datasets_sizes_and_ignore(tmp_path: Path) -> None:
    _, config = _build_env(tmp_path)
    train_ds, val_ds = build_folder_datasets(config)
    assert len(train_ds) == NUM_TRAIN
    assert val_ds is not None and len(val_ds) == NUM_VAL
    image, mask = train_ds[0]
    assert tuple(image.shape) == (3, SIZE, SIZE)
    assert image.dtype == torch.float32
    assert mask.dtype == torch.int64
    # Raw 1-3 remapped to train 0-2 (never the raw ids).
    assert set(np.unique(mask.numpy()).tolist()) <= {0, 1, 2}


def test_build_folder_datasets_rejects_non_folder(tmp_path: Path) -> None:
    cfg_path = tmp_path / "flair.yaml"
    cfg_path.write_text(_flair_config_text(), encoding="utf-8")
    config = load_experiment_config(cfg_path)  # no check_paths; CSVs need not exist
    with pytest.raises(TrainingError, match="folder' adapter only"):
        build_folder_datasets(config)


# ---------------------------------------------------------------------------
# End-to-end: config -> dataset -> model -> train -> artifacts -> reload
# ---------------------------------------------------------------------------
def test_train_end_to_end_with_registry_model(tmp_path: Path) -> None:
    _, config = _build_env(tmp_path)
    result = train(config)

    # Model-agnostic: num_classes follows the ontology, not any constant.
    assert result.num_classes == NUM_CLASSES == config.ontology.num_classes
    assert result.model_name == "unet"
    assert result.device == "cpu"

    # Training ran the expected number of batches and converged.
    expected_batches = EPOCHS * (NUM_TRAIN // BATCH)
    assert len(result.train_losses) == expected_batches
    assert all(np.isfinite(result.train_losses))
    assert np.isfinite(result.final_train_loss)

    # Validation metrics are present, in range, and beat chance (1/3).
    assert result.val_metrics is not None
    assert 0.0 <= result.val_metrics["pixel_accuracy"] <= 1.0
    assert 0.0 <= result.val_metrics["mean_iou"] <= 1.0
    assert set(result.val_metrics["per_class_iou"]) == {"0", "1", "2"}
    assert result.val_metrics["pixel_accuracy"] > 1 / 3

    # Artifacts written to the run dir.
    assert result.run_dir.is_dir()
    for path in (
        result.config_path,
        result.metrics_path,
        result.checkpoint_path,
        result.manifest_path,
    ):
        assert path.is_file(), path
    # Resolved config records the ontology-derived channel count.
    saved_cfg = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert saved_cfg["num_classes"] == NUM_CLASSES
    saved_metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["val_metrics"]["pixel_accuracy"] == pytest.approx(
        result.val_metrics["pixel_accuracy"]
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["ontology"]["num_classes"] == NUM_CLASSES
    assert manifest["extras"]["model_name"] == "unet"
    assert manifest["metrics"] == result.val_metrics


def test_model_built_only_via_registry(tmp_path: Path) -> None:
    """The engine never names a concrete net; it goes through build_model()."""

    _, config = _build_env(tmp_path)
    bundle = build_model(config)
    assert isinstance(bundle, ModelBundle)
    assert isinstance(bundle.model, nn.Module)
    # The engine's own build path yields a model with the ontology's channels.
    x = torch.randn(1, 3, SIZE, SIZE)
    logits = bundle.model(x)
    assert tuple(logits.shape) == (1, config.ontology.num_classes, SIZE, SIZE)


def test_train_then_checkpoint_reload_reproduces_metrics(tmp_path: Path) -> None:
    _, config = _build_env(tmp_path)
    result = train(config)
    assert result.val_metrics is not None
    trained = result.val_metrics  # the trained model's recorded validation metrics

    # Reload the trained weights into a *fresh* registry model and re-evaluate:
    # the reloaded model must reproduce the trained model's metrics exactly.
    reloaded_bundle = build_model(config)
    restore_checkpoint(reloaded_bundle, result.checkpoint_path)
    train_ds, val_ds = build_folder_datasets(config)

    reloaded = evaluate(
        reloaded_bundle,
        val_ds,  # type: ignore[arg-type]
        num_classes=config.ontology.num_classes,
        ignore_index=config.ontology.ignore_index,
    )
    assert reloaded.pixel_accuracy == pytest.approx(trained["pixel_accuracy"])
    assert reloaded.mean_iou == pytest.approx(trained["mean_iou"])
    for cls_str, value in trained["per_class_iou"].items():
        assert reloaded.per_class_iou[int(cls_str)] == pytest.approx(value)

    # The reloaded model's weights equal the checkpoint's stored weights.
    payload = load_checkpoint(result.checkpoint_path)
    stored = {name: tensor for name, tensor in payload["state_dict"].items()}
    current = dict(reloaded_bundle.model.state_dict())
    assert set(stored) == set(current)
    for name, tensor in stored.items():
        assert torch.equal(tensor, current[name])

    # The checkpoint payload carries the provenance metadata.
    assert payload["num_classes"] == config.ontology.num_classes
    assert payload["model_name"] == "unet"
    assert payload["seed"] == config.project.seed


def test_training_is_deterministic_under_seed(tmp_path: Path) -> None:
    _, config = _build_env(tmp_path)
    run_a = train(config, run_dir=tmp_path / "run_a")
    run_b = train(config, run_dir=tmp_path / "run_b")
    assert list(run_a.train_losses) == list(run_b.train_losses)
    assert run_a.final_train_loss == run_b.final_train_loss
    assert run_a.val_metrics == run_b.val_metrics


# ---------------------------------------------------------------------------
# Adapter / adapter-ontology contract
# ---------------------------------------------------------------------------
def test_output_channels_track_ontology_classes(tmp_path: Path) -> None:
    """A 5-class classes.yaml must yield a 5-channel model through the engine."""

    root = tmp_path / "data"
    classes = []
    for i in range(5):
        classes.append(
            f"  - raw_id: {i + 1}\n"
            f"    train_id: {i}\n"
            f"    name: class_{i}\n"
            f"    color: [10, {10 + i}, {20 + i}]\n"
        )
    text = "name: five\nignore_index: 255\nclasses:\n" + "".join(classes)
    _write_folder(root)
    (root / "classes.yaml").write_text(text, encoding="utf-8")
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(_config_text("unet"), encoding="utf-8")
    config = load_experiment_config(cfg_path, check_paths=True)
    assert config.ontology.num_classes == 5

    bundle = build_model(config)
    assert bundle.num_classes == 5
    assert bundle.model(torch.randn(1, 3, SIZE, SIZE)).shape[1] == 5
    result = train(config)
    assert result.num_classes == 5


def test_non_folder_adapter_requires_explicit_dataset(tmp_path: Path) -> None:
    """The engine only auto-builds folder datasets; others must be supplied."""

    cfg_path = tmp_path / "flair.yaml"
    cfg_path.write_text(_flair_config_text(), encoding="utf-8")
    config = load_experiment_config(cfg_path)
    with pytest.raises(TrainingError, match="pass train_dataset explicitly"):
        train(config)


def test_engine_does_not_import_legacy_datasets() -> None:
    """The engine module itself never references the FLAIR/SkyScapes legacy classes.

    Asserts on the training module's own import graph (deterministic, and
    independent of other tests importing those modules in the same process).
    """

    import ast

    from aerial_seg_lab import models as models_pkg
    from aerial_seg_lab.models import training as training_mod

    # The public API is reachable.
    assert callable(models_pkg.train)

    # No import statement in the engine's source touches the legacy dataset
    # package (covers `import datasets.x`, `from datasets.x import ...`, and
    # bare `import datasets` which would be used to reach them).
    tree = ast.parse(
        Path(training_mod.__file__).read_text(encoding="utf-8")
    )
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
    for name in imported:
        assert not name == "datasets", f"engine imports legacy package: {name}"
        assert not name.startswith("datasets."), (
            f"engine imports legacy dataset module: {name}"
        )


def test_training_error_type() -> None:
    assert issubclass(TrainingError, ValueError)
