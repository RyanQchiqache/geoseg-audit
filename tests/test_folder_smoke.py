"""Folder train/evaluation smoke integration (Phase 1 item 5).

Exercises the generic folder workflow end to end on synthetic data and CPU:

* build a temporary folder dataset (``images/{train,val}`` + ``masks/{train,val}``
  + ``classes.yaml``);
* load the folder experiment config and resolve its custom ontology;
* adapt the folder into a torch dataset (raw ids remapped to train ids);
* train ``TinySegmenter`` for a couple of epochs with a deterministic loop;
* save and reload a checkpoint;
* evaluate the reloaded model and report metrics;
* verify output channels equal ``ontology.num_classes``;
* verify ignore-index handling and at least one invalid-label path.

No GPU, real datasets, downloads, cv2, or rasterio are required.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.config.schema import load_experiment_config
from aerial_seg_lab.data.classes import load_classes_file
from aerial_seg_lab.data.folder import FolderAdapter, FolderAdapterError
from aerial_seg_lab.data.ontology import LabelOntology
from aerial_seg_lab.metrics import segment_report
from aerial_seg_lab import smoke

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional
Dataset = torch.utils.data.Dataset
DataLoader = torch.utils.data.DataLoader

SIZE = 32
NUM_CLASSES = 3
RAW_IDS = (1, 2, 3)
REGION_BOUNDS = ((0, 10), (10, 21), (21, 32))
# Distinct per-class channel statistics so the task is learnable in a couple
# of epochs on CPU.
CLASS_BIAS = {1: (1.6, 0.0, 0.0), 2: (0.0, 1.6, 0.0), 3: (0.0, 0.0, 1.6)}
NUM_TRAIN = 6
NUM_VAL = 4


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


def _config_text() -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: folder-smoke\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: folder\n"
        "  ontology: custom-scene\n"
        "  root: data\n"
        "  classes_yaml: classes.yaml\n"
        "model:\n"
        "  name: unet\n"
        "  backend: smp\n"
        "  encoder_name: resnet34\n"
        "  encoder_weights: imagenet\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 2\n"
        "  learning_rate: 0.01\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: artifacts\n"
    )


def _sample_arrays(index: int, *, ignore_patch: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic RGB image + raw-id mask with three vertical class regions."""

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


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(_config_text(), encoding="utf-8")
    return path


class FolderTorchDataset(Dataset):
    """Adapt one labeled folder split into (float CHW image, train-id mask) pairs."""

    def __init__(self, adapter: FolderAdapter, split: str, ontology: LabelOntology) -> None:
        self._samples = adapter.samples(split)
        self._ontology = ontology

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple["torch.Tensor", "torch.Tensor"]:
        sample = self._samples[index]
        if sample.mask is None:
            raise ValueError(f"sample {sample.sample_id!r} has no mask; use a labeled split")
        image = sample.image.astype(np.float32) / 255.0
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        mask = self._ontology.remap_raw_mask(sample.mask)
        self._ontology.validate_train_mask(mask)
        return torch.from_numpy(image), torch.from_numpy(mask.astype(np.int64))


def _train(dataset: Dataset, model: nn.Module, config, ignore_index: int) -> list[float]:
    """Deterministic minimal CPU training loop (fixed seed, no shuffling)."""

    torch.manual_seed(config.project.seed)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=False)
    losses: list[float] = []
    for _ in range(config.training.epochs):
        for images, masks in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return losses


def _fresh_model(config) -> nn.Module:
    torch.manual_seed(config.project.seed)
    return smoke.TinySegmenter(
        in_channels=config.model.in_channels, num_classes=config.num_classes
    )


def _build_env(tmp_path: Path):
    root = tmp_path / "data"
    _write_folder(root)
    config = load_experiment_config(_write_config(tmp_path), check_paths=True)
    ontology = config.ontology
    adapter = FolderAdapter(root, ontology, splits=("train", "val"))
    return root, config, ontology, adapter


# ---------------------------------------------------------------------------
# Config / ontology resolution
# ---------------------------------------------------------------------------


def test_config_resolves_folder_ontology(tmp_path: Path) -> None:
    root, config, ontology, adapter = _build_env(tmp_path)
    assert config.data.adapter == "folder"
    assert ontology.name == "custom-scene"
    assert ontology.num_classes == NUM_CLASSES
    assert config.num_classes == NUM_CLASSES
    assert [item.raw_id for item in ontology.classes] == list(RAW_IDS)
    assert [item.train_id for item in ontology.classes] == [0, 1, 2]
    # The adapter and the config must agree on the label space.
    assert adapter.ontology.raw_to_train == ontology.raw_to_train
    report = adapter.report()
    assert report.ok, report.summary()
    assert report.sample_counts == {"train": NUM_TRAIN, "val": NUM_VAL}
    for split in ("train", "val"):
        split_report = report.split(split)
        assert split_report.role == "labeled"
        adapter.require_labels(split)


# ---------------------------------------------------------------------------
# End-to-end smoke: train -> checkpoint -> reload -> evaluate
# ---------------------------------------------------------------------------


def test_output_channels_equal_ontology_num_classes(tmp_path: Path) -> None:
    _, config, ontology, _ = _build_env(tmp_path)
    model = smoke.TinySegmenter(in_channels=3, num_classes=ontology.num_classes)
    logits = model(torch.zeros(1, 3, SIZE, SIZE))
    assert tuple(logits.shape) == (1, ontology.num_classes, SIZE, SIZE)
    assert ontology.num_classes == len(ontology.classes)


def test_folder_smoke_train_checkpoint_reload_evaluate(tmp_path: Path) -> None:
    root, config, ontology, adapter = _build_env(tmp_path)

    train_ds = FolderTorchDataset(adapter, "train", ontology)
    assert len(train_ds) == NUM_TRAIN

    model = _fresh_model(config)
    losses = _train(train_ds, model, config, ontology.ignore_index)
    assert len(losses) == config.training.epochs * (NUM_TRAIN // config.training.batch_size)
    assert all(np.isfinite(losses))
    assert losses[-1] < losses[0], "loss should decrease over the smoke epochs"

    val_ds = FolderTorchDataset(adapter, "val", ontology)
    before = smoke.evaluate_segmenter(model, val_ds, num_classes=ontology.num_classes)
    assert before.num_classes == NUM_CLASSES
    assert set(before.per_class_iou) == {0, 1, 2}
    assert 0.0 <= before.pixel_accuracy <= 1.0
    # The synthetic task is strongly learnable: comfortably above chance (1/3).
    assert before.pixel_accuracy > 0.6, f"expected learnable accuracy, got {before.pixel_accuracy}"
    # The val split carries an ignore patch that must not affect the metrics.
    val_masks = [s.mask for s in adapter.samples("val")]
    assert any(np.asarray(m).ravel().tolist().count(255) for m in val_masks)

    # Checkpoint round-trip: save, reload into a fresh model, re-evaluate.
    ckpt = tmp_path / "artifacts" / "run" / "model.ckpt"
    smoke.save_checkpoint(model, ckpt)
    assert ckpt.is_file()
    payload = torch.load(ckpt, map_location="cpu")
    assert payload["num_classes"] == ontology.num_classes

    reloaded = _fresh_model(config)
    smoke.load_checkpoint(reloaded, ckpt)
    for (name_a, param_a), (name_b, param_b) in zip(
        model.named_parameters(), reloaded.named_parameters()
    ):
        assert name_a == name_b
        assert torch.equal(param_a, param_b)

    after = smoke.evaluate_segmenter(reloaded, val_ds, num_classes=ontology.num_classes)
    assert after.pixel_accuracy == pytest.approx(before.pixel_accuracy)
    assert after.mean_iou == pytest.approx(before.mean_iou)
    for cls, value in before.per_class_iou.items():
        assert after.per_class_iou[cls] == pytest.approx(value)


def test_folder_smoke_training_is_deterministic(tmp_path: Path) -> None:
    root, config, ontology, adapter = _build_env(tmp_path)
    train_ds = FolderTorchDataset(adapter, "train", ontology)

    first = _train(train_ds, _fresh_model(config), config, ontology.ignore_index)
    second = _train(train_ds, _fresh_model(config), config, ontology.ignore_index)
    assert first == second


# ---------------------------------------------------------------------------
# Ignore-index handling
# ---------------------------------------------------------------------------


def test_loss_ignores_ignore_index_pixels() -> None:
    # Non-uniform logits so a wrong class has a distinct loss.
    logits = torch.zeros(1, NUM_CLASSES, 2, 2)
    logits[0, 0] = 2.0
    logits[0, 1] = 0.5
    # With every non-ignored pixel correct, the loss is the same regardless of
    # what sits in the ignored patch (255 does not contribute at all).
    with_patch = torch.tensor([[[0, 255], [0, 0]]])
    clean = torch.tensor([[[0, 0], [0, 0]]])
    loss_with = F.cross_entropy(logits, with_patch, ignore_index=255)
    loss_clean = F.cross_entropy(logits, clean, ignore_index=255)
    assert torch.isfinite(loss_with)
    assert torch.allclose(loss_with, loss_clean)
    # A wrong non-ignored pixel does change the loss.
    wrong = torch.tensor([[[0, 0], [2, 0]]])
    assert F.cross_entropy(logits, wrong, ignore_index=255) > loss_clean


def test_report_excludes_ignore_index_pixels() -> None:
    target = np.zeros((4, 4), dtype=np.int64)
    target[0, :2] = 1  # a class-1 patch the prediction gets wrong
    prediction = np.zeros((4, 4), dtype=np.int64)

    ignored = segment_report(target, prediction, NUM_CLASSES, ignore_index=1)
    assert ignored.pixel_accuracy == 1.0  # the patch does not count at all

    counted = segment_report(target, prediction, NUM_CLASSES, ignore_index=255)
    # 14 correct of 16 (the 2-pixel patch now counts as class-1 mispredicted as 0).
    assert counted.pixel_accuracy == pytest.approx(14 / 16)


# ---------------------------------------------------------------------------
# Invalid-label paths
# ---------------------------------------------------------------------------


def _write_ontology(tmp_path: Path) -> LabelOntology:
    classes_path = tmp_path / "classes.yaml"
    classes_path.write_text(_classes_yaml_text(), encoding="utf-8")
    return load_classes_file(classes_path)


def test_remap_unmapped_raw_becomes_ignore(tmp_path: Path) -> None:
    ontology = _write_ontology(tmp_path)
    remapped = ontology.remap_raw_mask(np.array([[1], [7]], dtype=np.int64))
    assert remapped.tolist() == [[0], [ontology.ignore_index]]


def test_validate_train_mask_rejects_undeclared_label(tmp_path: Path) -> None:
    ontology = _write_ontology(tmp_path)
    with pytest.raises(ValueError, match="not declared"):
        ontology.validate_train_mask(np.array([[0], [5]], dtype=np.int64))


def test_adapter_flags_invalid_raw_label(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write_folder(root)
    # Overwrite an existing val mask (s0) with an undeclared raw label so the
    # bad value is label-validated (a lone mask would only be a pairing error).
    bad_mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    bad_mask[:, :10] = 1
    bad_mask[:, 10:] = 7  # undeclared raw label
    _write_png(root / "masks" / "val" / "s0.png", bad_mask, "L")

    config = load_experiment_config(_write_config(tmp_path), check_paths=True)
    adapter = FolderAdapter(root, config.ontology, splits=("train", "val"))
    report = adapter.report()
    assert not report.ok
    val_errors = report.split("val").errors
    assert any(error.startswith("invalid mask") for error in val_errors)
    with pytest.raises(FolderAdapterError, match="undeclared label"):
        adapter.validate()


def test_prediction_only_split_cannot_be_evaluated(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write_folder(root)
    shutil.rmtree(root / "masks" / "val")  # val becomes prediction-only

    config = load_experiment_config(_write_config(tmp_path), check_paths=True)
    adapter = FolderAdapter(root, config.ontology, splits=("train", "val"))
    report = adapter.report()
    assert report.split("val").role == "prediction"
    with pytest.raises(FolderAdapterError, match="cannot be used for evaluation"):
        adapter.require_labels("val")
