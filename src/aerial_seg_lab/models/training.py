"""Shared training engine for the generic segmentation framework.

This is the part-2 half of the unified model/training API: a single,
model-agnostic ``train()`` entry point that drives the full
"build model -> train -> checkpoint -> reload -> evaluate" contract from a
validated :class:`~aerial_seg_lab.config.schema.ExperimentConfig`.

Design invariants
-----------------
* The model is constructed **only** through
  :func:`aerial_seg_lab.models.registry.build_model`; the engine never names a
  concrete ``nn.Module`` type. It only talks to the :class:`ModelBundle`.
* ``num_classes`` is derived **exclusively** from
  ``config.ontology.num_classes`` -- it is never read from a raw config field,
  so the label space and the output channel count cannot drift apart (this holds
  for built-in FLAIR/SkyScapes ontologies and for a folder ``classes.yaml``).
* Data enters as a generic ``torch.utils.data.Dataset``. The engine ships a
  :class:`FolderTorchDataset` + :func:`build_folder_datasets` convenience that
  adapts the generic folder adapter; it does **not** reimplement the legacy
  FLAIR / SkyScapes dataset classes (those live in ``datasets/`` and are
  untouched), and callers may pass their own datasets for any adapter.
* Artifacts (resolved config, validation metrics, checkpoint, run manifest) are
  written to a deterministic run directory under ``config.output.root``.

This module requires torch (it trains ``nn.Module``); it is imported lazily by
the callers that actually train (this API, tests), so the rest of the package
stays importable without torch.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import aerial_seg_lab

from aerial_seg_lab.config.schema import (
    ConfigError,
    ExperimentConfig,
    FOLDER_ADAPTER,
    experiment_config_from_dict,
)
from aerial_seg_lab.data.folder import FolderAdapter, FolderAdapterError
from aerial_seg_lab.data.ontology import LabelOntology
from aerial_seg_lab.manifest import build_run_manifest, split_fingerprint, write_run_manifest
from aerial_seg_lab.metrics import SegmentationReport, segment_report
from aerial_seg_lab.models.registry import ModelBundle, ModelError, build_model


class TrainingError(ValueError):
    """Raised when a training run cannot be constructed or does not converge."""


class EvaluationError(ValueError):
    """Raised when a saved run cannot be evaluated (missing/invalid artifacts)."""


#: Optimisers the engine supports, keyed by the lower-cased config value.
_SUPPORTED_OPTIMISERS = {"adam", "sgd"}


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------


def resolve_device(requested: str) -> "torch.device":
    """Map a config ``training.device`` value to a concrete ``torch.device``.

    * ``auto`` -> CUDA when available, otherwise CPU.
    * ``cpu``  -> CPU.
    * ``cuda`` -> CUDA (raises :class:`TrainingError` when no CUDA device exists).
    """

    key = (requested or "auto").strip().casefold()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key == "cpu":
        return torch.device("cpu")
    if key == "cuda":
        if not torch.cuda.is_available():
            raise TrainingError(
                "training.device is 'cuda' but no CUDA device is available"
            )
        return torch.device("cuda")
    raise TrainingError(
        f"training.device must be one of: auto, cpu, cuda; got {requested!r}"
    )


# ---------------------------------------------------------------------------
# Deterministic seeding
# ---------------------------------------------------------------------------


def _seed_everything(seed: int) -> None:
    """Seed Python / NumPy / torch RNGs so a run is reproducible from the config."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Folder -> torch dataset adaptation (the generic data source for training)
# ---------------------------------------------------------------------------


class FolderTorchDataset(Dataset):
    """Adapt one *labeled* folder split into ``(float CHW image, train-id mask)``.

    Images are decoded by :class:`~aerial_seg_lab.data.folder.FolderAdapter` as
    ``uint8`` HWC, normalised to ``[0, 1]`` and transposed to CHW float32. Masks
    are remapped from raw dataset IDs to contiguous train IDs via the ontology
    (unmapped values become the ignore index) and validated, so the tensor the
    model sees already matches ``config.ontology``.
    """

    def __init__(self, adapter: FolderAdapter, split: str, ontology: LabelOntology) -> None:
        self.adapter = adapter
        self.split = split
        self.ontology = ontology
        adapter.require_labels(split)
        self._samples = adapter.samples(split)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
        sample = self._samples[index]
        if sample.mask is None:
            raise ValueError(
                f"sample {sample.sample_id!r} has no mask; use a labeled split"
            )
        image = sample.image.astype(np.float32) / 255.0
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        mask = self.ontology.remap_raw_mask(sample.mask)
        self.ontology.validate_train_mask(mask)
        return torch.from_numpy(image), torch.from_numpy(mask.astype(np.int64))


def build_folder_datasets(
    config: ExperimentConfig,
    *,
    train_split: str = "train",
    val_split: str = "val",
) -> tuple[FolderTorchDataset, FolderTorchDataset | None]:
    """Build the train/val torch datasets for a ``folder`` experiment.

    The adapter is validated up front (pairing / dimension / label errors fail
    loudly rather than mid-epoch). When the validation split has no masks it is
    a prediction-only split and ``val_dataset`` is returned as ``None`` -- it
    must not be evaluated as a labeled split.
    """

    if config.data.adapter != FOLDER_ADAPTER:
        raise TrainingError(
            f"build_folder_datasets supports the 'folder' adapter only, "
            f"got {config.data.adapter!r}"
        )

    adapter = FolderAdapter(
        config.data.root,
        config.ontology,
        splits=[train_split, val_split],
    )
    # Fail loudly on pairing / dimension / label errors before any training.
    adapter.validate()
    report = adapter.report()

    train_dataset = FolderTorchDataset(adapter, train_split, config.ontology)
    val_labeled = report.split(val_split).is_labeled
    val_dataset = (
        FolderTorchDataset(adapter, val_split, config.ontology)
        if val_labeled
        else None
    )
    return train_dataset, val_dataset


# ---------------------------------------------------------------------------
# Training result / artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainResult:
    """Outcome of a :func:`train` run plus the artifact paths it produced."""

    run_dir: Path
    device: str
    seed: int
    model_name: str
    backend: str
    num_classes: int
    epochs: int
    final_train_loss: float
    train_losses: tuple[float, ...]
    val_metrics: Mapping[str, Any] | None
    config_path: Path
    metrics_path: Path
    checkpoint_path: Path
    manifest_path: Path


def _metrics_to_dict(report: SegmentationReport) -> dict[str, Any]:
    return {
        "pixel_accuracy": report.pixel_accuracy,
        "mean_iou": report.mean_iou,
        "per_class_iou": {str(k): v for k, v in report.per_class_iou.items()},
        "num_classes": report.num_classes,
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Optimiser / loss construction (model-agnostic)
# ---------------------------------------------------------------------------


def _make_optimizer(params, *, name: str, learning_rate: float) -> "torch.optim.Optimizer":
    key = (name or "adam").strip().casefold()
    if key not in _SUPPORTED_OPTIMISERS:
        raise TrainingError(
            f"unsupported optimiser {name!r}; expected one of {sorted(_SUPPORTED_OPTIMISERS)}"
        )
    if key == "sgd":
        return torch.optim.SGD(params, lr=learning_rate)
    return torch.optim.Adam(params, lr=learning_rate)


def _make_loss(ontology: LabelOntology) -> "torch.nn.Module":
    return torch.nn.CrossEntropyLoss(ignore_index=ontology.ignore_index)


# ---------------------------------------------------------------------------
# Inference / evaluation (model-agnostic over a ModelBundle)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    bundle: ModelBundle,
    dataset: Dataset,
    *,
    num_classes: int,
    ignore_index: int,
    device: "torch.device" | None = None,
    batch_size: int = 8,
) -> SegmentationReport:
    """Run ``bundle`` over ``dataset`` and return a numpy-only report.

    Mirrors the legacy smoke evaluator but operates on the registry's
    :class:`ModelBundle`, so it is independent of which architecture was chosen.
    """

    if device is None:
        try:
            device = next(bundle.model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    bundle.model.to(device)
    bundle.model.eval()

    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for images, masks in loader:
        images = images.to(device)
        logits = bundle.model(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        targets = masks.cpu().numpy()
        for p, t in zip(preds, targets):
            all_predictions.append(p)
            all_targets.append(t)

    if not all_targets:
        return SegmentationReport(
            num_classes=num_classes,
            pixel_accuracy=0.0,
            mean_iou=0.0,
            per_class_iou={i: 0.0 for i in range(num_classes)},
        )

    target = np.concatenate([t.ravel() for t in all_targets])
    prediction = np.concatenate([p.ravel() for p in all_predictions])
    return segment_report(target, prediction, num_classes, ignore_index=ignore_index)


# ---------------------------------------------------------------------------
# Checkpoint save / reload (model-agnostic)
# ---------------------------------------------------------------------------


def save_checkpoint(
    bundle: ModelBundle,
    path: str | Path,
    *,
    seed: int,
    device: str,
    final_train_loss: float,
    config: Mapping[str, Any] | None = None,
    val_metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a model's weights + provenance metadata to ``path``."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": bundle.model.state_dict(),
        "model_name": bundle.name,
        "backend": bundle.backend,
        "num_classes": bundle.num_classes,
        "in_channels": bundle.in_channels,
        "seed": int(seed),
        "device": str(device),
        "final_train_loss": float(final_train_loss),
        "config": dict(config) if config else None,
        "val_metrics": dict(val_metrics) if val_metrics else None,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, *, map_location: str = "cpu") -> dict[str, Any]:
    """Load a checkpoint payload produced by :func:`save_checkpoint`."""

    return torch.load(Path(path), map_location=map_location)


def restore_checkpoint(bundle: ModelBundle, path: str | Path) -> ModelBundle:
    """Load saved weights into an already-built :class:`ModelBundle` and return it.

    This is the model-agnostic reload path: the caller builds a fresh model with
    :func:`build_model` and then restores the state dict, so the engine never
    needs to know the concrete ``nn.Module`` type.
    """

    payload = load_checkpoint(path)
    bundle.model.load_state_dict(payload["state_dict"])
    return bundle


# ---------------------------------------------------------------------------
# Public training API
# ---------------------------------------------------------------------------


def train(
    config: ExperimentConfig,
    *,
    train_dataset: Dataset | None = None,
    val_dataset: Dataset | None = None,
    run_dir: str | Path | None = None,
    train_split: str = "train",
    val_split: str = "val",
    optimiser: str = "adam",
) -> TrainResult:
    """Train the model named by a validated :class:`ExperimentConfig`.

    * The model is built **only** via :func:`build_model`; ``num_classes``
      always comes from ``config.ontology.num_classes``.
    * When ``train_dataset`` is not supplied and the adapter is ``folder``, the
      train/val datasets are built from the generic folder adapter. For other
      adapters the caller must pass their own (e.g. the legacy FLAIR/SkyScapes)
      datasets -- this engine does not reimplement them.
    * Writes resolved config, validation metrics, checkpoint and a run manifest
      into ``run_dir`` (default ``config.output.root / config.project.name``).
    """

    if not isinstance(config, ExperimentConfig):
        raise TrainingError(
            "train() expects a validated ExperimentConfig; call "
            "load_experiment_config() first"
        )

    ontology = config.ontology
    num_classes = config.ontology.num_classes
    ignore_index = ontology.ignore_index
    seed = config.project.seed

    # Resolve datasets.
    if train_dataset is None:
        if config.data.adapter != FOLDER_ADAPTER:
            raise TrainingError(
                f"train() could not build a dataset for adapter "
                f"{config.data.adapter!r}; pass train_dataset explicitly (the "
                "engine only auto-builds 'folder' datasets)"
            )
        train_dataset, val_dataset = build_folder_datasets(
            config, train_split=train_split, val_split=val_split
        )

    # Resolve device and seed every RNG before any model/optimiser construction.
    device = resolve_device(config.training.device)
    _seed_everything(seed)

    # Build the model exclusively through the registry.
    bundle = build_model(config)
    bundle.model.to(device)

    # Data loaders (deterministic shuffle via a seeded generator).
    train_gen = torch.Generator()
    train_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        generator=train_gen,
    )
    val_loader: DataLoader | None = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.training.num_workers,
        )

    # Optimiser + loss (both model-agnostic).
    optimizer = _make_optimizer(
        bundle.model.parameters(),
        name=optimiser,
        learning_rate=config.training.learning_rate,
    )
    criterion = _make_loss(ontology)

    # Training loop.
    train_losses: list[float] = []
    bundle.model.train()
    for _epoch in range(config.training.epochs):
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device).long()
            optimizer.zero_grad()
            logits = bundle.model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

    final_train_loss = train_losses[-1] if train_losses else float("nan")

    # Validation metrics (labeled split only).
    val_report: SegmentationReport | None = None
    if val_loader is not None:
        val_report = evaluate(
            bundle,
            val_dataset,  # type: ignore[arg-type]
            num_classes=num_classes,
            ignore_index=ignore_index,
            device=device,
            batch_size=config.training.batch_size,
        )

    # Run directory + artifacts.
    resolved_dir = Path(run_dir) if run_dir is not None else (
        config.output.root / config.project.name
    )
    resolved_dir.mkdir(parents=True, exist_ok=True)

    val_metrics = _metrics_to_dict(val_report) if val_report is not None else None

    config_path = _write_json(
        resolved_dir / "config.json",
        {**config.as_dict(), "num_classes": num_classes},
    )
    metrics_path = _write_json(
        resolved_dir / "metrics.json",
        {
            "val_metrics": val_metrics,
            "final_train_loss": final_train_loss,
            "epochs": config.training.epochs,
            "num_train_batches": len(train_losses),
            "device": str(device),
            "seed": seed,
        },
    )
    checkpoint_path = save_checkpoint(
        bundle,
        resolved_dir / "model.ckpt",
        seed=seed,
        device=str(device),
        final_train_loss=final_train_loss,
        config=config.as_dict(),
        val_metrics=val_metrics,
    )

    split_paths: dict[str, str] = {}
    if config.data.adapter == FOLDER_ADAPTER:
        split_paths["train"] = str(config.data.root / "images" / train_split)
        if val_dataset is not None:
            split_paths["val"] = str(config.data.root / "images" / val_split)

    manifest = build_run_manifest(
        config=config,
        device=str(device),
        metrics=val_metrics,
        split_paths=split_paths or None,
        extras={
            "model_name": bundle.name,
            "backend": bundle.backend,
            "num_classes": num_classes,
            "in_channels": bundle.in_channels,
            "epochs": config.training.epochs,
            "final_train_loss": final_train_loss,
            "checkpoint": checkpoint_path.as_posix(),
        },
    )
    manifest_path = write_run_manifest(manifest, resolved_dir / "manifest.json")

    return TrainResult(
        run_dir=resolved_dir,
        device=str(device),
        seed=seed,
        model_name=bundle.name,
        backend=bundle.backend,
        num_classes=num_classes,
        epochs=config.training.epochs,
        final_train_loss=final_train_loss,
        train_losses=tuple(train_losses),
        val_metrics=val_metrics,
        config_path=config_path,
        metrics_path=metrics_path,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
    )


# ---------------------------------------------------------------------------
# Public evaluation API (re-score a saved run from its own artifacts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluateResult:
    """Outcome of :func:`evaluate_run` plus the artifact paths it read/updated."""

    run_dir: Path
    split: str
    device: str
    seed: int
    model_name: str
    backend: str
    num_classes: int
    metrics: Mapping[str, Any]
    num_samples: int
    config_path: Path
    checkpoint_path: Path
    metrics_path: Path
    manifest_path: Path


def _build_labeled_dataset(
    config: ExperimentConfig,
    split: str,
) -> FolderTorchDataset:
    """Build one *labeled* folder split as a torch dataset, failing loudly otherwise.

    The adapter is validated (pairing / dimension / label errors) and the split
    must carry masks: a prediction-only split cannot be evaluated against ground
    truth, so it is rejected before any model work happens.
    """

    adapter = FolderAdapter(config.data.root, config.ontology, splits=[split])
    report = adapter.report()
    split_report = report.split(split)
    if not split_report.is_labeled:
        raise EvaluationError(
            f"split {split_report.name!r} has role={split_report.role!r} (no masks); "
            "it cannot be evaluated -- run 'aerial-seg predict' on prediction-only "
            "splits"
        )
    try:
        adapter.validate()
    except FolderAdapterError as error:
        raise EvaluationError(str(error)) from error
    return FolderTorchDataset(adapter, split, config.ontology)


def evaluate_run(
    run_dir: str | Path,
    *,
    split: str = "val",
    device: str | None = None,
    batch_size: int | None = None,
) -> EvaluateResult:
    """Evaluate a saved run directory on one of its labeled splits.

    This is the public ``aerial-seg evaluate --run RUN_DIR`` workflow:

    * the resolved config is recovered from ``RUN_DIR/config.json`` (the exact
      ``as_dict()`` form written by :func:`train`), so the model, ontology and
      data layout always match the artifacts;
    * the model is rebuilt **only** via :func:`build_model` and the saved
      weights restored from ``RUN_DIR/model.ckpt`` -- no concrete ``nn.Module``
      is ever named;
    * the requested split must be a *labeled* folder split (``masks/<split>/``
      present); prediction-only splits are rejected;
    * ``RUN_DIR/metrics.json`` gains an ``evaluation`` block and
      ``RUN_DIR/manifest.json`` records the evaluated split (paths + fingerprint)
      and metrics.

    Raises :class:`EvaluationError` on missing/invalid artifacts, an invalid or
    unresolvable config, an unsupported model, or a prediction-only split.
    """

    resolved_dir = Path(run_dir).expanduser().resolve(strict=False)
    if not resolved_dir.is_dir():
        raise EvaluationError(f"run directory not found: {resolved_dir}")

    config_path = resolved_dir / "config.json"
    checkpoint_path = resolved_dir / "model.ckpt"
    metrics_path = resolved_dir / "metrics.json"
    manifest_path = resolved_dir / "manifest.json"

    if not config_path.is_file():
        raise EvaluationError(f"missing resolved config: {config_path}")
    if not checkpoint_path.is_file():
        raise EvaluationError(f"missing checkpoint: {checkpoint_path}")

    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EvaluationError(f"invalid config.json in {resolved_dir}: {error}") from error

    try:
        config = experiment_config_from_dict(payload, source_path=config_path)
    except ConfigError as error:
        raise EvaluationError(f"cannot reconstruct config from {config_path}: {error}") from error

    if config.data.adapter != FOLDER_ADAPTER:
        raise EvaluationError(
            "evaluate supports the 'folder' adapter only, "
            f"got {config.data.adapter!r}"
        )

    ontology = config.ontology
    num_classes = ontology.num_classes
    ignore_index = ontology.ignore_index
    seed = config.project.seed

    # Build the model exclusively through the registry, then restore weights.
    try:
        bundle = build_model(config)
        restore_checkpoint(bundle, checkpoint_path)
    except ModelError as error:
        raise EvaluationError(f"cannot build model for evaluation: {error}") from error
    except Exception as error:  # noqa: BLE001 - any restore/weight-shape mismatch
        raise EvaluationError(f"cannot restore model from {checkpoint_path}: {error}") from error

    eval_device = (
        torch.device(device)
        if device is not None
        else resolve_device(config.training.device)
    )
    bundle.model.to(eval_device)

    effective_batch = batch_size or config.training.batch_size
    dataset = _build_labeled_dataset(config, split)

    report = evaluate(
        bundle,
        dataset,
        num_classes=num_classes,
        ignore_index=ignore_index,
        device=eval_device,
        batch_size=effective_batch,
    )
    metrics = _metrics_to_dict(report)
    num_samples = len(dataset)

    # Update metrics.json: keep training fields, add/replace the evaluation block.
    existing_metrics: dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(existing_metrics, dict):
                existing_metrics = {}
        except json.JSONDecodeError:
            existing_metrics = {}
    existing_metrics["evaluation"] = {
        "split": split,
        **metrics,
        "num_samples": num_samples,
        "device": str(eval_device),
    }
    _write_json(metrics_path, existing_metrics)

    # Update manifest.json: record the evaluated split + metrics.
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
        except json.JSONDecodeError:
            manifest = {}
    split_paths = {
        "images": str(config.data.root / "images" / split),
        "masks": str(config.data.root / "masks" / split),
    }
    manifest["split"] = {
        "name": split,
        "paths": split_paths,
        "fingerprint": split_fingerprint(split_paths),
    }
    manifest["metrics"] = existing_metrics["evaluation"]
    manifest["extras"] = {
        **(manifest.get("extras") or {}),
        "model_name": bundle.name,
        "backend": bundle.backend,
        "num_classes": num_classes,
        "evaluation": existing_metrics["evaluation"],
    }
    manifest["package"] = manifest.get("package") or {
        "name": "aerial-seg-lab",
        "version": aerial_seg_lab.__version__,
    }
    _write_json(manifest_path, manifest)

    return EvaluateResult(
        run_dir=resolved_dir,
        split=split,
        device=str(eval_device),
        seed=seed,
        model_name=bundle.name,
        backend=bundle.backend,
        num_classes=num_classes,
        metrics=metrics,
        num_samples=num_samples,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        manifest_path=manifest_path,
    )


# ---------------------------------------------------------------------------
# Public prediction API (score one unlabeled image with a saved run)
# ---------------------------------------------------------------------------


class PredictionError(ValueError):
    """Raised when a prediction cannot be produced (bad checkpoint/input/path)."""


@dataclass(frozen=True)
class PredictResult:
    """Outcome of :func:`predict` plus the artifact paths it produced."""

    input_image: Path
    output_dir: Path
    run_dir: Path
    checkpoint_path: Path
    config_path: Path
    model_name: str
    backend: str
    in_channels: int
    num_classes: int
    image_shape: tuple[int, int, int]
    mask_path: Path
    preview_path: Path | None
    summary_path: Path
    device: str


def _decode_prediction_image(path: Path, *, expected_channels: int) -> np.ndarray:
    """Decode one RGB image exactly as the training path does.

    Returns a ``uint8`` HWC array. The decoded channel count must match the
    model's ``in_channels`` -- training always feeds 3-channel RGB, so an
    incompatible model/input is an error, not a silent mis-decode.
    """

    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8)
    except FileNotFoundError as error:
        raise PredictionError(f"input image not found: {path}") from error
    except OSError as error:
        raise PredictionError(f"cannot decode input image {path}: {error}") from error

    if array.ndim != 3 or array.shape[2] != expected_channels:
        decoded = array.shape[2] if array.ndim == 3 else array.ndim
        raise PredictionError(
            f"incompatible input {path}: the image has {decoded} channel(s) but the "
            f"model expects {expected_channels} input channel(s)"
        )
    return array


def predict(
    checkpoint: str | Path,
    input_image: str | Path,
    output_dir: str | Path,
    *,
    device: str | None = None,
) -> PredictResult:
    """Score one unlabeled image with a saved run and write prediction artifacts.

    This is the public ``aerial-seg predict`` workflow:

    * the model is reconstructed **exactly** as the saved run trained it -- the
      resolved config is recovered from the run directory's ``config.json`` via
      :func:`experiment_config_from_dict`, the model is built **only** through
      :func:`build_model`, and the saved weights are restored via
      :func:`restore_checkpoint`. No concrete ``nn.Module`` is ever named.
    * the ontology and checkpoint metadata (``num_classes`` / ``in_channels``)
      come from the run directory, so the label space and the model's I/O
      channels always match the artifacts that produced the checkpoint.
    * the input image must be a single image whose channel count matches the
      model's ``in_channels`` and whose prediction space matches the ontology's
      ``num_classes`` -- otherwise a :class:`PredictionError` is raised.
    * the image is preprocessed **exactly** as training (uint8 -> ``/255`` ->
      HWC->CHW float32), scored once, and the argmax is the *training-ID*
      prediction.
    * the input image is a *prediction* sample: it is never treated as ground
      truth and no metrics are computed against it.

    Artifacts written under ``output_dir``:
    a training-ID mask (``prediction.png``), a colorised preview when the
    ontology supplies colors (``prediction_preview.png``), and a deterministic
    JSON summary (``prediction.json``) with input / output / model / ontology /
    artifact paths.

    Raises :class:`PredictionError` on a missing/invalid checkpoint or config,
    an unsupported model, an undecodable or incompatible input, or an invalid
    path.
    """

    checkpoint_path = Path(checkpoint).expanduser()
    if not checkpoint_path.is_file():
        raise PredictionError(f"checkpoint not found: {checkpoint_path}")

    run_dir = checkpoint_path.parent
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise PredictionError(f"missing resolved config for {run_dir}: {config_path}")

    input_path = Path(input_image).expanduser()
    out_dir = Path(output_dir).expanduser()
    if not input_path.is_file():
        raise PredictionError(f"input image not found: {input_path}")

    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise PredictionError(f"invalid config.json in {run_dir}: {error}") from error

    try:
        config = experiment_config_from_dict(payload, source_path=config_path)
    except ConfigError as error:
        raise PredictionError(
            f"cannot reconstruct config from {config_path}: {error}"
        ) from error

    ontology = config.ontology
    num_classes = ontology.num_classes
    in_channels = config.model.in_channels

    # Build the model exclusively through the registry, then restore weights.
    try:
        bundle = build_model(config)
        restore_checkpoint(bundle, checkpoint_path)
    except ModelError as error:
        raise PredictionError(f"cannot build model for prediction: {error}") from error
    except Exception as error:  # noqa: BLE001 - any restore/weight-shape mismatch
        raise PredictionError(f"cannot restore model from {checkpoint_path}: {error}") from error

    # Decode + validate the input *before* any model work so an incompatible
    # image never reaches the network.
    array = _decode_prediction_image(input_path, expected_channels=in_channels)
    height, width, channels = array.shape

    predict_device = (
        torch.device(device)
        if device is not None
        else resolve_device(config.training.device)
    )
    bundle.model.to(predict_device)
    bundle.model.eval()

    # Preprocess EXACTLY as the training path: uint8 -> /255 -> HWC->CHW float32,
    # then a single-sample batch (1, C, H, W).
    tensor = torch.from_numpy(
        np.ascontiguousarray((array.astype(np.float32) / 255.0).transpose(2, 0, 1))
    )
    batched = tensor.unsqueeze(0).to(predict_device)

    with torch.no_grad():
        logits = bundle.model(batched)

    # Validate the model's output class dimension against the ontology.
    if logits.dim() != 4 or logits.shape[1] != num_classes:
        raise PredictionError(
            f"model output channels {logits.shape[1] if logits.dim() == 4 else 'n/a'} "
            f"do not match the ontology's {num_classes} classes"
        )

    # argmax over the class dim -> (H, W) training-ID prediction.
    prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.int64)
    if prediction.shape != (height, width):
        raise PredictionError(
            f"prediction shape {prediction.shape} does not match the input "
            f"spatial shape {(height, width)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Canonical prediction mask: training-ID space (the model's native output).
    mask_path = out_dir / "prediction.png"
    Image.fromarray(prediction.astype(np.uint8), mode="L").save(mask_path, format="PNG")

    # Colorised preview, only when the ontology supplies per-class colors.
    preview_path: Path | None = None
    train_id_to_color = ontology.train_id_to_color
    if train_id_to_color:
        color_table = np.zeros((num_classes, 3), dtype=np.uint8)
        for train_id, color in train_id_to_color.items():
            color_table[train_id] = color
        preview = color_table[prediction]
        preview_path = out_dir / "prediction_preview.png"
        Image.fromarray(preview, mode="RGB").save(preview_path, format="PNG")

    summary: dict[str, Any] = {
        "status": "ok",
        "input_image": input_path.as_posix(),
        "output_dir": out_dir.as_posix(),
        "run_dir": run_dir.as_posix(),
        "checkpoint": checkpoint_path.as_posix(),
        "config": config_path.as_posix(),
        "model": {
            "name": bundle.name,
            "backend": bundle.backend,
            "in_channels": in_channels,
            "num_classes": num_classes,
        },
        "ontology": {
            "name": ontology.name,
            "num_classes": num_classes,
            "ignore_index": ontology.ignore_index,
            "raw_ids": [item.raw_id for item in ontology.classes],
            "train_ids": [item.train_id for item in ontology.classes],
            "train_to_raw": {str(t): r for t, r in ontology.train_to_raw.items()},
        },
        "mask_id_space": "train",
        "image_shape": [int(height), int(width), int(channels)],
        "prediction_shape": [int(height), int(width)],
        "mask_path": mask_path.as_posix(),
        "preview_path": preview_path.as_posix() if preview_path is not None else None,
        "device": str(predict_device),
    }
    summary_path = _write_json(out_dir / "prediction.json", summary)

    return PredictResult(
        input_image=input_path,
        output_dir=out_dir,
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        model_name=bundle.name,
        backend=bundle.backend,
        in_channels=in_channels,
        num_classes=num_classes,
        image_shape=(int(height), int(width), int(channels)),
        mask_path=mask_path,
        preview_path=preview_path,
        summary_path=summary_path,
        device=str(predict_device),
    )


__all__ = [
    "FolderTorchDataset",
    "PredictResult",
    "PredictionError",
    "SegmentationReport",
    "TrainResult",
    "TrainingError",
    "build_folder_datasets",
    "evaluate",
    "load_checkpoint",
    "predict",
    "restore_checkpoint",
    "resolve_device",
    "save_checkpoint",
    "train",
]
