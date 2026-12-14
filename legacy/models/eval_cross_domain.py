"""
Cross-domain evaluation script (shared-label protocol) for a CVPR-style workshop submission.

In-domain (original label spaces):
  1) FLAIR → FLAIR (12 classes)
  2) DLR   → DLR   (20 classes)

Cross-domain (shared label space):
  3) FLAIR → DLR   (shared)
  4) DLR   → FLAIR (shared)

The shared ontology and the native→shared mappings are the reviewed, versioned
definitions in ``aerial_seg_lab.data`` (see docs/SHARED_ONTOLOGY_PROTOCOL.md).
They are the single source of truth; this script no longer re-declares them.
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Iterable, Optional, Dict, Any, Tuple
from loguru import logger

import numpy as np
import torch
from torch.utils.data import DataLoader

from legacy.preprocessing import  flair_preprocessing, dlr_preprocessing
from legacy.utilities.config_loader import load_config
from legacy.models.evaluation import evaluate
from apps.visualisation_app.universal_infer import load_model
from legacy.datasets.flair_dataset import FlairDataset
from legacy.datasets.satellite_data import SatelliteDataset
from transformers import PreTrainedModel
from apps.visualisation_app.universal_infer import load_model, get_processor

# Ensure the in-repo `aerial_seg_lab` package (under src/) is importable when this
# script is run directly (not installed via pip), independent of the CWD.
import os as _os
import sys as _sys
_PROJECT_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../.."))
_SRC_DIR = _os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

from aerial_seg_lab.data.mappings import (
    FLAIR_12_TO_SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
)
from aerial_seg_lab.data.ontologies import SHARED_AERIAL_3
from aerial_seg_lab.manifest import (
    build_run_manifest,
    experiment_config_from_legacy,
    write_run_manifest,
)

# =========================
# Constants (sourced from the versioned shared ontology)
# =========================
IGNORE_INDEX = 255
SHARED = SHARED_AERIAL_3
FLAIR_SHARED = FLAIR_12_TO_SHARED_AERIAL_3
DLR_SHARED = SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3
NUM_SHARED_CLASSES = SHARED.num_classes




#---------------------------
# Helpers
#---------------------------
def infer_smp_encoder_from_cktp(path):
    p = path.lower()
    if "resnet101" in p:
        return "resnet101"
    if "resnet50" in p:
        return "resnet50"

    raise ValueError(f"Cannot infer SMP encoder from checkpoint: {path}")


def infer_mask2former_backbone_from_ckpt(ckpt_path: str) -> str:
    p = ckpt_path.lower()

    if "m2mlarge" in p or "swin-large" in p or "swin_l" in p:
        return "facebook/mask2former-swin-large-ade-semantic"

    if "swin_akd20k" in p or "swin-small" in p or "swin_s" in p:
        return "facebook/mask2former-swin-small-ade-semantic"

    raise ValueError(f"Cannot infer Mask2Former backbone from checkpoint: {ckpt_path}")

def infer_num_classes_from_ckpt(path: str) -> int:
    p = path.lower()
    if "dlr" in p:
        return 20
    if "flair" in p:
        return 12

    raise ValueError(f"Cannot infer num_classes from checkpoint: {path}")




def is_hf_checkpoint(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    return any(
        os.path.isfile(os.path.join(path, f))
        for f in ["pytorch_model.bin", "model.safetensors"]
    )



def load_weights_into_model(
    *,
    model_name: str,
    ckpt_path: str,
    cfg,
    device: torch.device,
):
    model_key = model_name.lower()

    logger.info(f"Evaluating model: {model_key}")
    logger.info(f"Using checkpoint: {ckpt_path}")

    # Mask2Former (HF)
    if model_key == "mask2former":
        num_classes = infer_num_classes_from_ckpt(ckpt_path)

        bundle = load_model(
            model_name="mask2former",
            num_classes=num_classes,
            ckpt_path=ckpt_path,
            device=device,
        )

        proc = get_processor(bundle)
        return bundle.model, proc

    # SMP models (UNet, DeepLabV3+, etc.)

    encoder = infer_smp_encoder_from_cktp(ckpt_path)
    num_classes = infer_num_classes_from_ckpt(ckpt_path)

    bundle = load_model(
        model_name=model_key,
        num_classes=num_classes,
        in_channels=cfg.model.smp.in_channels,
        encoder_name=encoder,
        ckpt_path=None,
        device=device,
    )

    state = torch.load(ckpt_path, map_location=device)
    bundle.model.load_state_dict(state)
    bundle.model.to(device)

    return bundle.model, None



def collapse_logits_to_shared(
    logits: torch.Tensor,            # [B, C, H, W]
    mapping: "SharedLabelMapping",
) -> torch.Tensor:
    """
    Collapse original-class (train-space) logits into shared-class logits using
    log-sum-exp so that probability mass is preserved per shared class. The
    mapping (native -> shared train IDs) comes from the versioned shared
    ontology, never from a local literal.
    """
    B, C, H, W = logits.shape
    num_shared = mapping.target.num_classes
    shared_logits = torch.full(
        (B, num_shared, H, W),
        fill_value=-1e9,
        device=logits.device,
        dtype=logits.dtype,
    )

    for orig_cls, shared_cls in mapping.train_to_shared.items():
        shared_logits[:, shared_cls] = torch.logaddexp(
            shared_logits[:, shared_cls],
            logits[:, orig_cls],
        )

    return shared_logits



# =========================
# Safety checks
# =========================
def _to_numpy_mask(mask) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        return mask.detach().cpu().numpy()
    return np.asarray(mask)

def assert_mask_labels(mask: np.ndarray, valid_labels: Iterable[int], *, ignore_index: int, name: str) -> None:
    uniq = np.unique(mask)
    allowed = set(map(int, valid_labels)) | {int(ignore_index)}
    invalid = set(map(int, uniq.tolist())) - allowed
    if invalid:
        raise ValueError(
            f"[LABEL ERROR] {name}: invalid labels {sorted(invalid)}. "
            f"Allowed: {sorted(allowed)}. "
            f"Unique in mask: {sorted(map(int, uniq.tolist()))[:30]}{'...' if uniq.size > 30 else ''}"
        )

def assert_dataset_labels(dataset, valid_labels: Iterable[int], *, ignore_index: int, name: str, max_samples: int = 25) -> None:
    n = min(len(dataset), max_samples)
    if n <= 0:
        raise ValueError(f"[DATA ERROR] {name}: dataset length is 0.")
    for i in range(n):
        sample = dataset[i]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise ValueError(f"[DATA ERROR] {name}[{i}] expected (image, mask) tuple, got {type(sample)} with len={len(sample) if hasattr(sample,'__len__') else 'NA'}")
        _, mask = sample[0], sample[1]
        mask_np = _to_numpy_mask(mask)
        assert_mask_labels(mask_np, valid_labels, ignore_index=ignore_index, name=f"{name}[{i}]")

def assert_checkpoint_exists(path: str) -> None:
    if not path:
        raise ValueError("[CKPT ERROR] Empty checkpoint path.")
    if not (os.path.isfile(path) or os.path.isdir(path)):
        raise FileNotFoundError(f"[CKPT ERROR] Checkpoint not found: {path}")

def require_labeled_split(dataset, *, name: str = "") -> None:
    """Enforce the labeled-versus-prediction split contract at an evaluation entry point.

    A prediction-only split (images without masks) is reserved for inference and must
    never be used for evaluation. Delegates to the canonical
    ``SatelliteDataset.require_labels()`` contract when present; for lightweight
    stand-ins (e.g. test fakes) that lack the method, falls back to the same
    invariant (``masks is None``) so the guard is robust to either.
    """
    require = getattr(dataset, "require_labels", None)
    if callable(require):
        require()
        return
    if getattr(dataset, "masks", "ABSENT") is None:
        raise ValueError(
            f"[SPLIT CONTRACT ERROR] {name or type(dataset).__name__}: split is "
            f"prediction-only (no masks); it cannot be used for evaluation. "
            f"Use a labeled split or the prediction workflow."
        )

def assert_eval_batch_shapes(model, dataloader: DataLoader, device: torch.device, processor=None, name: str = "") -> None:
    """
    Runs a *single batch* through the same inference path as evaluate() would,
    and asserts that:
      - preds shape == masks shape
      - preds dtype == long
      - output labels are within expected range (or ignore)
    """


    def is_hf_model(model) -> bool:
        return isinstance(model, PreTrainedModel)

    model.eval()
    batch = next(iter(dataloader))
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError(f"[DATA ERROR] {name}: dataloader batch must yield (images, masks).")

    images, masks = batch[0].to(device), batch[1].to(device)
    with torch.no_grad():

        if is_hf_model(model):
            out = model(pixel_values=images)
            # optional sanity: ensure output has expected fields
            if not hasattr(out, "masks_queries_logits"):
                raise ValueError(f"[MODEL ERROR] {name}: unexpected HF output fields: {out}")
            preds = torch.zeros_like(masks).long()
        else:
            out = model(images)
            if not isinstance(out, torch.Tensor) or out.ndim != 4:
                raise ValueError(
                    f"[MODEL ERROR] {name}: expected logits tensor [B,C,H,W], "
                    f"got {type(out)} shape={getattr(out, 'shape', None)}"
                )
            if out.shape[-2:] != masks.shape[-2:]:
                out = torch.nn.functional.interpolate(
                    out, size=masks.shape[-2:], mode="bilinear", align_corners=False
                )
            preds = torch.argmax(out, dim=1).long()

    if preds.shape != masks.shape:
        raise ValueError(f"[SHAPE ERROR] {name}: preds shape {tuple(preds.shape)} != masks shape {tuple(masks.shape)}")
    if preds.dtype != torch.long:
        raise ValueError(f"[DTYPE ERROR] {name}: preds dtype must be torch.long, got {preds.dtype}")


# =========================
# Shared relabeling
# =========================
def relabel_dlr_to_shared(mask: np.ndarray) -> np.ndarray:
    return DLR_SHARED.remap_raw_mask(mask)

def relabel_flair_to_shared(mask: np.ndarray) -> np.ndarray:
    return FLAIR_SHARED.remap_raw_mask(mask)


def shared_coverage(native_dataset, mapping) -> float:
    """Fraction of valid native val pixels retained by a shared-ontology mapping.

    ``native_dataset`` yields masks already in the model's *native train* space
    (raw -> train is applied exactly once during preprocessing), so the only
    conversion needed here is train -> shared via ``mapping.remap_train_mask``.
    Applying a second raw-ID conversion would collapse legitimate classes to
    ignore and under-report coverage. The result is pixel-weighted across the
    whole split (retained pixels / valid pixels), with ignored ground truth
    excluded from the denominator. It is the quantity that must be disclosed
    alongside any cross-domain mIoU.
    """

    retained = 0
    total_valid = 0
    for i in range(len(native_dataset)):
        sample = native_dataset[i]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            continue
        train_mask = _to_numpy_mask(sample[1])
        valid_mask = train_mask != mapping.source.ignore_index
        shared = mapping.remap_train_mask(train_mask)
        retained += int(((shared != mapping.target.ignore_index) & valid_mask).sum())
        total_valid += int(valid_mask.sum())
    return retained / total_valid if total_valid else 0.0


# =========================
# Run manifest (Bug 5)
# =========================
def save_run_manifest(
    *,
    cfg,
    device,
    results: Dict[str, Any],
    manifest_path: Optional[str],
    model_name: str = "unet",
    checkpoint_paths: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Write manifest.json alongside saved metrics.

    Records the resolved legacy configuration, git commit/dirty state, device,
    seed, the shared-ontology mapping versions, the val split, the actual saved
    metrics, and the explicit unmapped-prediction/lost-pixel policy. Returns the
    manifest path, or None when ``manifest_path`` is falsy.
    """
    if not manifest_path:
        return None

    split_paths: Dict[str, str] = {}
    for key, value in (
        ("flair_val", getattr(getattr(cfg.data, "flair", None), "val_csv", None)),
        ("flair_train", getattr(getattr(cfg.data, "flair", None), "train_csv", None)),
        ("skyscapes_val", f"{getattr(getattr(cfg.data, 'dlr', None), 'root_dir', None)}/SS_Dense/val"),
    ):
        if value:
            split_paths[key] = str(value)

    manifest = build_run_manifest(
        config=experiment_config_from_legacy(cfg, model_name=model_name),
        device=str(device),
        metrics=results,
        shared_mapping=FLAIR_SHARED,
        repository_root=Path(_PROJECT_ROOT),
        split_paths=split_paths,
        extras={
            "entrypoint": "models.eval_cross_domain.run_all_evaluations",
            "checkpoints": checkpoint_paths,
            "unmapped_prediction_policy": (
                "unmapped predictions on valid ground-truth pixels are retained as lost "
                "pixels: counted as false negatives for their true shared class and as "
                "zero false positives for any other class (never dropped, never fed to "
                "the shared-class metrics)"
            ),
            "prediction_policies": {key: value.get("prediction_policy") for key, value in results.items() if isinstance(value, dict)},
            "shared_coverages": {key: value.get("shared_coverage") for key, value in results.items() if isinstance(value, dict) and value.get("shared_coverage") is not None},
        },
    )
    out = write_run_manifest(manifest, manifest_path)
    logger.info(f"Run manifest written to {out}")
    return str(out)


# =========================
# Main
# =========================
def run_all_evaluations(
    *,
    model_name: str,
    ckpts: Dict[str, Dict[str, str]],
    cfg,
    device: torch.device,
    eval_batch_size: int = 4,
    num_workers: int = 4,
    pin_memory: bool = True,
    save_json_path: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    # ---- Checkpoints exist
    assert model_name in ckpts["FLAIR"], f"[CKPT ERROR] Missing {model_name} under CKPTS['FLAIR']"
    assert model_name in ckpts["DLR"],   f"[CKPT ERROR] Missing {model_name} under CKPTS['DLR']"
    assert_checkpoint_exists(ckpts["FLAIR"][model_name])
    assert_checkpoint_exists(ckpts["DLR"][model_name])

    _, flair_val, _ = flair_preprocessing.prepare_datasets_from_csvs(
        train_csv_path=cfg.data.flair.train_csv,
        val_csv_path=cfg.data.flair.val_csv,
        base_dir=cfg.data.flair.base_dir,
    )
    _, dlr_val, _ = dlr_preprocessing.load_data_dlr(
        base_dir=cfg.data.dlr.root_dir,
        dataset_type="SS_Dense",
        model_name=model_name,
    )

    # Split contract: both in-domain val splits must be labeled (prediction-only
    # splits are reserved for inference and must be rejected before any inference).
    require_labeled_split(flair_val, name="FLAIR val (in-domain)")
    require_labeled_split(dlr_val, name="DLR val (in-domain)")

    assert_dataset_labels(flair_val, valid_labels=range(12), ignore_index=IGNORE_INDEX, name="FLAIR val (in-domain)")
    assert_dataset_labels(dlr_val,   valid_labels=range(20), ignore_index=IGNORE_INDEX, name="DLR val (in-domain)")


    flair_loader = DataLoader(flair_val, batch_size=eval_batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)
    dlr_loader   = DataLoader(dlr_val,   batch_size=eval_batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)


    def _extract_pairs(ds) -> Tuple[list, list]:
        if hasattr(ds, "images") and hasattr(ds, "masks"):
            return list(ds.images), list(ds.masks)
        # fallback: slow, but safe
        imgs, masks = [], []
        for i in range(len(ds)):
            img, mask = ds[i]
            imgs.append(img)
            masks.append(mask)
        return imgs, masks

    flair_imgs, flair_masks = _extract_pairs(flair_val)
    dlr_imgs, dlr_masks     = _extract_pairs(dlr_val)

    flair_shared = FlairDataset(
        flair_imgs, flair_masks,
        transform=None,
        relabel_fn=relabel_flair_to_shared,
        allowed_labels=tuple(range(NUM_SHARED_CLASSES)),
        is_hf_model=True,
    )
    dlr_shared = SatelliteDataset(
        dlr_imgs, dlr_masks,
        transform=None,
        relabel_fn=relabel_dlr_to_shared,
        is_hf_model=True,
    )

    # Split contract for the shared-ontology splits as well (they are also used for
    # evaluation and must be labeled, not prediction-only).
    require_labeled_split(flair_shared, name="FLAIR val (shared)")
    require_labeled_split(dlr_shared, name="DLR val (shared)")

    assert_dataset_labels(flair_shared, valid_labels=range(NUM_SHARED_CLASSES), ignore_index=IGNORE_INDEX, name="FLAIR val (shared)")
    assert_dataset_labels(dlr_shared,   valid_labels=range(NUM_SHARED_CLASSES), ignore_index=IGNORE_INDEX, name="DLR val (shared)")

    # Retained-pixel coverage of each native val split under the shared ontology.
    # Cross-domain mIoU must never be compared without disclosing these numbers.
    logger.info(
        f"Shared-ontology coverage: FLAIR val = "
        f"{shared_coverage(flair_val, FLAIR_SHARED):.4f}; "
        f"DLR val = {shared_coverage(dlr_val, DLR_SHARED):.4f}"
    )

    flair_shared_loader = DataLoader(flair_shared, batch_size=eval_batch_size, shuffle=False,
                                     num_workers=num_workers, pin_memory=pin_memory)
    dlr_shared_loader   = DataLoader(dlr_shared,   batch_size=eval_batch_size, shuffle=False,
                                     num_workers=num_workers, pin_memory=pin_memory)


    results: Dict[str, Dict[str, float]] = {}

    # ---- (A) FLAIR-trained weights
    model, proc = load_weights_into_model(
        model_name=model_name,
        ckpt_path=ckpts["FLAIR"][model_name],
        cfg=cfg,
        device=device,
    )



    results["FLAIR→FLAIR"] = evaluate(
        model=model,
        dataloader=flair_loader,
        device=device,
        num_classes=12,
        ignore_index=IGNORE_INDEX,
        processor=proc,
        log_prefix="FLAIR→FLAIR",
    )

    # Cross-domain: collapse the FLAIR-native logits into the shared ontology and
    # compare against the DLR val split relabeled into the same shared ontology.
    # Predictions and targets now share one label space (no cross-ontology IoU).
    results["FLAIR→DLR"] = evaluate(
        model=model,
        dataloader=dlr_shared_loader,
        device=device,
        num_classes=NUM_SHARED_CLASSES,
        ignore_index=IGNORE_INDEX,
        processor=proc,
        collapse_fn=lambda logits: collapse_logits_to_shared(logits, FLAIR_SHARED),
        mapping=FLAIR_SHARED,
        log_prefix="FLAIR→DLR",
    )
    # Disclose the retained-pixel coverage of the *target* (DLR) split under the
    # shared ontology; cross-domain mIoU must never be read without this number.
    results["FLAIR→DLR"]["shared_coverage"] = shared_coverage(dlr_val, DLR_SHARED)

    # ---- (B) DLR-trained weights
    model, proc = load_weights_into_model(
        model_name=model_name,
        ckpt_path=ckpts["DLR"][model_name],
        cfg=cfg,
        device=device,
    )

    results["DLR→DLR"] = evaluate(
        model=model,
        dataloader=dlr_loader,
        device=device,
        num_classes=20,
        ignore_index=IGNORE_INDEX,
        processor=proc,
        log_prefix="DLR→DLR",
    )

    # Cross-domain: collapse the DLR-native logits into the shared ontology and
    # compare against the FLAIR val split relabeled into the same shared ontology.
    results["DLR→FLAIR"] = evaluate(
        model=model,
        dataloader=flair_shared_loader,
        device=device,
        num_classes=NUM_SHARED_CLASSES,
        ignore_index=IGNORE_INDEX,
        processor=proc,
        collapse_fn=lambda logits: collapse_logits_to_shared(logits, DLR_SHARED),
        mapping=DLR_SHARED,
        log_prefix="DLR→FLAIR",
    )
    # Disclose the retained-pixel coverage of the *target* (FLAIR) split under
    # the shared ontology; cross-domain mIoU must never be read without this.
    results["DLR→FLAIR"]["shared_coverage"] = shared_coverage(flair_val, FLAIR_SHARED)

    # ---- Save metrics (optional)
    if save_json_path:
        os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
        with open(save_json_path, "w") as f:
            json.dump(results, f, indent=2)

    # ---- Bug 5: whenever metrics are saved, the run manifest is saved beside them.
    if save_json_path or manifest_path:
        if not manifest_path:
            manifest_path = os.path.join(os.path.dirname(save_json_path) or ".", "manifest.json")
        save_run_manifest(
            cfg=cfg,
            device=device,
            results=results,
            manifest_path=manifest_path,
            model_name=model_name,
            checkpoint_paths={
                "FLAIR": ckpts["FLAIR"][model_name],
                "DLR": ckpts["DLR"][model_name],
            },
        )

    return results


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    CKPTS = {
        "DLR": {
            "mask2former": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/segmentation/checkpoints/dlr/Mask2Former/enc-m2mlarge_w-ade/Mask2Former_dlr_2025-11-18_17-46-02_hf",
            "unet": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/segmentation/checkpoints/dlr/Unet/enc-resnet101_w-imagenet/Unet_dlr_2026-02-12_12-06-00.pth", #"/home/ryqc/projects/segmentation_experiments/experiments_bachelor/segmentation/checkpoints/dlr/Unet/enc-resnet101_w-imagenet/Unet_dlr_2025-11-24_18-52-55.pth",
        },
        "FLAIR": {
            "mask2former": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/checkpoints/flair/mask2former/enc-Swin_AKD20k_w-70_12_flair/mask2former_flair_2025-09-02_14-10-47_hf",
            "unet": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/checkpoints/flair/UNet/enc-resnet50_w-imagenet/UNet_flair_2025-09-06_01-35-44.pth",
        },
    }

    model_name = cfg.model.name.lower().strip()
    if model_name not in CKPTS["DLR"] or model_name not in CKPTS["FLAIR"]:
        raise logger.error(f"[CONFIG ERROR] cfg.model.name='{cfg.model.name}' must be one of: {sorted(CKPTS['DLR'].keys())}")

    # Evaluation-only knobs (independent of training config)
    eval_bs = getattr(cfg, "eval", {}).get("batch_size", 4) if hasattr(cfg, "eval") else 4
    num_workers = cfg.training.num_workers if hasattr(cfg, "training") else 4
    pin_memory = bool(getattr(cfg.training, "pin_memory", True)) if hasattr(cfg, "training") else True

    results = run_all_evaluations(
        model_name=model_name,
        ckpts=CKPTS,
        cfg=cfg,
        device=device,
        eval_batch_size=eval_bs,
        num_workers=num_workers,
        pin_memory=pin_memory,
        save_json_path="outputs/cross_domain_metrics.json",  # e.g.
    )

    logger.info("\n=== FINAL SUMMARY ===")
    for k, v in results.items():
        logger.info(f"{k:18s}  mIoU={v['mIoU_macro']:.4f}  BF1={v['BoundaryF1']:.4f}")
