#!/usr/bin/env python3
"""
Representation Stability under Domain Shift (CVPR Workshop-ready)

What it runs (per checkpoint):
  1) In-domain evaluation (native label space)
  2) Cross-domain evaluation (native label space)  [optional / informative only]
  3) Cross-domain evaluation (shared-label ontology protocol)  [recommended]
  4) Layer-wise representation stability via Linear CKA (label-agnostic)

Studies:
  A) FLAIR-trained:  UNet_FL, Mask2Former_FL  on (FLAIR source, DLR target)
  B) DLR-trained:    UNet_DLR, Mask2Former_DLR on (DLR source, FLAIR target)

Outputs (JSON):
  outputs/metrics.json        (all eval metrics)
  outputs/cka.json            (layer-wise CKA + mean CKA)
  outputs/run_summary.json    (single combined file)

Notes:
  - CKA is computed on *features only*, independent of label spaces.
  - Shared-label evaluation is the correct way to report cross-domain mIoU for the paper.
  - Mask2Former feature hooks require correct layer names; this script includes a "print layers" utility.

You can run:
  python run_domain_shift_cka.py --print-layers mask2former --domain FLAIR
  python run_domain_shift_cka.py --run-all
"""

from __future__ import annotations

import os
import json
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from loguru import logger

# -----------------------------
# Reproducibility
# -----------------------------
def seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------------
# Constants
# -----------------------------
IGNORE_INDEX = 255

# Single source of truth for the shared ontology and native->shared mappings is
# the reviewed, versioned definition in aerial_seg_lab.data (see
# docs/SHARED_ONTOLOGY_PROTOCOL.md). These thin relabelers delegate to it so the
# CKA study never re-declares its own label correspondence.
import os as _os
import sys as _sys
_PROJECT_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../.."))
_SRC_DIR = _os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

from aerial_seg_lab.data.ontologies import SHARED_AERIAL_3
from aerial_seg_lab.data.mappings import (
    FLAIR_12_TO_SHARED_AERIAL_3 as _FLAIR_SHARED,
    SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3 as _DLR_SHARED,
)
from aerial_seg_lab.manifest import (
    build_run_manifest,
    experiment_config_from_legacy,
    write_run_manifest,
)

SHARED = SHARED_AERIAL_3
NUM_SHARED_CLASSES = SHARED.num_classes


def _mapping_for(domain: str):
    return _FLAIR_SHARED if domain.upper() == "FLAIR" else _DLR_SHARED


def relabel_dlr_to_shared(mask: np.ndarray) -> np.ndarray:
    """Map raw DLR masks (files) into the shared ontology (target datasets)."""
    return _DLR_SHARED.remap_raw_mask(mask)


def relabel_flair_to_shared(mask: np.ndarray) -> np.ndarray:
    """Map raw FLAIR masks (files) into the shared ontology (target datasets)."""
    return _FLAIR_SHARED.remap_raw_mask(mask)


def train_pred_to_shared(domain: str, pred_native: np.ndarray) -> np.ndarray:
    """Map a model's native train-ID predictions into the shared ontology."""
    return _mapping_for(domain).remap_train_mask(pred_native)


# -----------------------------
# Utils: label sanity
# -----------------------------
def _to_numpy_mask(mask) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        return mask.detach().cpu().numpy()
    return np.asarray(mask)

def assert_mask_labels(mask: np.ndarray, valid_labels: range, ignore_index: int, name: str) -> None:
    uniq = np.unique(mask)
    allowed = set(map(int, valid_labels)) | {int(ignore_index)}
    invalid = set(map(int, uniq.tolist())) - allowed
    if invalid:
        raise ValueError(
            f"[LABEL ERROR] {name}: invalid labels {sorted(invalid)}. "
            f"Allowed: {sorted(allowed)}. Unique: {sorted(map(int, uniq.tolist()))[:30]}"
        )

def assert_dataset_labels(dataset, valid_labels: range, ignore_index: int, name: str, max_samples: int = 25) -> None:
    n = min(len(dataset), max_samples)
    if n <= 0:
        raise ValueError(f"[DATA ERROR] {name}: dataset length is 0.")
    for i in range(n):
        sample = dataset[i]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise ValueError(f"[DATA ERROR] {name}[{i}] expected (image, mask) tuple.")
        _, mask = sample[0], sample[1]
        mask_np = _to_numpy_mask(mask)
        assert_mask_labels(mask_np, valid_labels, ignore_index=ignore_index, name=f"{name}[{i}]")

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


# -----------------------------
# Model loading (your existing infra)
# -----------------------------
def load_any_model(
    model_name: str,
    ckpt_path: str,
    num_classes: int,
    device: torch.device,
    cfg=None,
):
    """
    Uses your universal loader.
    Returns: (model, processor_or_None, is_hf)
    """
    from apps.visualisation_app.universal_infer import load_model, get_processor

    bundle = load_model(
        model_name=model_name,
        num_classes=num_classes,
        ckpt_path=ckpt_path,
        device=device,
        # for SMP models, your load_model likely infers encoder from ckpt naming;
        # if not, you can extend here using cfg
    )
    model = bundle.model.to(device)

    # HF models should have processor
    proc = None
    try:
        proc = get_processor(bundle)
    except Exception:
        proc = None

    # heuristic: HF PreTrainedModel usually has "config" attribute
    is_hf = hasattr(model, "config") and not isinstance(model, torch.nn.Module)  # not reliable
    # better heuristic: your codebase likely uses HF for mask2former only
    if model_name.lower() == "mask2former":
        is_hf = True

    return model, proc, is_hf


# -----------------------------
# Evaluation wrappers
# -----------------------------
def evaluate_native(
    model,
    dataloader: DataLoader,
    num_classes: int,
    device: torch.device,
    processor=None,
    log_prefix: str = "",
) -> Dict[str, float]:
    """
    Calls your models.evaluation.evaluate.
    Must support both SMP and HF models as your evaluate() does.
    """
    from legacy.models.evaluation import evaluate
    metrics = evaluate(
        model=model,
        dataloader=dataloader,
        device=device,
        num_classes=num_classes,
        ignore_index=IGNORE_INDEX,
        processor=processor,
        log_prefix=log_prefix,
    )
    return metrics


def compute_iou_from_cm(
    cm: np.ndarray,
    lost_by_class: Optional[np.ndarray] = None,
) -> Tuple[float, List[float]]:
    """Compute macro mIoU and per-class IoU from a shared confusion matrix.

    ``cm[true, pred]`` counts *mapped* predictions only. ``lost_by_class[c]``
    counts retained-GT pixels of class c whose prediction was unmapped (a false
    negative for class c). Lost pixels enter only class c's denominator (as
    false negatives) and add zero false positives to any other class, so they
    drive the true class's IoU to zero without distorting the others.
    """
    cm = np.asarray(cm)
    if lost_by_class is None:
        lost = np.zeros(cm.shape[0], dtype=np.int64)
    else:
        lost = np.asarray(lost_by_class).astype(np.int64)
    ious = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp + lost[k]
        denom = tp + fp + fn
        iou = (tp / denom) if denom > 0 else np.nan
        ious.append(iou)
    miou = float(np.nanmean(ious))
    return miou, [float(x) if not np.isnan(x) else float("nan") for x in ious]


def run_shared_eval(
        *,
        model,
        dataloader_shared: DataLoader,
        num_shared_classes: int,
        device: torch.device,
        source_domain: str,
        log_prefix: str = "",
) -> Dict[str, Any]:
    model.eval()
    cm = torch.zeros((num_shared_classes, num_shared_classes), dtype=torch.int64)
    # Unmapped predictions (native classes with no shared entry) are retained-GT
    # pixels that the model got wrong: a false negative for their true class, and
    # zero false positives for any other shared class. They are tracked separately
    # so they never overflow the num_shared_classes x num_shared_classes matrix.
    lost = torch.zeros(num_shared_classes, dtype=torch.int64)

    # Predictions are in the model's native train-space (0..11 or 0..19);
    # train_pred_to_shared(source_domain, ...) maps them into the shared ontology.

    with torch.no_grad():
        for x, gt_shared in dataloader_shared:
            x = x.to(device)
            gt_shared = gt_shared.to(device).long()

            # 1. Get native predictions (0..11 or 0..19)
            # This works for both SMP (UNet) and HF (Mask2Former)
            outputs = model(x)
            if hasattr(outputs, "logits"):  # HF style
                # Upsample logits to match GT size before argmax
                logits = F.interpolate(outputs.logits, size=gt_shared.shape[-2:], mode="bilinear", align_corners=False)
                pred_native = torch.argmax(logits, dim=1)
            else:  # SMP style
                logits = F.interpolate(outputs, size=gt_shared.shape[-2:], mode="bilinear", align_corners=False)
                pred_native = torch.argmax(logits, dim=1)

            # 2. Map native (train-space) prediction into the shared ontology.
            #    Mapped classes -> 0..num_shared-1; unmapped classes -> 255.
            pred_native_np = pred_native.cpu().numpy()
            pred_shared = torch.from_numpy(train_pred_to_shared(source_domain, pred_native_np)).to(device)

            # 3. Update counts. Only *mapped* predictions enter the confusion
            #    matrix; unmapped ones (== ignore_index) are tallied per true
            #    class so repeated pixels count correctly and the reshape is safe.
            valid = gt_shared != IGNORE_INDEX
            mapped = valid & (pred_shared != IGNORE_INDEX)
            k = num_shared_classes * gt_shared[mapped] + pred_shared[mapped]
            cm += torch.bincount(k, minlength=num_shared_classes ** 2).reshape(num_shared_classes,
                                                                               num_shared_classes).cpu()
            lost += torch.bincount(gt_shared[valid & ~mapped], minlength=num_shared_classes).cpu()

    miou, per_class = compute_iou_from_cm(cm.numpy(), lost.numpy())
    return {
        "mIoU_macro": miou,
        "per_class_iou": per_class,
        "lost_pixels_by_class": lost.tolist(),
    }

# -----------------------------
# CKA
# -----------------------------
def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    X, Y: [N, D] (same N)
    returns scalar in [0,1] typically
    """
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)

    hsic = torch.norm(X.T @ Y, p="fro") ** 2
    normx = torch.norm(X.T @ X, p="fro")
    normy = torch.norm(Y.T @ Y, p="fro")

    denom = (normx * normy).clamp_min(1e-12)
    return float((hsic / denom).item())


def resolve_layer(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    modules = dict(model.named_modules())
    if layer_name not in modules:
        # help the user debug quickly
        close = [k for k in modules.keys() if layer_name in k][:20]
        hint = f"Closest matches: {close}" if close else "No close matches."
        raise KeyError(f"Layer '{layer_name}' not found in model.named_modules(). {hint}")
    return modules[layer_name]


def register_hook(model: torch.nn.Module, layer_name: str, storage: list) -> torch.utils.hooks.RemovableHandle:
    layer = resolve_layer(model, layer_name)

    def hook(_module, _inp, out):
        # out can be tuple or tensor
        if isinstance(out, (tuple, list)):
            out = out[0]
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"Hook output for layer '{layer_name}' is not a Tensor: {type(out)}")
        storage.append(out.detach().cpu())

    return layer.register_forward_hook(hook)


def extract_layer_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    layer_name: str,
    max_batches: int,
    pool: str = "gap",  # "gap" or "flatten"
) -> torch.Tensor:
    feats: List[torch.Tensor] = []
    handle = register_hook(model, layer_name, feats)

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            x = batch[0].to(device)
            _ = model(x)

    handle.remove()

    if not feats:
        raise RuntimeError(f"No features captured for layer '{layer_name}'. Hook may be wrong or forward not executed.")

    feat = torch.cat(feats, dim=0)  # [B,C,H,W] or [B,L,D] depending on model
    if feat.ndim == 4:
        # [B,C,H,W] -> [N,C] (N=B) after pooling
        if pool == "gap":
            feat = feat.flatten(2).mean(-1)
        elif pool == "flatten":
            feat = feat.flatten(1)  # huge; use only for small features
        else:
            raise ValueError(f"Unknown pool='{pool}'")
    elif feat.ndim == 3:
        # e.g. [B, Tokens, D] -> pool tokens -> [B,D]
        feat = feat.mean(dim=1)
    else:
        raise ValueError(f"Unexpected feature shape from layer '{layer_name}': {tuple(feat.shape)}")

    return feat


def compute_layerwise_cka(
    model: torch.nn.Module,
    source_loader: DataLoader,
    target_loader: DataLoader,
    device: torch.device,
    layer_names: List[str],
    max_batches: int,
    pool: str = "gap",
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"layers": [], "cka_mean": None}

    # extract once per layer from both domains
    ckas: List[float] = []
    for idx, layer in enumerate(layer_names):
        logger.info(f"[CKA] Layer {idx+1}/{len(layer_names)}: {layer}")

        X = extract_layer_features(model, source_loader, device, layer, max_batches=max_batches, pool=pool)
        Y = extract_layer_features(model, target_loader, device, layer, max_batches=max_batches, pool=pool)

        # enforce same N
        n = min(X.shape[0], Y.shape[0])
        X = X[:n]
        Y = Y[:n]

        cka = linear_cka(X, Y)
        ckas.append(cka)
        out["layers"].append({"layer": layer, "depth": idx, "cka": cka, "n": int(n), "d": int(X.shape[1])})

    out["cka_mean"] = float(np.mean(ckas)) if ckas else float("nan")
    return out


# -----------------------------
# Dataset wrappers for shared-label loaders
# -----------------------------
def _extract_pairs(ds) -> Tuple[List[Any], List[Any]]:
    if hasattr(ds, "images") and hasattr(ds, "masks"):
        return list(ds.images), list(ds.masks)
    imgs, masks = [], []
    for i in range(len(ds)):
        img, mask = ds[i]
        imgs.append(img)
        masks.append(mask)
    return imgs, masks


def make_shared_dataset_from_flair(flair_val, *, is_hf_model: bool):
    from legacy.datasets.flair_dataset import FlairDataset
    imgs, masks = _extract_pairs(flair_val)
    return FlairDataset(
        imgs, masks,
        transform=None,
        relabel_fn=relabel_flair_to_shared,
        allowed_labels=tuple(range(NUM_SHARED_CLASSES)),
        is_hf_model=is_hf_model,
    )

def make_shared_dataset_from_dlr(dlr_val, *, is_hf_model: bool):
    from legacy.datasets.satellite_data import SatelliteDataset
    imgs, masks = _extract_pairs(dlr_val)
    return SatelliteDataset(
        imgs, masks,
        transform=None,
        relabel_fn=relabel_dlr_to_shared,
        is_hf_model=is_hf_model,
    )


# -----------------------------
# Main Study Runner
# -----------------------------
@dataclass
class StudyConfig:
    batch_size_eval: int = 4
    batch_size_cka: int = 2
    num_workers: int = 4
    pin_memory: bool = True
    max_batches_cka: int = 10
    cka_pool: str = "gap"  # "gap" recommended
    seed: int = 42


def model_param_count_m(model: torch.nn.Module) -> float:
    return float(sum(p.numel() for p in model.parameters()) / 1e6)


def run_one_direction(
    *,
    model_name: str,              # "unet" or "mask2former"
    source_domain: str,           # "FLAIR" or "DLR" (where weights were trained)
    ckpt_path: str,
    source_loader_native: DataLoader,
    target_loader_native: DataLoader,
    source_loader_shared: DataLoader,
    target_loader_shared: DataLoader,
    num_classes_source: int,      # 12 or 20
    device: torch.device,
    layer_names: List[str],
    scfg: StudyConfig,
) -> Dict[str, Any]:
    logger.info(f"\n=== RUN: {model_name.upper()} | trained on {source_domain} ===")
    logger.info(f"Checkpoint: {ckpt_path}")

    model, proc, _ = load_any_model(model_name, ckpt_path, num_classes=num_classes_source, device=device)

    # basic info
    meta = {
        "model_name": model_name,
        "source_domain": source_domain,
        "num_classes_source": num_classes_source,
        "params_m": model_param_count_m(model),
        "ckpt": ckpt_path,
    }

    # --- native eval (in-domain)
    in_metrics = evaluate_native(
        model=model,
        dataloader=source_loader_native,
        num_classes=num_classes_source,
        device=device,
        processor=proc,
        log_prefix=f"{source_domain}→{source_domain}",
    )

    # --- native eval (cross-domain, informative only; label spaces mismatch makes it not paper-grade)
    cross_native = {"note": "Skipped: native label spaces mismatch (FLAIR vs DLR)."}

    # --- shared-label eval (paper-grade cross-domain mIoU)
    # in-domain shared (optional but can be useful)
    shared_in = run_shared_eval(
        model=model,
        dataloader_shared=source_loader_shared,
        num_shared_classes=NUM_SHARED_CLASSES,
        device=device,
        source_domain=source_domain,
        log_prefix=f"{source_domain}→{source_domain}(shared)",
    )
    shared_cross = run_shared_eval(
        model=model,
        dataloader_shared=target_loader_shared,
        num_shared_classes=NUM_SHARED_CLASSES,
        device=device,
        source_domain=source_domain,
        log_prefix=f"{source_domain}→OTHER(shared)",
    )

    # --- CKA (label-agnostic)
    # Use CKA loaders with small batch size for stability
    cka = compute_layerwise_cka(
        model=model,
        source_loader=source_loader_native,
        target_loader=target_loader_native,
        device=device,
        layer_names=layer_names,
        max_batches=scfg.max_batches_cka,
        pool=scfg.cka_pool,
    )

    save_qualitative_results(
        model=model,
        model_name=model_name,
        dataloader=target_loader_shared,  # See how it handles the other domain
        device=device,
        out_dir=os.path.join("outputs", "visuals", f"{model_name}_{source_domain}")
    )

    return {
        "meta": meta,
        "eval": {
            "in_domain_native": in_metrics,
            "cross_domain_native": cross_native,
            "in_domain_shared": shared_in,
            "cross_domain_shared": shared_cross,
        },
        "cka": cka,
    }


def print_model_layers(model_name: str, ckpt_path: str, num_classes: int, device: torch.device) -> None:
    model, _, _ = load_any_model(model_name, ckpt_path, num_classes=num_classes, device=device)
    names = [n for n, _ in model.named_modules()]
    logger.info(f"Model has {len(names)} named_modules(). Showing first 250:")
    for n in names[:250]:
        print(n)
    if len(names) > 250:
        logger.info("... (truncated) ...")
        for n in names[-50:]:
            print(n)

def prepare_for_display(img_tensor, model_name):
    img = img_tensor.cpu()

    if model_name.lower() == "unet":
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
        img = img * std + mean
        img = img.clamp(0,1)
    else:

        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    return img.permute(1,2,0).numpy()

def plot_cka_stability(json_path, save_path="outputs/cka_stability_plot.pdf"):
    with open(json_path, "r") as f:
        data = json.load(f)

    plt.figure(figsize=(8, 5))
    styles = {'UNet_FLAIR': 'o-', 'Mask2Former_FLAIR': 's--', 'UNet_DLR': '^-', 'Mask2Former_DLR': 'd--'}

    for study_name, results in data.items():
        layers = results["layers"]
        n_layers = len(layers)
        depths = [l["depth"] / (n_layers - 1) for l in layers]
        cka_values = [l["cka"] for l in layers]

        plt.plot(depths, cka_values, styles.get(study_name, 'o-'), label=study_name, markersize=8)

    plt.xlabel("Layer Depth (Normalized stages)", fontsize=12)
    plt.ylabel("Linear CKA Similarity", fontsize=12)
    plt.title("Representation Stability: Source vs Target Domain", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")


def save_qualitative_results(model,model_name, dataloader, device, out_dir, num_samples=5):
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for i, (image, mask) in enumerate(dataloader):
            if i >= num_samples: break

            # Get prediction
            output = model(image.to(device))
            # Handle both SMP and HF outputs
            logits = output.logits if hasattr(output, "logits") else output
            pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy()

            # Plotting
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            # Image (Normalize if needed)
            img_display = prepare_for_display(image[0], model_name)
            ax[0].imshow(img_display)
            ax[0].set_title("Input Image (Target Domain)")

            # Ground Truth
            ax[1].imshow(mask[0].cpu().numpy(), cmap='tab10')
            ax[1].set_title("Ground Truth (Shared)")

            # Prediction
            ax[2].imshow(pred, cmap='tab10')
            ax[2].set_title("Model Prediction")

            plt.savefig(os.path.join(out_dir, f"sample_{i}.png"))
            plt.close()


# -----------------------------
# Run manifest (Bug 5)
# -----------------------------
def save_run_manifest(
    *,
    cfg,
    device,
    results: Dict[str, Any],
    metrics: Dict[str, Any],
    cka: Dict[str, Any],
    outdir: str,
) -> str:
    """Write manifest.json into ``outdir`` alongside metrics.json / cka.json / run_summary.json.

    Records the resolved legacy configuration, git commit/dirty state, device,
    seed, the shared-ontology mapping versions used by both directions, the val
    split, the actual saved metrics + CKA, and the explicit
    unmapped-prediction/lost-pixel policy applied by ``run_shared_eval``.
    """
    split_paths: Dict[str, str] = {}
    for key, value in (
        ("flair_val", getattr(getattr(cfg.data, "flair", None), "val_csv", None)),
        ("flair_train", getattr(getattr(cfg.data, "flair", None), "train_csv", None)),
        ("skyscapes_val", f"{getattr(getattr(cfg.data, 'dlr', None), 'root_dir', None)}/SS_Dense/val"),
        ("skyscapes_train", f"{getattr(getattr(cfg.data, 'dlr', None), 'root_dir', None)}/SS_Dense/train"),
    ):
        if value:
            split_paths[key] = str(value)

    manifest = build_run_manifest(
        config=experiment_config_from_legacy(cfg, model_name="unet"),
        device=str(device),
        metrics={
            "eval": metrics,
            "cka": cka,
        },
        shared_mapping=_FLAIR_SHARED,
        repository_root=Path(_PROJECT_ROOT),
        split_paths=split_paths,
        extras={
            "entrypoint": "models.run_domain_shift_cka.main",
            "shared_mappings": {
                "flair_to_shared": {
                    "name": _FLAIR_SHARED.name,
                    "source": _FLAIR_SHARED.source.name,
                    "target": _FLAIR_SHARED.target.name,
                    "train_to_shared": {str(k): v for k, v in sorted(_FLAIR_SHARED.train_to_shared.items())},
                },
                "skyscapes_to_shared": {
                    "name": _DLR_SHARED.name,
                    "source": _DLR_SHARED.source.name,
                    "target": _DLR_SHARED.target.name,
                    "train_to_shared": {str(k): v for k, v in sorted(_DLR_SHARED.train_to_shared.items())},
                },
            },
            "unmapped_prediction_policy": (
                "unmapped predictions on valid ground-truth pixels are retained as lost "
                "pixels: counted as false negatives for their true shared class and as "
                "zero false positives for any other class (never dropped, never fed to "
                "the shared-class confusion matrix); see run_shared_eval and "
                "compute_iou_from_cm(lost_by_class)"
            ),
        },
    )
    out = write_run_manifest(manifest, Path(outdir) / "manifest.json")
    logger.info(f"Run manifest written to {out}")
    return str(out)


# -----------------------------
# Entry
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-all", action="store_true", help="Run all 4 studies (UNet/Mask2Former x FLAIR/DLR).")
    parser.add_argument("--print-layers", choices=["unet", "mask2former"], help="Print named_modules for debugging hooks.")
    parser.add_argument("--domain", choices=["FLAIR", "DLR"], default="FLAIR", help="Domain for --print-layers.")
    parser.add_argument("--outdir", default="outputs", help="Output directory.")
    parser.add_argument("--eval-bs", type=int, default=12)
    parser.add_argument("--cka-bs", type=int, default=4)
    parser.add_argument("--cka-batches", type=int, default=25)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Load config & datasets using your project utilities
    from legacy.utilities.config_loader import load_config
    from legacy.preprocessing import flair_preprocessing, dlr_preprocessing

    cfg = load_config("config.yaml")

    _, flair_val, _ = flair_preprocessing.prepare_datasets_from_csvs(
        train_csv_path=cfg.data.flair.train_csv,
        val_csv_path=cfg.data.flair.val_csv,
        base_dir=cfg.data.flair.base_dir,
    )
    _, dlr_val, _ = dlr_preprocessing.load_data_dlr(
        base_dir=cfg.data.dlr.root_dir,
        dataset_type="SS_Dense",
        model_name="unet",  # IMPORTANT: dataset loading should not depend on model; keep stable
    )

    # Split contract: both native val splits must be labeled (prediction-only splits
    # are reserved for inference and must be rejected before any inference / CKA).
    require_labeled_split(flair_val, name="FLAIR val (native)")
    require_labeled_split(dlr_val, name="DLR val (native)")

    # label sanity
    assert_dataset_labels(flair_val, valid_labels=range(12), ignore_index=IGNORE_INDEX, name="FLAIR val (native)")
    assert_dataset_labels(dlr_val, valid_labels=range(20), ignore_index=IGNORE_INDEX, name="DLR val (native)")

    # native loaders
    flair_loader_eval = DataLoader(flair_val, batch_size=args.eval_bs, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=True)
    dlr_loader_eval   = DataLoader(dlr_val,   batch_size=args.eval_bs, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=True)

    # for CKA, keep batch small to avoid OOM + keep features stable
    flair_loader_cka = DataLoader(flair_val, batch_size=args.cka_bs, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=True)
    dlr_loader_cka   = DataLoader(dlr_val,   batch_size=args.cka_bs, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=True)

    # shared datasets/loaders
    # we mark is_hf_model=True because your dataset classes may return float tensors appropriate for HF;
    # if your SMP pipeline expects something else, set this to False for UNet evaluation.
    flair_shared = make_shared_dataset_from_flair(flair_val, is_hf_model=True)
    dlr_shared   = make_shared_dataset_from_dlr(dlr_val, is_hf_model=True)

    # Split contract for the shared-ontology splits as well (they are also used for
    # evaluation and must be labeled, not prediction-only).
    require_labeled_split(flair_shared, name="FLAIR val (shared)")
    require_labeled_split(dlr_shared, name="DLR val (shared)")

    assert_dataset_labels(flair_shared, valid_labels=range(NUM_SHARED_CLASSES), ignore_index=IGNORE_INDEX, name="FLAIR val (shared)")
    assert_dataset_labels(dlr_shared,   valid_labels=range(NUM_SHARED_CLASSES), ignore_index=IGNORE_INDEX, name="DLR val (shared)")

    flair_shared_loader = DataLoader(flair_shared, batch_size=args.eval_bs, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=True)
    dlr_shared_loader   = DataLoader(dlr_shared,   batch_size=args.eval_bs, shuffle=False, num_workers=cfg.training.num_workers, pin_memory=True)

    # your checkpoints
    CKPTS = {
        "DLR": {
            "mask2former": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/segmentation/checkpoints/dlr/Mask2Former/enc-m2mlarge_w-ade/Mask2Former_dlr_2025-11-18_17-46-02_hf",
            "unet": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/segmentation/checkpoints/dlr/Unet/enc-resnet101_w-imagenet/Unet_dlr_2026-02-12_12-06-00.pth",
        },
        "FLAIR": {
            "mask2former": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/checkpoints/flair/mask2former/enc-Swin_AKD20k_w-70_12_flair/mask2former_flair_2025-09-02_14-10-47_hf",
            "unet": "/home/ryqc/projects/segmentation_experiments/experiments_bachelor/checkpoints/flair/UNet/enc-resnet50_w-imagenet/UNet_flair_2025-09-06_01-35-44.pth",
        },
    }

    # ---- Layer hooks
    # UNet: these names MUST match your SMP UNet wrapper. If they don't, run --print-layers unet --domain FLAIR.
    LAYERS_UNET = [
        "encoder.layer1",
        "encoder.layer2",
        "encoder.layer3",
        "encoder.layer4",
    ]

    # Mask2Former: these are placeholders; you MUST confirm via --print-layers mask2former --domain FLAIR/DLR.
    LAYERS_MASK2FORMER = [
        "model.pixel_level_module.encoder.encoder.layers.0",
        "model.pixel_level_module.encoder.encoder.layers.1",
        "model.pixel_level_module.encoder.encoder.layers.2",
        "model.pixel_level_module.encoder.encoder.layers.3",
    ]

    if args.print_layers:
        dom = args.domain.upper()
        ckpt = CKPTS[dom][args.print_layers]
        ncls = 12 if dom == "FLAIR" else 20
        print_model_layers(args.print_layers, ckpt, num_classes=ncls, device=device)
        return

    if not args.run_all:
        logger.error("Nothing to do. Use --run-all or --print-layers ...")
        return

    scfg = StudyConfig(
        batch_size_eval=args.eval_bs,
        batch_size_cka=args.cka_bs,
        max_batches_cka=args.cka_batches,
    )

    results: Dict[str, Any] = {}

    # ==============================
    # Study A: FLAIR-trained weights
    # ==============================
    results["UNet_FLAIR"] = run_one_direction(
        model_name="unet",
        source_domain="FLAIR",
        ckpt_path=CKPTS["FLAIR"]["unet"],
        source_loader_native=flair_loader_cka,
        target_loader_native=dlr_loader_cka,
        source_loader_shared=flair_shared_loader,
        target_loader_shared=dlr_shared_loader,
        num_classes_source=12,
        device=device,
        layer_names=LAYERS_UNET,
        scfg=scfg,
    )

    results["Mask2Former_FLAIR"] = run_one_direction(
        model_name="mask2former",
        source_domain="FLAIR",
        ckpt_path=CKPTS["FLAIR"]["mask2former"],
        source_loader_native=flair_loader_cka,
        target_loader_native=dlr_loader_cka,
        source_loader_shared=flair_shared_loader,
        target_loader_shared=dlr_shared_loader,
        num_classes_source=12,
        device=device,
        layer_names=LAYERS_MASK2FORMER,
        scfg=scfg,
    )

    # ==============================
    # Study B: DLR-trained weights
    # ==============================
    results["UNet_DLR"] = run_one_direction(
        model_name="unet",
        source_domain="DLR",
        ckpt_path=CKPTS["DLR"]["unet"],
        source_loader_native=dlr_loader_cka,
        target_loader_native=flair_loader_cka,
        source_loader_shared=dlr_shared_loader,
        target_loader_shared=flair_shared_loader,
        num_classes_source=20,
        device=device,
        layer_names=LAYERS_UNET,
        scfg=scfg,
    )

    results["Mask2Former_DLR"] = run_one_direction(
        model_name="mask2former",
        source_domain="DLR",
        ckpt_path=CKPTS["DLR"]["mask2former"],
        source_loader_native=dlr_loader_cka,
        target_loader_native=flair_loader_cka,
        source_loader_shared=dlr_shared_loader,
        target_loader_shared=flair_shared_loader,
        num_classes_source=20,
        device=device,
        layer_names=LAYERS_MASK2FORMER,
        scfg=scfg,
    )

    # save outputs
    os.makedirs(args.outdir, exist_ok=True)

    # split files for convenience
    metrics = {k: v["eval"] for k, v in results.items()}
    cka = {k: v["cka"] for k, v in results.items()}

    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(args.outdir, "cka.json"), "w") as f:
        json.dump(cka, f, indent=2)

    with open(os.path.join(args.outdir, "run_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Bug 5: whenever metrics are saved, the run manifest is saved beside them.
    save_run_manifest(
        cfg=cfg,
        device=device,
        results=results,
        metrics=metrics,
        cka=cka,
        outdir=args.outdir,
    )

    # concise console summary
    logger.info("\n=== QUICK SUMMARY (paper-relevant) ===")
    for key in results.keys():
        ed = results[key]["eval"]
        c = results[key]["cka"]["cka_mean"]
        miou_shared = ed["cross_domain_shared"].get("mIoU_macro", float("nan"))
        logger.info(f"{key:18s}  shared mIoU={miou_shared:.4f}  meanCKA={c:.4f}")

    try:
        plot_cka_stability(os.path.join(args.outdir, "cka.json"),
                           save_path=os.path.join(args.outdir, "cka_stability_plot.pdf"))
        logger.info("CKA stability plot generated.")
    except Exception as e:
        logger.error(f"Failed to plot CKA: {e}")

    try:
        model_vis, _, _ = load_any_model(
            model_name="mask2former",
            ckpt_path=CKPTS["DLR"]["mask2former"],
            num_classes=20,
            device=device,
        )

        save_qualitative_results(
            model=model_vis,
            model_name="mask2former",
            dataloader=flair_loader_eval,
            device=device,
            out_dir=os.path.join(args.outdir, "visual_samples")
        )

    except Exception as e:
        logger.info("Qualitative save skipped (standard loaders needed).")

    logger.success("Done.")


if __name__ == "__main__":
    main()
