"""Regression tests for BUG 3: cross-domain evaluation of already-decoded predictions.

In cross-domain evaluation the *target* masks are already relabelled into the
shared (3-class) ontology, but a model that returns *logits* (SMP, or a 4D HF
output) is aggregated native->shared via ``collapse_fn`` before argmax. A model
that instead returns *already-decoded* native train IDs (Mask2Former, a 3D
output) used to be fed those native IDs directly to the shared 3-class
torchmetrics, which (a) crashes on IDs >= num_shared and (b) compares native
IDs against shared IDs (nonsensical). The fix maps native->shared
*post-argmax* and, for a decoded pixel whose native ID has no shared entry
(255 on a valid ground-truth pixel), counts it as a false negative for its true
shared class via Bug 1's separate lost-count approach: no false positive is
added to any other class, the pixel is neither dropped (would inflate) nor fed
to the 3-class metric (would crash).

These tests cover both output branches (4D logits and 3D decoded) and both
cross-domain directions (FLAIR->DLR and DLR->FLAIR), including an unmapped
decoded prediction.

Per-class IoU convention: IoU = TP / (TP + FP + FN). A class with a false
positive therefore has IoU 0 (empty intersection over a non-empty union); it is
INCLUDED in the macro average. A class with an empty union (no ground-truth and
no predicted pixels) is EXCLUDED from the macro average, but the two evaluation
paths represent that absent class differently:
  - 4D logits (torchmetrics): the empty-union class is reported as ``0.0`` in
    the per-class results while being excluded from the macro average;
  - 3D decoded predictions: the empty-union class is reported as ``nan`` and
    excluded from the macro average.
Example: per-class IoUs ``[0.5, <empty-union>, 1.0]`` give macro IoU
``(0.5 + 1.0) / 2 = 0.75``.
"""

import math

import numpy as np
import pytest
import torch

from aerial_seg_lab.data.mappings import (
    FLAIR_12_TO_SHARED_AERIAL_3,
    SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
)
from legacy.models.evaluation import evaluate
from legacy.models.eval_cross_domain import NUM_SHARED_CLASSES, collapse_logits_to_shared


def _run_evaluate(model, masks, *, num_classes, mapping=None, collapse_fn=None, device=None):
    if device is None:
        device = torch.device("cpu")
    return evaluate(
        model=model,
        dataloader=[(torch.zeros(1, 3, *masks.shape[-2:], dtype=torch.float32), masks)],
        device=device,
        num_classes=num_classes,
        ignore_index=255,
        collapse_fn=collapse_fn,
        mapping=mapping,
        log_prefix="test",
    )


def _is_nan(x):
    return isinstance(x, float) and math.isnan(x)


class _DecodedModel(torch.nn.Module):
    """Return a fixed decoded [B, H, W] native train-ID tensor (Mask2Former-like)."""

    def __init__(self, decoded):
        super().__init__()
        self._decoded = decoded

    def forward(self, x):
        return self._decoded.to(x.device)


class _LogitsModel(torch.nn.Module):
    """Return a fixed 4D [B, C, H, W] native logit tensor (SMP-like)."""

    def __init__(self, logits):
        super().__init__()
        self._logits = logits

    def forward(self, x):
        return self._logits


# ---------------------------------------------------------------------------
# Branch: 4D logits (aggregate native -> shared BEFORE argmax; preserved).
# ---------------------------------------------------------------------------
def test_4d_logits_path_preserved_and_direction_flair():
    # Two pixels, both true shared class 0 (building).
    # Native FLAIR train-0 (building) -> shared 0.
    # Pixel 0: argmax -> native 0 -> shared 0 (correct).
    # Pixel 1: argmax -> native 2 (impervious) -> shared 1 (wrong, FP for class 1).
    logits = torch.full((1, 12, 1, 2), -10.0)
    logits[0, 0, 0, 0] = 5.0  # pixel 0 -> native 0
    logits[0, 2, 0, 1] = 5.0  # pixel 1 -> native 2
    masks = torch.tensor([[[0, 0]]], dtype=torch.long)

    result = _run_evaluate(
        _LogitsModel(logits),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        collapse_fn=lambda lg: collapse_logits_to_shared(lg, FLAIR_12_TO_SHARED_AERIAL_3),
    )

    # cm[0,0]=1, cm[0,1]=1 -> class0 IoU 1/2=0.5; class1 has a false positive -> IoU 0
    # (non-empty union, so INCLUDED in the macro); class2 has an empty union -> EXCLUDED
    # from the macro. 4D (torchmetrics) reports that empty-union class as 0.0 in the
    # per-class list (distinct from the 3D decoded path, which reports it as nan).
    assert result["per_class_iou"][0] == 0.5
    assert result["per_class_iou"][1] == 0.0
    assert result["per_class_iou"][2] == 0.0
    assert result["mIoU_macro"] == 0.25  # (0.5 + 0.0) / 2; class2 excluded
    assert result["prediction_policy"] == "pre_argmax_score_aggregation"


def test_4d_logits_path_preserved_and_direction_dlr():
    # Two pixels, true shared classes [0, 1].
    # Native DLR train-10 (building) -> shared 0.
    # Native DLR train-1  (paved road) -> shared 1.
    # Pixel 0: argmax -> native 10 -> shared 0 (correct).
    # Pixel 1: argmax -> native 1  -> shared 1 (correct).
    logits = torch.full((1, 20, 1, 2), -10.0)
    logits[0, 10, 0, 0] = 5.0
    logits[0, 1, 0, 1] = 5.0
    masks = torch.tensor([[[0, 1]]], dtype=torch.long)

    result = _run_evaluate(
        _LogitsModel(logits),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        collapse_fn=lambda lg: collapse_logits_to_shared(lg, SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3),
    )

    # class0 and class1 are both correct -> IoU 1.0 each; class2 has an empty union and
    # is EXCLUDED from the macro, but the 4D (torchmetrics) path reports it as 0.0 in the
    # per-class list.
    assert result["per_class_iou"][0] == 1.0
    assert result["per_class_iou"][1] == 1.0
    assert result["per_class_iou"][2] == 0.0
    assert result["mIoU_macro"] == 1.0  # (1.0 + 1.0) / 2; class2 excluded
    assert result["prediction_policy"] == "pre_argmax_score_aggregation"


# ---------------------------------------------------------------------------
# Branch: 3D decoded (map native -> shared POST-argmax; the BUG 3 fix).
# ---------------------------------------------------------------------------
def test_decoded_path_maps_native_to_shared_and_direction_dlr():
    # Decoded native DLR train IDs, true shared classes [0, 1].
    # Pixel 0: native 10 (building) -> shared 0 (correct).
    # Pixel 1: native 1  (paved road) -> shared 1 (correct).
    decoded = torch.tensor([[[10, 1]]], dtype=torch.long)
    masks = torch.tensor([[[0, 1]]], dtype=torch.long)

    result = _run_evaluate(
        _DecodedModel(decoded),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        mapping=SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
    )

    assert result["per_class_iou"][0] == 1.0
    assert result["per_class_iou"][1] == 1.0
    assert _is_nan(result["per_class_iou"][2])
    assert result["mIoU_macro"] == 1.0
    assert result["prediction_policy"] == "post_argmax_label_mapping"


def test_decoded_path_maps_native_to_shared_and_direction_flair():
    # Decoded native FLAIR train IDs, true shared classes [0, 2, 2].
    # Pixel 0: native 0 (building) -> shared 0 (correct).
    # Pixel 1: native 5 (coniferous) -> shared 2 (correct).
    # Pixel 2: native 9 (herbaceous) -> shared 2 (correct).
    decoded = torch.tensor([[[0, 5, 9]]], dtype=torch.long)
    masks = torch.tensor([[[0, 2, 2]]], dtype=torch.long)

    result = _run_evaluate(
        _DecodedModel(decoded),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        mapping=FLAIR_12_TO_SHARED_AERIAL_3,
    )

    # class0 and class2 correct -> IoU 1.0 each; class1 has an empty union and is EXCLUDED
    # from the macro. The 3D (decoded) path reports that absent class as nan (distinct from
    # the 4D path, which reports it as 0.0).
    assert result["per_class_iou"][0] == 1.0
    assert _is_nan(result["per_class_iou"][1])
    assert result["per_class_iou"][2] == 1.0
    assert result["mIoU_macro"] == 1.0  # (1.0 + 1.0) / 2; class1 excluded
    assert result["prediction_policy"] == "post_argmax_label_mapping"


def test_decoded_path_unmapped_prediction_is_false_negative_for_true_class():
    # An unmapped decoded prediction on a valid ground-truth pixel is a false
    # negative for the true class and adds no false positive to any other class.
    # Pixel 0: true shared 0, decoded native 0 -> shared 0 (correct).
    # Pixel 1: true shared 0, decoded native 1 (pervious, UNMAPPED) -> 255 (lost).
    # Pixel 2: true shared 2, decoded native 5 (coniferous) -> shared 2 (correct).
    # cm[0,0]=1; lost[0]=1; cm[2,2]=1.
    # class0 IoU = 1 / (1 + 0 + 1) = 0.5 ; class1 empty union -> nan (absent) ; class2 IoU = 1.0.
    decoded = torch.tensor([[[0, 1, 5]]], dtype=torch.long)
    masks = torch.tensor([[[0, 0, 2]]], dtype=torch.long)

    result = _run_evaluate(
        _DecodedModel(decoded),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        mapping=FLAIR_12_TO_SHARED_AERIAL_3,
    )

    # class1 has an empty union and is EXCLUDED from the macro; the 3D (decoded) path
    # reports it as nan.
    assert result["per_class_iou"][0] == 0.5
    assert _is_nan(result["per_class_iou"][1])
    assert result["per_class_iou"][2] == 1.0
    assert result["mIoU_macro"] == 0.75  # (0.5 + 1.0) / 2; class1 excluded
    assert result["prediction_policy"] == "post_argmax_label_mapping"


def test_decoded_path_unmapped_dlr_direction_and_does_not_inflate():
    # Unmapped decoded prediction in the DLR direction; the pixel must count as a
    # false negative for its true class and must not be dropped (no inflation).
    # Pixel 0: true shared 1, decoded native 1 (paved road) -> shared 1 (correct).
    # Pixel 1: true shared 1, decoded native 11 (car, UNMAPPED) -> 255 (lost).
    # cm[1,1]=1; lost[1]=1 -> class1 IoU = 1/(1+0+1) = 0.5.
    # (If the pixel were dropped instead, class1 IoU would be 1.0 -- the inflation BUG 3
    #  must fix.)
    decoded = torch.tensor([[[1, 11]]], dtype=torch.long)
    masks = torch.tensor([[[1, 1]]], dtype=torch.long)

    result = _run_evaluate(
        _DecodedModel(decoded),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        mapping=SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
    )

    # class1 IoU = 0.5 (one lost pixel is a false negative, no false positive); class0 and
    # class2 have an empty union and are EXCLUDED from the macro. The 3D (decoded) path
    # reports those absent classes as nan.
    assert _is_nan(result["per_class_iou"][0])
    assert result["per_class_iou"][1] == 0.5
    assert _is_nan(result["per_class_iou"][2])
    assert result["mIoU_macro"] == 0.5  # 0.5 / 1; classes 0 and 2 excluded
    assert result["prediction_policy"] == "post_argmax_label_mapping"


def test_in_domain_decoded_preserved_no_mapping():
    # In-domain: no mapping, num_classes matches the native space, preds are fed
    # straight to torchmetrics. Behaviour is unchanged (correct predictions -> 1.0).
    decoded = torch.tensor([[[0, 1]]], dtype=torch.long)
    masks = torch.tensor([[[0, 1]]], dtype=torch.long)

    result = _run_evaluate(
        _DecodedModel(decoded),
        masks,
        num_classes=2,
    )

    assert result["per_class_iou"][0] == 1.0
    assert result["per_class_iou"][1] == 1.0
    assert result["mIoU_macro"] == 1.0
    assert result["prediction_policy"] == "identity"


# ---------------------------------------------------------------------------
# Caller-level regression: run_all_evaluations must pass the *source* model's
# mapping to evaluate() for both cross-domain directions. The unit tests above
# call evaluate() with the mapping directly, so they cannot catch a wrong (or
# missing) mapping being wired through the caller.
# ---------------------------------------------------------------------------
def test_run_all_evaluations_wires_source_mapping_both_directions(monkeypatch):
    import legacy.models.eval_cross_domain as ecd

    calls = []

    def fake_evaluate(model, dataloader, device, **kwargs):
        calls.append(kwargs)
        return {"mIoU_macro": 0.0}

    class _FakeDS:
        images = []
        masks = []

    def fake_prepare(**kwargs):
        return None, _FakeDS(), None

    # The datasets are irrelevant to the mapping-wiring assertion; stub them so the
    # empty fake datasets do not trip the real dataset constructors' non-empty checks.
    class _FakeSharedDS:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(ecd, "evaluate", fake_evaluate)
    monkeypatch.setattr(ecd, "assert_checkpoint_exists", lambda path: None)
    monkeypatch.setattr(ecd.flair_preprocessing, "prepare_datasets_from_csvs", fake_prepare)
    monkeypatch.setattr(ecd.dlr_preprocessing, "load_data_dlr", lambda **kwargs: (None, _FakeDS(), None))
    monkeypatch.setattr(ecd, "assert_dataset_labels", lambda *a, **k: None)
    monkeypatch.setattr(ecd, "shared_coverage", lambda *a, **k: 1.0)
    monkeypatch.setattr(ecd, "load_weights_into_model", lambda **kwargs: (object(), None))
    monkeypatch.setattr(ecd, "FlairDataset", _FakeSharedDS)
    monkeypatch.setattr(ecd, "SatelliteDataset", _FakeSharedDS)
    monkeypatch.setattr(ecd, "DataLoader", lambda *a, **k: iter([]))

    cfg = type("Cfg", (), {
        "data": type("D", (), {
            "flair": type("F", (), {"train_csv": "t", "val_csv": "v", "base_dir": "b"}),
            "dlr": type("L", (), {"root_dir": "r"}),
        })(),
    })()
    ckpts = {"FLAIR": {"unet": "/tmp/ckpt_flair.pth"}, "DLR": {"unet": "/tmp/ckpt_dlr.pth"}}

    ecd.run_all_evaluations(
        model_name="unet",
        ckpts=ckpts,
        cfg=cfg,
        device=torch.device("cpu"),
        eval_batch_size=1,
        num_workers=0,
        pin_memory=False,
    )

    by_prefix = {c["log_prefix"]: c for c in calls}
    # (A) FLAIR-trained weights predicting DLR targets: source mapping is FLAIR.
    assert by_prefix["FLAIR→DLR"]["mapping"] is ecd.FLAIR_SHARED
    assert by_prefix["FLAIR→DLR"]["collapse_fn"] is not None
    # (B) DLR-trained weights predicting FLAIR targets: source mapping is DLR
    # (the BUG 3 wiring regression: this used to be omitted at the caller).
    assert by_prefix["DLR→FLAIR"]["mapping"] is ecd.DLR_SHARED
    assert by_prefix["DLR→FLAIR"]["collapse_fn"] is not None


# ---------------------------------------------------------------------------
# CUDA regression: the decoded (post-argmax) path accumulates its confusion
# matrix and per-class lost counts into CPU tensors while the model runs on
# CUDA. The ``.cpu()`` calls applied to each batch's ``torch.bincount`` result
# are the fix that keeps those CPU accumulators valid; without them the in-place
# ``cm += <CUDA tensor>`` (and the analogous ``lost += ...``) would raise a
# device-mismatch error. This test drives the decoded path on CUDA with both a
# mapped and an unmapped pixel (so both accumulation branches run) and checks
# the resulting per-class IoU / macro mIoU, so a regression in that fix surfaces
# as a device error rather than a silently wrong score.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_decoded_path_cuda_confusion_matrix_accumulation_fix():
    device = torch.device("cuda")
    # Native FLAIR decoded IDs, true shared classes [0, 0, 2].
    # Pixel 0: native 0 (building) -> shared 0 (correct).
    # Pixel 1: native 1 (pervious, UNMAPPED) -> 255 (lost) on a valid GT pixel.
    # Pixel 2: native 5 (coniferous) -> shared 2 (correct).
    # cm[0,0]=1; lost[0]=1; cm[2,2]=1 -> class0 IoU=1/(1+0+1)=0.5, class1 empty
    # union -> nan (absent), class2 IoU=1.0, macro=(0.5+1.0)/2=0.75.
    decoded = torch.tensor([[[0, 1, 5]]], dtype=torch.long)
    masks = torch.tensor([[[0, 0, 2]]], dtype=torch.long)

    result = _run_evaluate(
        _DecodedModel(decoded),
        masks,
        num_classes=NUM_SHARED_CLASSES,
        mapping=FLAIR_12_TO_SHARED_AERIAL_3,
        device=device,
    )

    assert result["per_class_iou"][0] == 0.5
    assert _is_nan(result["per_class_iou"][1])
    assert result["per_class_iou"][2] == 1.0
    assert result["mIoU_macro"] == 0.75
    assert result["prediction_policy"] == "post_argmax_label_mapping"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
