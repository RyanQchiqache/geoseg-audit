"""Regression tests for BUG 4: the labeled-vs-prediction split contract is enforced at the evaluation entry points.

A prediction-only split (images without masks, ``split_role == "prediction"``) is
reserved for inference. If such a split is fed to an evaluation entry point, the
entry point must reject it *early* with the canonical
``SatelliteDataset.require_labels()`` error -- before any model is loaded and before
any inference/metrics are computed -- rather than letting the failure surface later
as a confusing ``(image, mask)`` unpack error from ``assert_dataset_labels`` or a shape
crash deep inside ``evaluate``.

These tests drive the *actual* entry points (``models.eval_cross_domain.run_all_evaluations``
and ``models.run_domain_shift_cka.main``) with prediction-only splits for both the FLAIR
and SkyScapes (DLR) loaders, and assert:
  - a ``ValueError`` naming the split-role contract is raised, and
  - the model-loading and evaluation functions are never invoked.

They also pin the shared-ontology fixture used by the cross-domain tests:
``remap_raw_mask`` converts a raw class ID exactly once (raw -> train -> shared) and
preserves the ignore index (255).
"""

import numpy as np
import pytest
import torch


def _prediction_only():
    """A real prediction-only split (masks=None) -- inference-only, no labels."""
    from legacy.datasets.satellite_data import SatelliteDataset

    return SatelliteDataset([np.zeros((4, 4, 3), dtype=np.uint8)], masks=None)


def _labeled():
    """A real labeled split (image + mask) -- valid for evaluation."""
    from legacy.datasets.satellite_data import SatelliteDataset

    return SatelliteDataset(
        [np.zeros((4, 4, 3), dtype=np.uint8)],
        [np.zeros((4, 4), dtype=np.int64)],
    )


# ---------------------------------------------------------------------------
# Direct contract: require_labeled_split rejects prediction-only, accepts labeled.
# ---------------------------------------------------------------------------
class TestRequireLabeledSplit:
    def test_eval_cross_domain_rejects_prediction_only(self):
        import legacy.models.eval_cross_domain as ecd

        with pytest.raises(ValueError, match="cannot be used for evaluation"):
            ecd.require_labeled_split(_prediction_only(), name="FLAIR val (in-domain)")

    def test_eval_cross_domain_accepts_labeled(self):
        import legacy.models.eval_cross_domain as ecd

        ecd.require_labeled_split(_labeled(), name="FLAIR val (in-domain)")  # no raise

    def test_cka_rejects_prediction_only(self):
        import legacy.models.run_domain_shift_cka as rds

        with pytest.raises(ValueError, match="cannot be used for evaluation"):
            rds.require_labeled_split(_prediction_only(), name="FLAIR val (native)")

    def test_cka_accepts_labeled(self):
        import legacy.models.run_domain_shift_cka as rds

        rds.require_labeled_split(_labeled(), name="FLAIR val (native)")  # no raise


# ---------------------------------------------------------------------------
# Caller-level regression: run_all_evaluations must reject a prediction-only
# split *before* any model is loaded or any inference/metrics run.
# ---------------------------------------------------------------------------
def _cfg():
    return type("Cfg", (), {
        "data": type("D", (), {
            "flair": type("F", (), {"train_csv": "t", "val_csv": "v", "base_dir": "b"}),
            "dlr": type("L", (), {"root_dir": "r"}),
        })(),
    })()


def _ckpts():
    return {"FLAIR": {"unet": "/tmp/ckpt_flair.pth"}, "DLR": {"unet": "/tmp/ckpt_dlr.pth"}}


def _install_trackers(ecd, calls):
    def fake_evaluate(*a, **k):
        calls["evaluate"] += 1
        return {"mIoU_macro": 0.0}

    def fake_load(**k):
        calls["load_weights"] += 1
        return (object(), None)

    return fake_evaluate, fake_load


def test_run_all_evaluations_rejects_flair_prediction_only(monkeypatch):
    import legacy.models.eval_cross_domain as ecd

    calls = {"evaluate": 0, "load_weights": 0}
    fake_evaluate, fake_load = _install_trackers(ecd, calls)

    monkeypatch.setattr(ecd, "assert_checkpoint_exists", lambda path: None)
    monkeypatch.setattr(ecd.flair_preprocessing, "prepare_datasets_from_csvs",
                        lambda **k: (None, _prediction_only(), None))
    monkeypatch.setattr(ecd.dlr_preprocessing, "load_data_dlr",
                        lambda **k: (None, _labeled(), None))
    monkeypatch.setattr(ecd, "evaluate", fake_evaluate)
    monkeypatch.setattr(ecd, "load_weights_into_model", fake_load)

    with pytest.raises(ValueError) as exc:
        ecd.run_all_evaluations(
            model_name="unet",
            ckpts=_ckpts(),
            cfg=_cfg(),
            device=torch.device("cpu"),
            eval_batch_size=1,
            num_workers=0,
            pin_memory=False,
        )

    assert "split_role" in str(exc.value)
    assert "prediction" in str(exc.value)
    assert "cannot be used for evaluation" in str(exc.value)
    assert calls["evaluate"] == 0
    assert calls["load_weights"] == 0


def test_run_all_evaluations_rejects_dlr_prediction_only(monkeypatch):
    import legacy.models.eval_cross_domain as ecd

    calls = {"evaluate": 0, "load_weights": 0}
    fake_evaluate, fake_load = _install_trackers(ecd, calls)

    monkeypatch.setattr(ecd, "assert_checkpoint_exists", lambda path: None)
    monkeypatch.setattr(ecd.flair_preprocessing, "prepare_datasets_from_csvs",
                        lambda **k: (None, _labeled(), None))
    monkeypatch.setattr(ecd.dlr_preprocessing, "load_data_dlr",
                        lambda **k: (None, _prediction_only(), None))
    monkeypatch.setattr(ecd, "evaluate", fake_evaluate)
    monkeypatch.setattr(ecd, "load_weights_into_model", fake_load)

    with pytest.raises(ValueError) as exc:
        ecd.run_all_evaluations(
            model_name="unet",
            ckpts=_ckpts(),
            cfg=_cfg(),
            device=torch.device("cpu"),
            eval_batch_size=1,
            num_workers=0,
            pin_memory=False,
        )

    assert "split_role" in str(exc.value)
    assert "prediction" in str(exc.value)
    assert "cannot be used for evaluation" in str(exc.value)
    assert calls["evaluate"] == 0
    assert calls["load_weights"] == 0


# ---------------------------------------------------------------------------
# Caller-level regression: run_domain_shift_cka.main must reject a
# prediction-only split before any model is loaded or any inference/CKA runs.
# ---------------------------------------------------------------------------
def _run_cka_main(monkeypatch, flair_val, dlr_val):
    """Drive rds.main() with the given val splits; return (exc, calls)."""
    import sys
    import legacy.models.run_domain_shift_cka as rds
    import legacy.utilities.config_loader as cl
    import legacy.preprocessing.flair_preprocessing as fp
    import legacy.preprocessing.dlr_preprocessing as dp

    calls = {"load_any_model": 0, "evaluate_native": 0}

    def fake_load_any(*a, **k):
        calls["load_any_model"] += 1
        return (object(), None, False)

    def fake_eval_native(*a, **k):
        calls["evaluate_native"] += 1
        return {"mIoU_macro": 0.0}

    cfg = type("Cfg", (), {
        "data": type("D", (), {
            "flair": type("F", (), {"train_csv": "t", "val_csv": "v", "base_dir": "b"}),
            "dlr": type("L", (), {"root_dir": "r"}),
        })(),
        "training": type("T", (), {"num_workers": 0})(),
    })()

    monkeypatch.setattr(sys, "argv", ["run_domain_shift_cka.py", "--run-all"])
    monkeypatch.setattr(cl, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(fp, "prepare_datasets_from_csvs",
                        lambda **k: (None, flair_val, None))
    monkeypatch.setattr(dp, "load_data_dlr",
                        lambda **k: (None, dlr_val, None))
    monkeypatch.setattr(rds, "seed_everything", lambda *a, **k: None)
    monkeypatch.setattr(rds, "load_any_model", fake_load_any)
    monkeypatch.setattr(rds, "evaluate_native", fake_eval_native)

    with pytest.raises(ValueError) as exc:
        rds.main()
    return exc, calls


def test_cka_main_rejects_flair_prediction_only(monkeypatch):
    exc, calls = _run_cka_main(monkeypatch, _prediction_only(), _labeled())

    assert "split_role" in str(exc.value)
    assert "prediction" in str(exc.value)
    assert "cannot be used for evaluation" in str(exc.value)
    assert calls["load_any_model"] == 0
    assert calls["evaluate_native"] == 0


def test_cka_main_rejects_dlr_prediction_only(monkeypatch):
    exc, calls = _run_cka_main(monkeypatch, _labeled(), _prediction_only())

    assert "split_role" in str(exc.value)
    assert "prediction" in str(exc.value)
    assert "cannot be used for evaluation" in str(exc.value)
    assert calls["load_any_model"] == 0
    assert calls["evaluate_native"] == 0


# ---------------------------------------------------------------------------
# Loader-level: reading a sample through the actual dataset __getitem__
# exercises relabel_fn + allowed_labels + transform in one path.
# ---------------------------------------------------------------------------
def test_flair_loader_remaps_raw_to_train_exactly_once(tmp_path):
    import cv2
    from pathlib import Path
    import legacy.preprocessing.flair_preprocessing as fp

    # Synthetic fixture: 1x5 image, 1x5 mask with raw FLAIR IDs
    image = np.zeros((1, 5, 3), dtype=np.uint8)
    mask = np.array([[1, 3, 6, 4, 255]], dtype=np.uint8)

    img_path = Path(tmp_path) / "img.png"
    mask_path = Path(tmp_path) / "mask.png"
    assert cv2.imwrite(str(img_path), image)
    assert cv2.imwrite(str(mask_path), mask)

    csv_path = Path(tmp_path) / "val.csv"
    csv_path.write_text(f"{img_path},{mask_path}\n")

    _, val_ds, _ = fp.prepare_datasets_from_csvs(
        train_csv_path=str(csv_path),
        val_csv_path=str(csv_path),
        base_dir=str(tmp_path),
    )

    image_out, mask_out = val_ds[0]
    mask_np = mask_out.numpy() if hasattr(mask_out, "numpy") else np.asarray(mask_out)

    # raw 1 -> train 0, raw 3 -> train 2, raw 6 -> train 5, raw 4 -> train 3, 255 -> 255
    expected = np.array([0, 2, 5, 3, 255])
    np.testing.assert_array_equal(mask_np.flatten(), expected)
    # 255 is preserved (not remapped to another value)
    assert 255 in mask_np.flatten().tolist()
    # Exactly once: if remap were applied a second time, train IDs 0/2/5/3 would
    # not be in raw_to_train (keys are 1-12) and would all become 255.
    assert not set(mask_np.flatten().tolist()) <= {255}


def test_skyscapes_loader_remaps_raw_to_train_exactly_once(tmp_path):
    import cv2
    from pathlib import Path
    import legacy.preprocessing.dlr_preprocessing as dp

    # Synthetic fixture: 1x5 image, 1x5 mask with raw SkyScapes-Dense IDs
    image = np.zeros((1, 5, 3), dtype=np.uint8)
    mask = np.array([[11, 2, 1, 12, 255]], dtype=np.uint8)

    base = Path(tmp_path) / "SS_Dense"
    for split in ("train", "val"):
        (base / split / "images").mkdir(parents=True)
        (base / split / "labels" / "grayscale").mkdir(parents=True)
        assert cv2.imwrite(str(base / split / "images" / "sample.png"), image)
        assert cv2.imwrite(str(base / split / "labels" / "grayscale" / "sample.png"), mask)
    (base / "test" / "images").mkdir(parents=True)
    assert cv2.imwrite(str(base / "test" / "images" / "sample.png"), image)

    _, val_ds, _ = dp.load_data_dlr(str(tmp_path), dataset_type="SS_Dense", model_name="unet")

    image_out, mask_out = val_ds[0]
    mask_np = mask_out.numpy() if hasattr(mask_out, "numpy") else np.asarray(mask_out)

    # With patchify (512x512), the original 1x5 region is at [0:1, 0:5]
    region = mask_np[0, :5]
    # raw 11 -> train 10, raw 2 -> train 1, raw 1 -> train 0, raw 12 -> train 11, 255 -> 255
    np.testing.assert_array_equal(region, [10, 1, 0, 11, 255])
    # 255 preserved in the padded region
    assert (mask_np[1:] == 255).all()
    # Exactly once: if remap were applied twice, train 10->9, 1->0, 0->255, 11->10
    assert not set(region.tolist()) == {9, 0, 255, 10, 255}


# ---------------------------------------------------------------------------
# Prediction-only path: a prediction-only sample can still be read through
# the dataset without labels, confirming the inference path is unaffected.
# ---------------------------------------------------------------------------
def test_prediction_only_sample_readable_through_dataset():
    from legacy.datasets.satellite_data import SatelliteDataset

    image = np.zeros((2, 3, 3), dtype=np.uint8)
    ds = SatelliteDataset([image], masks=None)

    assert ds.split_role == "prediction"
    sample = ds[0]

    # Returns a single image tensor (no mask), shape (C, H, W)
    assert isinstance(sample, torch.Tensor)
    assert sample.shape == (3, 2, 3)


# ---------------------------------------------------------------------------
# Fixture sanity: remap_raw_mask converts a raw class ID exactly once
# (raw -> train -> shared) and preserves the ignore index.
# ---------------------------------------------------------------------------
def test_flair_remap_raw_single_conversion_and_ignore_preserved():
    from aerial_seg_lab.data.mappings import FLAIR_12_TO_SHARED_AERIAL_3 as m

    # raw 1 (building)      -> train 0 -> shared 0
    # raw 3 (impervious)    -> train 2 -> shared 1
    # raw 6 (coniferous)    -> train 5 -> shared 2
    # raw 4 (bare soil)     -> train 3 -> UNMAPPED -> 255
    # 255                    -> 255 (ignore preserved)
    out = m.remap_raw_mask(np.array([[1, 3, 6, 4, 255]]))
    assert out.tolist() == [[0, 1, 2, 255, 255]]


def test_skyscapes_remap_raw_single_conversion_and_ignore_preserved():
    from aerial_seg_lab.data.mappings import SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3 as m

    # raw 11 (building)     -> train 10 -> shared 0
    # raw 2  (paved road)   -> train 1  -> shared 1
    # raw 1  (low veg)      -> train 0  -> shared 2
    # raw 12 (car)          -> train 11 -> UNMAPPED -> 255
    # 255                    -> 255 (ignore preserved)
    out = m.remap_raw_mask(np.array([[11, 2, 1, 12, 255]]))
    assert out.tolist() == [[0, 1, 2, 255, 255]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
