"""BUG 5 integration tests: the real evaluation entry points must write manifest.json.

These tests drive the *actual* saving paths in ``models.eval_cross_domain`` and
``models.run_domain_shift_cka`` with synthetic datasets/models (no real datasets
or checkpoints are downloaded or required) and verify that, whenever metrics are
saved, a ``manifest.json`` is created beside them, is readable JSON, and embeds
the actual saved metrics along with the resolved configuration, git state,
device, seed, shared-mapping version, split information, and the explicit
unmapped-prediction/lost-pixel policy.
"""

import json
from pathlib import Path

import pytest
import torch

import legacy.models.eval_cross_domain as ecd
import legacy.models.run_domain_shift_cka as cka_mod
import legacy.preprocessing as preprocessing


def _fake_cfg(tmp_path: Path):
    return type("Cfg", (), {
        "project": type("P", (), {"name": "bug5-test"})(),
        "model": type("M", (), {
            "name": "unet",
            "smp": type("S", (), {"encoder_name": "resnet50", "encoder_weights": "imagenet", "in_channels": 3})(),
        })(),
        "training": type("T", (), {
            "random_seed": 123,
            "batch_size": 2,
            "num_workers": 0,
        })(),
        "data": type("D", (), {
            "flair": type("F", (), {
                "base_dir": str(tmp_path / "flair"),
                "train_csv": str(tmp_path / "flair" / "train.csv"),
                "val_csv": str(tmp_path / "flair" / "val.csv"),
            })(),
            "dlr": type("L", (), {"root_dir": str(tmp_path / "dlr")})(),
        })(),
    })()


class _FakeDS:
    images = [torch.zeros(1, 3, 4, 4)]
    masks = [torch.zeros(1, 4, 4, dtype=torch.long)]


@pytest.fixture()
def ecd_stubbed(monkeypatch):
    calls = []

    def fake_evaluate(model, dataloader, device, **kwargs):
        calls.append(kwargs)
        return {
            "mIoU_macro": 0.8123,
            "per_class_iou": [0.8123, 0.8123, 0.8123],
            "prediction_policy": "pre_argmax_score_aggregation",
        }

    class _FakeSharedDS:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(ecd, "evaluate", fake_evaluate)
    monkeypatch.setattr(ecd, "assert_checkpoint_exists", lambda path: None)
    monkeypatch.setattr(ecd, "assert_dataset_labels", lambda *a, **k: None)
    monkeypatch.setattr(ecd, "shared_coverage", lambda *a, **k: 0.9)
    monkeypatch.setattr(ecd, "load_weights_into_model", lambda **kwargs: (object(), None))
    monkeypatch.setattr(ecd, "FlairDataset", _FakeSharedDS)
    monkeypatch.setattr(ecd, "SatelliteDataset", _FakeSharedDS)
    monkeypatch.setattr(ecd, "DataLoader", lambda *a, **k: iter([]))
    monkeypatch.setattr(ecd.flair_preprocessing, "prepare_datasets_from_csvs",
                        lambda **kwargs: (None, _FakeDS(), None))
    monkeypatch.setattr(ecd.dlr_preprocessing, "load_data_dlr",
                        lambda **kwargs: (None, _FakeDS(), None))
    return calls


def test_run_all_evaluations_writes_manifest_beside_metrics(tmp_path, monkeypatch, ecd_stubbed):
    cfg = _fake_cfg(tmp_path)
    ckpts = {"FLAIR": {"unet": "flair_ckpt.pth"}, "DLR": {"unet": "dlr_ckpt.pth"}}
    out_dir = tmp_path / "outputs"
    save_json_path = str(out_dir / "cross_domain_metrics.json")

    results = ecd.run_all_evaluations(
        model_name="unet",
        ckpts=ckpts,
        cfg=cfg,
        device=torch.device("cpu"),
        eval_batch_size=1,
        num_workers=0,
        pin_memory=False,
        save_json_path=save_json_path,
    )

    # Metrics file is written by the real code path.
    metrics_file = Path(save_json_path)
    assert metrics_file.is_file()
    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved_metrics == results

    # manifest.json is created beside the metrics and is readable JSON.
    manifest_file = out_dir / "manifest.json"
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    # Resolved configuration, device, seed.
    assert manifest["config"]["resolved"]["project"]["seed"] == 123
    assert manifest["seed"] == 123
    assert manifest["device"] == "cpu"
    assert manifest["config"]["resolved"]["model"]["name"] == "unet"

    # Git state of this repository.
    assert manifest["code"]["commit"]
    assert isinstance(manifest["code"]["dirty"], bool)

    # Ontology and shared-mapping version information.
    assert manifest["ontology"]["name"] == "flair-12"
    assert manifest["shared_mapping"]["name"] == ecd.FLAIR_SHARED.name
    assert manifest["shared_mapping"]["target"] == "shared-aerial-3"

    # Actual saved metrics are embedded in the manifest.
    assert manifest["metrics"] == saved_metrics
    assert manifest["metrics"]["FLAIR→FLAIR"]["mIoU_macro"] == pytest.approx(0.8123)

    # Split information where available.
    assert manifest["split"]["paths"]["flair_val"].endswith("val.csv")
    assert manifest["split"]["fingerprint"]

    # Explicit unmapped-prediction / lost-pixel policy.
    policy = manifest["extras"]["unmapped_prediction_policy"]
    assert "false negative" in policy
    assert "false positive" in policy
    assert manifest["extras"]["shared_coverages"]["FLAIR→DLR"] == 0.9


def test_run_all_evaluations_writes_manifest_even_without_metrics_file(tmp_path, monkeypatch, ecd_stubbed):
    cfg = _fake_cfg(tmp_path)
    ckpts = {"FLAIR": {"unet": "flair_ckpt.pth"}, "DLR": {"unet": "dlr_ckpt.pth"}}

    ecd.run_all_evaluations(
        model_name="unet",
        ckpts=ckpts,
        cfg=cfg,
        device=torch.device("cpu"),
        eval_batch_size=1,
        num_workers=0,
        pin_memory=False,
        manifest_path=str(tmp_path / "outputs" / "manifest.json"),
    )

    assert (tmp_path / "outputs" / "manifest.json").is_file()


def test_cka_main_writes_manifest_beside_metrics(tmp_path, monkeypatch, ecd_stubbed):
    cfg = _fake_cfg(tmp_path)
    out_dir = tmp_path / "outputs"
    monkeypatch.chdir(tmp_path)

    fake_eval = {"mIoU_macro": 0.42, "per_class_iou": [0.42] * 3, "prediction_policy": "identity"}
    fake_shared = {
        "mIoU_macro": 0.55,
        "per_class_iou": [0.5, 0.6, 0.55],
        "lost_pixels_by_class": [1, 0, 0],
    }
    fake_cka = {"layers": [{"layer": "encoder.layer1", "depth": 0, "cka": 0.7, "n": 4, "d": 8}], "cka_mean": 0.7}

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)

    fake_model = _FakeModel()
    monkeypatch.setattr(cka_mod, "load_any_model", lambda *a, **k: (fake_model, None, False))
    monkeypatch.setattr(cka_mod, "evaluate_native", lambda **kwargs: dict(fake_eval))
    monkeypatch.setattr(cka_mod, "run_shared_eval", lambda **kwargs: dict(fake_shared))
    monkeypatch.setattr(cka_mod, "compute_layerwise_cka", lambda **kwargs: dict(fake_cka))
    monkeypatch.setattr(cka_mod, "save_qualitative_results", lambda **kwargs: None)
    monkeypatch.setattr(cka_mod, "plot_cka_stability", lambda *a, **k: None)
    monkeypatch.setattr(preprocessing.flair_preprocessing, "prepare_datasets_from_csvs",
                        lambda **kwargs: (None, _FakeDS(), None))
    monkeypatch.setattr(preprocessing.dlr_preprocessing, "load_data_dlr",
                        lambda **kwargs: (None, _FakeDS(), None))
    monkeypatch.setattr(cka_mod, "assert_dataset_labels", lambda *a, **k: None)
    import legacy.datasets.flair_dataset as flair_ds_mod
    import legacy.datasets.satellite_data as sat_ds_mod

    monkeypatch.setattr(flair_ds_mod, "FlairDataset", lambda *a, **k: _FakeDS())
    monkeypatch.setattr(sat_ds_mod, "SatelliteDataset", lambda *a, **k: _FakeDS())
    monkeypatch.setattr(cka_mod, "DataLoader", lambda *a, **k: iter([]))

    import legacy.utilities.config_loader as config_loader

    monkeypatch.setattr(config_loader, "load_config", lambda *a, **k: cfg)

    monkeypatch.setattr(
        "sys.argv",
        ["run_domain_shift_cka.py", "--run-all", "--outdir", str(out_dir), "--eval-bs", "1", "--cka-bs", "1", "--cka-batches", "1"],
    )
    cka_mod.main()

    # All real output files are written by the real code path.
    for name in ("metrics.json", "cka.json", "run_summary.json", "manifest.json"):
        assert (out_dir / name).is_file(), f"{name} missing"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    saved_cka = json.loads((out_dir / "cka.json").read_text(encoding="utf-8"))

    # Actual saved metrics and CKA are embedded in the manifest.
    assert manifest["metrics"]["eval"] == saved_metrics
    assert manifest["metrics"]["cka"] == saved_cka
    assert manifest["metrics"]["eval"]["UNet_FLAIR"]["in_domain_native"]["mIoU_macro"] == 0.42
    assert manifest["metrics"]["eval"]["UNet_DLR"]["cross_domain_shared"]["lost_pixels_by_class"] == [1, 0, 0]

    # Resolved configuration / seed / device (device is auto-selected in main()).
    assert manifest["seed"] == 123
    assert manifest["device"] in ("cpu", "cuda")
    assert manifest["config"]["resolved"]["project"]["seed"] == 123

    # Git state, ontology, shared-mapping version (both directions recorded).
    assert manifest["code"]["commit"]
    assert manifest["ontology"]["name"] == "flair-12"
    assert manifest["shared_mapping"]["name"] == cka_mod._FLAIR_SHARED.name
    assert manifest["extras"]["shared_mappings"]["flair_to_shared"]["name"] == cka_mod._FLAIR_SHARED.name
    assert manifest["extras"]["shared_mappings"]["skyscapes_to_shared"]["name"] == cka_mod._DLR_SHARED.name

    # Split information where available.
    assert manifest["split"]["paths"]["flair_val"].endswith("val.csv")
    assert "skyscapes_val" in manifest["split"]["paths"]
    assert manifest["split"]["fingerprint"]

    # Explicit unmapped-prediction / lost-pixel policy.
    policy = manifest["extras"]["unmapped_prediction_policy"]
    assert "false negative" in policy
    assert "zero false positives" in policy


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
