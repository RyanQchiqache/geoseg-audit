"""Synthetic CPU end-to-end smoke test: train -> checkpoint -> reload -> evaluate.

Runs entirely on synthetic data and CPU, so it validates the framework's
minimal training/evaluation contract without datasets, a GPU, or network access.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aerial_seg_lab import smoke

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


def _assert_report_is_reasonable(report) -> None:
    assert report.num_classes == 2
    assert 0.0 <= report.pixel_accuracy <= 1.0
    assert 0.0 <= report.mean_iou <= 1.0
    assert set(report.per_class_iou) == {0, 1}


def test_smoke_train_checkpoint_reload_evaluate(tmp_path: Path) -> None:
    train_ds = smoke.SyntheticSegmentationDataset(size=16, num_samples=16, seed=1)
    test_ds = smoke.SyntheticSegmentationDataset(size=16, num_samples=8, seed=2)

    model = smoke.TinySegmenter(in_channels=3, num_classes=2)
    smoke.train_tiny_segmenter(train_ds, model, epochs=3, learning_rate=1e-2, batch_size=4)

    # Evaluate the freshly trained model; the synthetic task is learnable so
    # accuracy should be comfortably above chance (0.5).
    before = smoke.evaluate_segmenter(model, test_ds, num_classes=2)
    _assert_report_is_reasonable(before)
    assert before.pixel_accuracy > 0.6, f"expected learnable accuracy, got {before.pixel_accuracy}"

    # Checkpoint round-trip: save, reload into a fresh model, and re-evaluate.
    ckpt = tmp_path / "run" / "model.ckpt"
    smoke.save_checkpoint(model, ckpt)
    assert ckpt.is_file()

    reloaded = smoke.TinySegmenter(in_channels=3, num_classes=2)
    smoke.load_checkpoint(reloaded, ckpt)
    after = smoke.evaluate_segmenter(reloaded, test_ds, num_classes=2)

    # The reloaded model must reproduce the original model's metrics exactly.
    assert after.pixel_accuracy == pytest.approx(before.pixel_accuracy)
    assert after.mean_iou == pytest.approx(before.mean_iou)
    for cls, value in before.per_class_iou.items():
        assert after.per_class_iou[cls] == pytest.approx(value)


def test_checkpoint_roundtrip_preserves_weights(tmp_path: Path) -> None:
    model = smoke.TinySegmenter(in_channels=3, num_classes=2)
    ckpt = tmp_path / "weights.ckpt"
    smoke.save_checkpoint(model, ckpt)

    fresh = smoke.TinySegmenter(in_channels=3, num_classes=2)
    smoke.load_checkpoint(fresh, ckpt)

    for (name_a, p_a), (name_b, p_b) in zip(model.named_parameters(), fresh.named_parameters()):
        assert name_a == name_b
        assert torch.equal(p_a, p_b)
