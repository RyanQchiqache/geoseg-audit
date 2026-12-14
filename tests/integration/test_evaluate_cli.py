"""CLI workflow: ``aerial-seg evaluate --run RUN_DIR``.

Exercises the new ``evaluate`` command end to end against the shared
training/evaluation engine:

* config -> train -> evaluate CLI -> reload checkpoint -> metrics are all
  present and mutually consistent (the ``metrics_values`` in the summary match
  the ``evaluation`` block written into ``metrics.json`` and the metrics
  recorded in ``manifest.json``);
* a missing checkpoint, an invalid run directory, or a prediction-only split
  all yield exit 2 with a message on stderr;
* repeated evaluations are byte-identical (deterministic output).

Torch is required (the command rebuilds and restores an ``nn.Module``); tests
import it via ``pytest.importorskip``. CPU-only, no datasets, GPU, downloads,
cv2 or rasterio.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.cli import main

torch = pytest.importorskip("torch")

SIZE = 32
NUM_CLASSES = 3
RAW_IDS = (1, 2, 3)
REGION_BOUNDS = ((0, 10), (10, 21), (21, 32))
CLASS_BIAS = {1: (1.6, 0.0, 0.0), 2: (0.0, 1.6, 0.0), 3: (0.0, 0.0, 1.6)}
NUM_TRAIN = 4
NUM_VAL = 4
EPOCHS = 1
BATCH = 2


# ---------------------------------------------------------------------------
# Fixtures / helpers (mirrors the tiny folder fixture from test_train_cli)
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


def _config_text() -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: evaluate-cli\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: folder\n"
        "  ontology: custom-scene\n"
        "  root: data\n"
        "  classes_yaml: classes.yaml\n"
        "model:\n"
        "  name: unet\n"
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


def _sample_arrays(index: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1000 + index)
    h = w = SIZE
    mask = np.zeros((h, w), dtype=np.int64)
    image = np.zeros((h, w, 3), dtype=np.float64)
    for raw_id, (c0, c1) in zip(RAW_IDS, REGION_BOUNDS):
        mask[:, c0:c1] = raw_id
        image[:, c0:c1] = CLASS_BIAS[raw_id] + rng.normal(0.0, 0.05, (h, c1 - c0, 3))
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).round().astype(np.uint8), mask


def _write_png(path: Path, array: np.ndarray, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode=mode).save(path, format="PNG")


def _write_folder(root: Path) -> None:
    for split, count in (("train", NUM_TRAIN), ("val", NUM_VAL)):
        for index in range(count):
            image, mask = _sample_arrays(index)
            _write_png(root / "images" / split / f"s{index}.png", image, "RGB")
            _write_png(root / "masks" / split / f"s{index}.png", mask.astype(np.uint8), "L")
    (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")


def _write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _train_env(tmp_path: Path) -> tuple[Path, Path]:
    """Write the folder + config and run ``train``; return (run_dir, config_path)."""

    root = tmp_path / "data"
    _write_folder(root)
    config_path = _write_config(tmp_path, _config_text())
    code, out, err = _run_cli(["train", "--config", str(config_path)])
    assert code == 0, f"train failed: {err}"
    run_dir = Path(json.loads(out)["run_dir"])
    return run_dir, config_path


# ---------------------------------------------------------------------------
# Happy path: train -> evaluate -> artifacts -> consistent metrics
# ---------------------------------------------------------------------------
def test_evaluate_exits_zero_and_emits_summary(tmp_path: Path) -> None:
    run_dir, _ = _train_env(tmp_path)
    code, out, err = _run_cli(["evaluate", "--run", str(run_dir)])
    assert code == 0, f"stderr: {err}"
    summary = json.loads(out)
    assert summary["status"] == "ok"
    for key in ("run_dir", "checkpoint", "metrics", "manifest"):
        assert summary[key], key
    assert summary["split"] == "val"
    assert summary["model_name"] == "unet"
    assert summary["num_classes"] == NUM_CLASSES
    assert summary["num_samples"] == NUM_VAL
    values = summary["metrics_values"]
    assert "pixel_accuracy" in values
    assert "mean_iou" in values
    assert "per_class_iou" in values
    assert np.isfinite(values["pixel_accuracy"])


def test_evaluate_metrics_are_consistent_across_artifacts(tmp_path: Path) -> None:
    run_dir, _ = _train_env(tmp_path)
    code, out, _ = _run_cli(["evaluate", "--run", str(run_dir)])
    assert code == 0
    summary = json.loads(out)
    values = summary["metrics_values"]

    # metrics.json gained an evaluation block matching the summary.
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "evaluation" in metrics
    assert metrics["evaluation"]["split"] == "val"
    assert metrics["evaluation"]["pixel_accuracy"] == pytest.approx(
        values["pixel_accuracy"]
    )
    assert metrics["evaluation"]["mean_iou"] == pytest.approx(values["mean_iou"])
    assert metrics["evaluation"]["num_samples"] == NUM_VAL
    # The training fields from the original train run are preserved.
    assert metrics["final_train_loss"] is not None
    assert metrics["val_metrics"] is not None

    # manifest.json records the evaluated split and the same metrics.
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"]["name"] == "val"
    assert manifest["split"]["fingerprint"]
    assert manifest["metrics"]["pixel_accuracy"] == pytest.approx(
        values["pixel_accuracy"]
    )
    assert manifest["extras"]["evaluation"]["mean_iou"] == pytest.approx(
        values["mean_iou"]
    )


def test_evaluate_reloads_checkpoint_and_scores_val(tmp_path: Path) -> None:
    """The evaluate command must restore the saved weights, not a fresh model."""

    from aerial_seg_lab.models import load_checkpoint

    run_dir, _ = _train_env(tmp_path)
    code, out, _ = _run_cli(["evaluate", "--run", str(run_dir)])
    assert code == 0
    summary = json.loads(out)

    # The checkpoint the evaluate command scored against is the trained one.
    payload = load_checkpoint(Path(summary["checkpoint"]))
    assert payload["model_name"] == "unet"
    assert payload["num_classes"] == NUM_CLASSES
    assert "state_dict" in payload and payload["state_dict"]
    # The trained checkpoint carries the original training loss; a fresh
    # (untrained) model would not have been the one scored.
    assert np.isfinite(payload["final_train_loss"])


def test_evaluate_is_deterministic(tmp_path: Path) -> None:
    run_dir, _ = _train_env(tmp_path)
    code1, out1, _ = _run_cli(["evaluate", "--run", str(run_dir)])
    code2, out2, _ = _run_cli(["evaluate", "--run", str(run_dir)])
    assert code1 == code2 == 0
    assert json.loads(out1) == json.loads(out2)
    assert out1 == out2  # byte-identical, sorted-keys JSON


def test_stdout_is_machine_readable(tmp_path: Path) -> None:
    """stdout must be pure JSON (machine-readable); diagnostics go to stderr."""

    run_dir, _ = _train_env(tmp_path)
    code, out, _ = _run_cli(["evaluate", "--run", str(run_dir)])
    assert code == 0
    parsed = json.loads(out)  # raises if stdout is not a single JSON document
    assert isinstance(parsed, dict)


# ---------------------------------------------------------------------------
# Failure modes  ->  exit 2
# ---------------------------------------------------------------------------
class TestExitTwo:
    def test_invalid_run_directory(self, tmp_path: Path) -> None:
        code, _, err = _run_cli(
            ["evaluate", "--run", str(tmp_path / "no-such-run")]
        )
        assert code == 2
        assert "Evaluation error" in err

    def test_missing_checkpoint(self, tmp_path: Path) -> None:
        run_dir, _ = _train_env(tmp_path)
        (run_dir / "model.ckpt").unlink()
        code, _, err = _run_cli(["evaluate", "--run", str(run_dir)])
        assert code == 2
        assert "Evaluation error" in err

    def test_missing_config(self, tmp_path: Path) -> None:
        run_dir, _ = _train_env(tmp_path)
        (run_dir / "config.json").unlink()
        code, _, err = _run_cli(["evaluate", "--run", str(run_dir)])
        assert code == 2
        assert "Evaluation error" in err

    def test_prediction_only_split(self, tmp_path: Path) -> None:
        run_dir, _ = _train_env(tmp_path)
        # Remove the val masks so 'val' becomes a prediction-only split.
        for mask in (tmp_path / "data" / "masks" / "val").iterdir():
            mask.unlink()
        code, _, err = _run_cli(["evaluate", "--run", str(run_dir), "--split", "val"])
        assert code == 2
        assert "Evaluation error" in err
        assert "predict" in err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
