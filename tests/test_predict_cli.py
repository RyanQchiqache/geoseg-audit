"""CLI workflow: ``aerial-seg predict --checkpoint CKPT --input IMAGE --output DIR``.

Exercises the new ``predict`` command end to end against the shared
reconstruction path (``experiment_config_from_dict`` -> ``build_model`` ->
``restore_checkpoint``):

* a trained run + one unlabeled image produce a predicted mask (training-ID
  space), a colorised preview and a deterministic JSON summary, and exit 0;
* the prediction is made with the *trained* weights (it recovers the
  region->class mapping the model was trained on, not a fresh random net);
* the output shape matches the input image and the summary is complete and
  contains no ground-truth metrics (the input is never scored as labels);
* a missing/corrupt checkpoint, a missing input image, or an input whose
  channel count does not match the model all yield exit 2;
* repeated predictions are byte-identical (deterministic output).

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

# Per-column expected *training* ID for the synthetic scene. Each vertical
# region is biased toward one class, and the train_ids are 0..2 in region order,
# so the correct prediction for a pixel is simply the index of its region.
_EXPECTED_PER_COLUMN = np.empty(SIZE, dtype=np.int64)
for _train_id, (_c0, _c1) in enumerate(REGION_BOUNDS):
    _EXPECTED_PER_COLUMN[_c0:_c1] = _train_id
assert _EXPECTED_PER_COLUMN.shape == (SIZE,)


# ---------------------------------------------------------------------------
# Fixtures / helpers (mirrors the tiny folder fixture from test_evaluate_cli)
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
        "  name: predict-cli\n"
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
    """Write the folder + config, run ``train``; return (run_dir, checkpoint)."""

    root = tmp_path / "data"
    _write_folder(root)
    config_path = _write_config(tmp_path, _config_text())
    code, out, err = _run_cli(["train", "--config", str(config_path)])
    assert code == 0, f"train failed: {err}"
    run_dir = Path(json.loads(out)["run_dir"])
    return run_dir, run_dir / "model.ckpt"


def _predict_argv(checkpoint: Path, input_image: Path, output_dir: Path) -> list[str]:
    return [
        "predict",
        "--checkpoint", str(checkpoint),
        "--input", str(input_image),
        "--output", str(output_dir),
    ]


# ---------------------------------------------------------------------------
# Happy path: predict -> artifacts -> complete, ground-truth-free summary
# ---------------------------------------------------------------------------
def test_predict_exits_zero_and_writes_artifacts(tmp_path: Path) -> None:
    run_dir, checkpoint = _train_env(tmp_path)
    image, _ = _sample_arrays(0)
    input_image = tmp_path / "pred_input.png"
    _write_png(input_image, image, "RGB")
    out_dir = tmp_path / "out"

    code, out, err = _run_cli(_predict_argv(checkpoint, input_image, out_dir))
    assert code == 0, f"stderr: {err}"
    summary = json.loads(out)
    assert summary["status"] == "ok"
    assert summary["model_name"] == "unet"
    assert summary["num_classes"] == NUM_CLASSES
    assert summary["in_channels"] == 3
    assert Path(summary["mask_path"]).is_file()
    assert Path(summary["preview_path"]).is_file()
    assert Path(summary["summary"]).is_file()


def test_predict_summary_is_complete_and_has_no_ground_truth(tmp_path: Path) -> None:
    run_dir, checkpoint = _train_env(tmp_path)
    image, _ = _sample_arrays(0)
    input_image = tmp_path / "pred_input.png"
    _write_png(input_image, image, "RGB")
    out_dir = tmp_path / "out"

    code, out, _ = _run_cli(_predict_argv(checkpoint, input_image, out_dir))
    assert code == 0
    summary = json.loads(out)
    # Input / output / model / ontology / artifact paths are all recorded.
    for key in (
        "input_image",
        "output_dir",
        "run_dir",
        "checkpoint",
        "config",
        "model_name",
        "num_classes",
        "image_shape",
        "mask_path",
        "preview_path",
        "summary",
    ):
        assert key in summary, key
    assert summary["image_shape"] == [SIZE, SIZE, 3]

    # The input is a *prediction* sample: it is never scored as ground truth,
    # so no metrics (pixel_accuracy / mean_iou) are computed or recorded.
    on_disk = json.loads((out_dir / "prediction.json").read_text(encoding="utf-8"))
    assert "pixel_accuracy" not in on_disk
    assert "mean_iou" not in on_disk
    assert on_disk["mask_id_space"] == "train"
    # The on-disk summary is the same document that was printed.
    assert on_disk["status"] == "ok"


def test_predict_reload_trained_checkpoint(tmp_path: Path) -> None:
    """The prediction must be made with the trained weights, not a fresh net."""

    from aerial_seg_lab.models import load_checkpoint
    from aerial_seg_lab.config.schema import experiment_config_from_dict

    run_dir, checkpoint = _train_env(tmp_path)
    image, _ = _sample_arrays(0)
    input_image = tmp_path / "pred_input.png"
    _write_png(input_image, image, "RGB")
    out_dir = tmp_path / "out"
    code, _, err = _run_cli(_predict_argv(checkpoint, input_image, out_dir))
    assert code == 0, f"stderr: {err}"

    with Image.open(out_dir / "prediction.png") as saved:
        prediction = np.asarray(saved, dtype=np.int64)

    expected = _EXPECTED_PER_COLUMN[None, :].repeat(SIZE, axis=0)
    # Each region was biased toward its own class; the trained model should
    # recover that mapping (a fresh random net would be near-uniform).
    assert np.mean(prediction == expected) > 0.5

    # And the checkpoint that was scored is the trained one (carries the loss).
    payload = load_checkpoint(Path(checkpoint))
    assert np.isfinite(payload["final_train_loss"])
    assert payload["num_classes"] == NUM_CLASSES
    # The reconstructed config matches the model's class count.
    config_payload = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert experiment_config_from_dict(
        config_payload, source_path=run_dir / "config.json"
    ).num_classes == NUM_CLASSES


def test_predict_output_shape_matches_input(tmp_path: Path) -> None:
    run_dir, checkpoint = _train_env(tmp_path)
    image, _ = _sample_arrays(0)
    input_image = tmp_path / "pred_input.png"
    _write_png(input_image, image, "RGB")
    out_dir = tmp_path / "out"
    code, out, _ = _run_cli(_predict_argv(checkpoint, input_image, out_dir))
    assert code == 0
    summary = json.loads(out)

    with Image.open(summary["mask_path"]) as saved:
        mask = np.asarray(saved)
    assert mask.shape == (SIZE, SIZE)
    # Predictions are training IDs: a value in [0, num_classes).
    assert mask.min() >= 0
    assert mask.max() < NUM_CLASSES
    # The colorised preview has the same spatial shape, three channels.
    with Image.open(summary["preview_path"]) as preview:
        rgb = np.asarray(preview)
    assert rgb.shape == (SIZE, SIZE, 3)
    # The on-disk summary records the prediction (H, W) shape.
    on_disk = json.loads(Path(summary["summary"]).read_text(encoding="utf-8"))
    assert on_disk["prediction_shape"] == [SIZE, SIZE]


# ---------------------------------------------------------------------------
# Failure modes  ->  exit 2
# ---------------------------------------------------------------------------
class TestExitTwo:
    def test_invalid_input_image(self, tmp_path: Path) -> None:
        run_dir, checkpoint = _train_env(tmp_path)
        code, _, err = _run_cli(
            _predict_argv(checkpoint, tmp_path / "no-such-image.png", tmp_path / "out")
        )
        assert code == 2
        assert "Prediction error" in err

    def test_missing_checkpoint(self, tmp_path: Path) -> None:
        run_dir, checkpoint = _train_env(tmp_path)
        checkpoint.unlink()
        image, _ = _sample_arrays(0)
        input_image = tmp_path / "pred_input.png"
        _write_png(input_image, image, "RGB")
        code, _, err = _run_cli(_predict_argv(checkpoint, input_image, tmp_path / "out"))
        assert code == 2
        assert "Prediction error" in err

    def test_corrupt_checkpoint(self, tmp_path: Path) -> None:
        run_dir, checkpoint = _train_env(tmp_path)
        checkpoint.write_bytes(b"this is not a torch checkpoint")
        image, _ = _sample_arrays(0)
        input_image = tmp_path / "pred_input.png"
        _write_png(input_image, image, "RGB")
        code, _, err = _run_cli(_predict_argv(checkpoint, input_image, tmp_path / "out"))
        assert code == 2
        assert "Prediction error" in err

    def test_incompatible_input_channels(self, tmp_path: Path) -> None:
        """A run whose model expects a different channel count must be rejected."""

        from aerial_seg_lab.config.schema import experiment_config_from_dict
        from aerial_seg_lab.models import build_model, save_checkpoint

        run_dir = tmp_path / "one_channel_run"
        run_dir.mkdir(parents=True)
        payload = {
            "schema_version": 1,
            "project": {"name": "predict-inc", "seed": 7},
            "data": {
                "adapter": "flair",
                "ontology": "flair-12",
                "root": str(tmp_path / "data"),
                "train_csv": None,
                "val_csv": None,
                "test_csv": None,
                "classes_yaml": None,
            },
            "model": {
                "name": "unet",
                "backend": "smp",
                "encoder_name": None,
                "encoder_weights": None,
                "in_channels": 1,
            },
            "training": {
                "batch_size": 2,
                "epochs": 1,
                "learning_rate": 0.01,
                "num_workers": 0,
                "device": "cpu",
            },
            "output": {"root": str(tmp_path / "artifacts")},
        }
        config = experiment_config_from_dict(payload, source_path=run_dir / "config.json")
        bundle = build_model(config)
        assert bundle.in_channels == 1
        save_checkpoint(
            bundle,
            run_dir / "model.ckpt",
            seed=7,
            device="cpu",
            final_train_loss=1.0,
            config=config.as_dict(),
        )
        (run_dir / "config.json").write_text(
            json.dumps({**config.as_dict(), "num_classes": config.num_classes}),
            encoding="utf-8",
        )

        # A normal 3-channel input image is incompatible with a 1-channel model.
        image, _ = _sample_arrays(0)
        input_image = tmp_path / "pred_input.png"
        _write_png(input_image, image, "RGB")
        code, _, err = _run_cli(
            _predict_argv(run_dir / "model.ckpt", input_image, tmp_path / "out")
        )
        assert code == 2
        assert "channel" in err

    def test_invalid_output_path_parent(self, tmp_path: Path) -> None:
        """An output dir whose parent is an existing file cannot be created."""

        run_dir, checkpoint = _train_env(tmp_path)
        image, _ = _sample_arrays(0)
        input_image = tmp_path / "pred_input.png"
        _write_png(input_image, image, "RGB")
        blocking_file = tmp_path / "blocked"
        blocking_file.write_text("not a directory", encoding="utf-8")
        code, _, err = _run_cli(
            _predict_argv(checkpoint, input_image, blocking_file / "nested" / "out")
        )
        assert code == 2
        assert "Prediction error" in err


def test_predict_is_deterministic(tmp_path: Path) -> None:
    run_dir, checkpoint = _train_env(tmp_path)
    image, _ = _sample_arrays(0)
    input_image = tmp_path / "pred_input.png"
    _write_png(input_image, image, "RGB")

    # The same input, scored twice, must give the same prediction.
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    code_a, out1, _ = _run_cli(_predict_argv(checkpoint, input_image, out_a))
    code_b, out2, _ = _run_cli(_predict_argv(checkpoint, input_image, out_b))
    assert code_a == code_b == 0
    # The predicted mask bytes are identical across runs (the core determinism
    # guarantee: same weights + same input -> same argmax).
    assert (out_a / "prediction.png").read_bytes() == (out_b / "prediction.png").read_bytes()
    # The summaries match on every field except the paths that legitimately
    # differ because the two runs wrote to different output directories.
    a = json.loads(out1)
    b = json.loads(out2)
    path_keys = {"output_dir", "mask_path", "preview_path", "summary"}
    assert {k: v for k, v in a.items() if k not in path_keys} == {
        k: v for k, v in b.items() if k not in path_keys
    }

    # And into the *same* output dir, the run is byte-identical end to end.
    same_dir = tmp_path / "same"
    c1, s1, _ = _run_cli(_predict_argv(checkpoint, input_image, same_dir))
    c2, s2, _ = _run_cli(_predict_argv(checkpoint, input_image, same_dir))
    assert c1 == c2 == 0
    assert s1 == s2  # byte-identical, sorted-keys JSON


def test_stdout_is_machine_readable(tmp_path: Path) -> None:
    """stdout must be pure JSON (machine-readable); diagnostics go to stderr."""

    run_dir, checkpoint = _train_env(tmp_path)
    image, _ = _sample_arrays(0)
    input_image = tmp_path / "pred_input.png"
    _write_png(input_image, image, "RGB")
    code, out, _ = _run_cli(_predict_argv(checkpoint, input_image, tmp_path / "out"))
    assert code == 0
    parsed = json.loads(out)  # raises if stdout is not a single JSON document
    assert isinstance(parsed, dict)
    assert parsed["status"] == "ok"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
