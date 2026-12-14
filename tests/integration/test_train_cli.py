"""CLI workflow: ``aerial-seg train --config CONFIG``.

Exercises the new ``train`` command end to end against the *existing* shared
training engine (``aerial_seg_lab.models.train``) and the tiny synthetic folder
dataset:

* a valid folder config yields exit 0 and a deterministic, machine-readable JSON
  run summary carrying the run dir, checkpoint, metrics and manifest paths;
* config -> CLI -> training -> checkpoint -> manifest -> metrics are all present
  and mutually consistent;
* an invalid config (unresolvable classes.yaml, missing root, bad ontology),
  an unsupported adapter, an invalid folder (pairing / label), or an unknown
  model all yield exit 2 with a message on stderr;
* repeated runs are byte-identical (deterministic output);
* the existing ``doctor`` / ``ontology`` / ``config validate`` /
  ``data validate`` commands and their exit codes are preserved.

Torch is required (the command trains an ``nn.Module``); tests import it via
``pytest.importorskip``. CPU-only, no datasets, GPU, downloads, cv2 or rasterio.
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
# Fixtures / helpers (mirrors the proven tiny folder fixture)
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


def _config_text(model_name: str = "unet") -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: train-cli\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: folder\n"
        "  ontology: custom-scene\n"
        "  root: data\n"
        "  classes_yaml: classes.yaml\n"
        "model:\n"
        f"  name: {model_name}\n"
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


def _flair_config_text() -> str:
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: train-cli-flair\n"
        "  seed: 7\n"
        "data:\n"
        "  adapter: flair\n"
        "  ontology: flair-12\n"
        "  root: data\n"
        "  train_csv: train.csv\n"
        "  val_csv: val.csv\n"
        "model:\n"
        "  name: unet\n"
        "  backend: smp\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 1\n"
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


def _write_image(path: Path) -> None:
    image, _ = _sample_arrays(0)
    _write_png(path, image, "RGB")


def _write_mask(path: Path, values: np.ndarray | int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype=np.uint8)
    if arr.ndim < 2:
        arr = np.full((SIZE, SIZE), arr.item(), dtype=np.uint8)
    _write_png(path, arr, "L")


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


def _valid_env(tmp_path: Path, model_name: str = "unet"):
    root = tmp_path / "data"
    _write_folder(root)
    config_path = _write_config(tmp_path, _config_text(model_name))
    return root, config_path


# ---------------------------------------------------------------------------
# Happy path: config -> CLI -> training -> artifacts -> summary
# ---------------------------------------------------------------------------
def test_train_exits_zero_and_emits_summary(tmp_path: Path) -> None:
    _, config_path = _valid_env(tmp_path)
    code, out, err = _run_cli(["train", "--config", str(config_path)])
    assert code == 0, f"stderr: {err}"
    summary = json.loads(out)
    assert summary["status"] == "ok"
    # The four required artifact paths are present.
    for key in ("run_dir", "checkpoint", "metrics", "manifest"):
        assert summary[key], key
    # The engine's provenance is surfaced.
    assert summary["model_name"] == "unet"
    assert summary["num_classes"] == NUM_CLASSES
    assert summary["device"] == "cpu"
    assert summary["seed"] == 7
    assert summary["val_metrics"] is not None
    assert np.isfinite(summary["final_train_loss"])


def test_artifacts_exist_and_are_consistent(tmp_path: Path) -> None:
    _, config_path = _valid_env(tmp_path)
    code, out, _ = _run_cli(["train", "--config", str(config_path)])
    assert code == 0
    summary = json.loads(out)

    run_dir = Path(summary["run_dir"])
    assert run_dir.is_dir()
    for key in ("config", "metrics", "checkpoint", "manifest"):
        assert Path(summary[key]).is_file(), key
    # Each artifact lives inside the run dir.
    for key in ("config", "metrics", "checkpoint", "manifest"):
        assert str(Path(summary[key])).startswith(str(run_dir)), key

    # metrics.json carries the same val metrics as the summary.
    metrics = json.loads(Path(summary["metrics"]).read_text(encoding="utf-8"))
    assert metrics["val_metrics"]["pixel_accuracy"] == pytest.approx(
        summary["val_metrics"]["pixel_accuracy"]
    )
    assert metrics["epochs"] == EPOCHS

    # manifest.json records the ontology class count and the model.
    manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
    assert manifest["ontology"]["num_classes"] == NUM_CLASSES
    assert manifest["extras"]["model_name"] == "unet"

    # resolved config.json records the ontology-derived channel count.
    resolved = json.loads(Path(summary["config"]).read_text(encoding="utf-8"))
    assert resolved["num_classes"] == NUM_CLASSES


def test_checkpoint_is_loadable_and_well_formed(tmp_path: Path) -> None:
    from aerial_seg_lab.models import load_checkpoint

    _, config_path = _valid_env(tmp_path)
    code, out, _ = _run_cli(["train", "--config", str(config_path)])
    assert code == 0
    summary = json.loads(out)
    payload = load_checkpoint(Path(summary["checkpoint"]))
    assert payload["num_classes"] == NUM_CLASSES
    assert payload["model_name"] == "unet"
    assert "state_dict" in payload and payload["state_dict"]


def test_summary_is_deterministic(tmp_path: Path) -> None:
    _, config_path = _valid_env(tmp_path)
    code1, out1, _ = _run_cli(["train", "--config", str(config_path)])
    code2, out2, _ = _run_cli(["train", "--config", str(config_path)])
    assert code1 == code2 == 0
    assert json.loads(out1) == json.loads(out2)
    assert out1 == out2  # byte-identical, sorted-keys JSON


def test_machine_readable_stdout(tmp_path: Path) -> None:
    """stdout must be pure JSON (machine-readable); diagnostics go to stderr."""

    _, config_path = _valid_env(tmp_path)
    code, out, _ = _run_cli(["train", "--config", str(config_path)])
    assert code == 0
    parsed = json.loads(out)  # raises if stdout is not a single JSON document
    assert isinstance(parsed, dict)


# ---------------------------------------------------------------------------
# Invalid config / adapter / data / model  ->  exit 2
# ---------------------------------------------------------------------------
class TestExitTwo:
    def test_missing_config_file(self, tmp_path: Path) -> None:
        code, _, err = _run_cli(["train", "--config", str(tmp_path / "nope.yaml")])
        assert code == 2
        assert "Configuration error" in err

    def test_missing_classes_yaml_file(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _write_folder(root)
        (root / "classes.yaml").unlink()  # referenced by the config but absent
        config_path = _write_config(tmp_path, _config_text())
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "Configuration error" in err

    def test_invalid_ontology(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _write_folder(root)
        (root / "classes.yaml").write_text(
            "name: bad\n"
            "classes:\n"
            "  - raw_id: 1\n"
            "    train_id: 0\n"
            "    name: a\n"
            "  - raw_id: 2\n"
            "    train_id: 5\n"
            "    name: b\n",
            encoding="utf-8",
        )
        config_path = _write_config(tmp_path, _config_text())
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "Configuration error" in err

    def test_missing_root(self, tmp_path: Path) -> None:
        # classes.yaml exists but there is no images/ tree.
        (tmp_path / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(
            tmp_path, _config_text().replace("classes.yaml", "../classes.yaml")
        )
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "Configuration error" in err

    def test_unsupported_adapter(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "train.csv").write_text("a\n", encoding="utf-8")
        (root / "val.csv").write_text("a\n", encoding="utf-8")
        config_path = _write_config(tmp_path, _flair_config_text())
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "folder" in err

    def test_invalid_folder_pairing_error(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _write_folder(root)
        # An orphan image (no matching mask) makes the train split invalid.
        _write_image(root / "images" / "train" / "orphan.png")
        config_path = _write_config(tmp_path, _config_text())
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "Training error" in err

    def test_invalid_folder_label_error(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _write_folder(root)
        # Overwrite an existing sample's mask with an undeclared raw id.
        _write_mask(root / "masks" / "train" / "s0.png", np.full((SIZE, SIZE), 99))
        config_path = _write_config(tmp_path, _config_text())
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "Training error" in err

    def test_unsupported_model_name(self, tmp_path: Path) -> None:
        _, config_path = _valid_env(tmp_path, model_name="does-not-exist")
        code, _, err = _run_cli(["train", "--config", str(config_path)])
        assert code == 2
        assert "Training error" in err


# ---------------------------------------------------------------------------
# Existing commands and exit codes preserved
# ---------------------------------------------------------------------------
class TestExistingCommandsUnchanged:
    def test_doctor_still_works(self) -> None:
        code, out, _ = _run_cli(["doctor", "--json"])
        assert code == 0
        report = json.loads(out)
        assert "python_version" in report

    def test_ontology_show_still_works(self) -> None:
        code, out, _ = _run_cli(["ontology", "show", "flair-12"])
        assert code == 0
        report = json.loads(out)
        assert report["classes"][0]["raw_id"] == 1

    def test_config_validate_still_works(self, tmp_path: Path) -> None:
        _, config_path = _valid_env(tmp_path)
        code, out, _ = _run_cli(["config", "validate", str(config_path)])
        assert code == 0
        report = json.loads(out)
        assert report["num_classes"] == NUM_CLASSES

    def test_data_validate_still_works(self, tmp_path: Path) -> None:
        _, config_path = _valid_env(tmp_path)
        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])
        assert code == 0
        report = json.loads(out)
        assert report["ok"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
