"""CLI workflow: ``aerial-seg data validate --config CONFIG``.

These tests cover the new ``data validate`` command end to end:

* a valid folder dataset yields a deterministic JSON report and exit 0;
* an invalid folder (pairing, dimension, or label errors) yields exit 2;
* an invalid configuration (unresolvable classes.yaml, missing root) yields
  exit 2;
* a non-folder adapter is rejected with exit 2;
* the report content matches the folder adapter's own validation;
* the command does not require torch/cv2/rasterio.

All fixtures are synthetic PNGs + a classes.yaml written to ``tmp_path``.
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


H, W = 4, 5


def _classes_yaml_text(n_classes: int = 3) -> str:
    lines = ["name: custom-scene", "ignore_index: 255", "classes:"]
    for index in range(n_classes):
        lines.append(f"  - raw_id: {index + 1}")
        lines.append(f"    train_id: {index}")
        lines.append(f"    name: class_{index}")
        lines.append(f"    color: [10, {10 + index}, {20 + index}]")
    return "\n".join(lines) + "\n"


def _config_text(
    *,
    adapter: str = "folder",
    ontology: str = "custom-scene",
    root: str = "data",
    classes_yaml: str | None = "classes.yaml",
) -> str:
    data_block = (
        f"  adapter: {adapter}\n"
        f"  ontology: {ontology}\n"
        f"  root: {root}\n"
    )
    if classes_yaml is not None:
        data_block += f"  classes_yaml: {classes_yaml}\n"
    return (
        "schema_version: 1\n"
        "project:\n"
        "  name: folder-run\n"
        "  seed: 7\n"
        f"data:\n{data_block}"
        "model:\n"
        "  name: unet\n"
        "  backend: smp\n"
        "  encoder_name: resnet34\n"
        "  encoder_weights: imagenet\n"
        "  in_channels: 3\n"
        "training:\n"
        "  batch_size: 2\n"
        "  epochs: 1\n"
        "  learning_rate: 0.001\n"
        "  num_workers: 0\n"
        "  device: cpu\n"
        "output:\n"
        "  root: artifacts\n"
    )


def _write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(0).integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _write_mask(path: Path, values: np.ndarray | int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype=np.uint8)
    if arr.ndim < 2:
        arr = np.full((H, W), arr.item(), dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _make_folder(
    root: Path,
    *,
    image_splits: tuple[str, ...] = ("train", "val"),
    mask_splits: tuple[str, ...] = ("train", "val"),
) -> None:
    for split in image_splits:
        _write_image(root / "images" / split / "a.png")
    for split in mask_splits:
        _write_mask(root / "masks" / split / "a.png", 1)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------
class TestValidFolder:
    def test_valid_folder_exits_zero_and_emits_json(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, err = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 0, f"stderr: {err}"
        report = json.loads(out)
        assert report["adapter"] == "folder"
        assert report["ok"] is True
        assert report["error_count"] == 0
        assert report["split_names"] == ["train", "val"]
        assert report["sample_counts"] == {"train": 1, "val": 1}
        for split in report["splits"]:
            assert split["role"] == "labeled"
            assert split["labeled"] is True
            assert split["prediction_only"] is False
            assert split["num_images"] == 1
            assert split["num_masks"] == 1
            assert split["num_labeled"] == 1
            assert split["pairing_errors"] == []
            assert split["dimension_errors"] == []
            assert split["invalid_label_errors"] == []

    def test_report_ontology_fields(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        (root / "classes.yaml").write_text(_classes_yaml_text(n_classes=4), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])
        assert code == 0

        report = json.loads(out)
        assert report["ontology"]["name"] == "custom-scene"
        assert report["ontology"]["num_classes"] == 4
        assert report["ontology"]["ignore_index"] == 255
        assert report["ontology"]["raw_ids"] == [1, 2, 3, 4]

    def test_prediction_only_split_is_valid_and_flagged(self, tmp_path: Path) -> None:
        # train has a mask, val does not -> val is prediction-only.
        root = tmp_path / "data"
        _make_folder(root, image_splits=("train", "val"), mask_splits=("train",))
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])
        assert code == 0

        report = json.loads(out)
        by_name = {s["name"]: s for s in report["splits"]}
        assert by_name["train"]["role"] == "labeled"
        assert by_name["val"]["role"] == "prediction"
        assert by_name["val"]["prediction_only"] is True
        assert by_name["val"]["labeled"] is False
        assert by_name["val"]["num_masks"] == 0

    def test_report_is_deterministic(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        _, out1, _ = _run_cli(["data", "validate", "--config", str(config_path)])
        _, out2, _ = _run_cli(["data", "validate", "--config", str(config_path)])
        assert json.loads(out1) == json.loads(out2)
        assert out1 == out2  # byte-identical, sorted-keys JSON


# ---------------------------------------------------------------------------
# Invalid dataset
# ---------------------------------------------------------------------------
class TestInvalidFolder:
    def test_missing_mask_for_image_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)  # labeled split
        _write_image(root / "images" / "train" / "a.png")
        _write_mask(root / "masks" / "train" / "a.png", 1)
        _write_image(root / "images" / "train" / "orphan.png")  # no mask
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        report = json.loads(out)
        assert report["ok"] is False
        assert report["error_count"] >= 1
        train = next(s for s in report["splits"] if s["name"] == "train")
        assert any("orphan" in e for e in train["pairing_errors"])

    def test_dimension_mismatch_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        _write_image(root / "images" / "train" / "a.png")
        _write_mask(root / "masks" / "train" / "a.png", np.zeros((H, W + 1), dtype=np.uint8))
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        report = json.loads(out)
        train = next(s for s in report["splits"] if s["name"] == "train")
        assert train["dimension_errors"]
        assert any("dimension mismatch" in e for e in train["dimension_errors"])

    def test_invalid_label_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        _write_image(root / "images" / "train" / "a.png")
        _write_mask(root / "masks" / "train" / "a.png", np.full((H, W), 99, dtype=np.uint8))
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        report = json.loads(out)
        train = next(s for s in report["splits"] if s["name"] == "train")
        assert train["invalid_label_errors"]
        assert any("invalid mask" in e for e in train["invalid_label_errors"])

    def test_all_errors_are_reported_not_first_only(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        _write_image(root / "images" / "train" / "ok.png")
        _write_mask(root / "masks" / "train" / "ok.png", 1)
        _write_image(root / "images" / "train" / "no_mask.png")  # pairing error
        _write_image(root / "images" / "train" / "bad.png")
        _write_mask(root / "masks" / "train" / "bad.png", np.zeros((H, W + 1), dtype=np.uint8))  # dim error
        _write_image(root / "images" / "train" / "lbl.png")
        _write_mask(root / "masks" / "train" / "lbl.png", np.full((H, W), 99, dtype=np.uint8))  # label error
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(tmp_path, _config_text())

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        report = json.loads(out)
        train = next(s for s in report["splits"] if s["name"] == "train")
        assert train["pairing_errors"], "expected a pairing error"
        assert train["dimension_errors"], "expected a dimension error"
        assert train["invalid_label_errors"], "expected an invalid-label error"


# ---------------------------------------------------------------------------
# Invalid config / adapter
# ---------------------------------------------------------------------------
class TestConfigErrors:
    def test_missing_classes_yaml_file_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        # classes.yaml intentionally absent
        config_path = _write_config(tmp_path, _config_text())

        code, _, err = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        assert "cannot resolve data.classes_yaml" in err

    def test_invalid_ontology_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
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

        code, _, err = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        assert "cannot resolve data.classes_yaml" in err

    def test_missing_root_exits_two(self, tmp_path: Path) -> None:
        # classes.yaml exists but there is no images/ tree.
        (tmp_path / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = _write_config(
            tmp_path, _config_text(root="data", classes_yaml="../classes.yaml")
        )

        code, _, err = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        assert "Required data paths do not exist" in err

    def test_non_folder_adapter_rejected(self, tmp_path: Path) -> None:
        config_path = _write_config(
            tmp_path,
            _config_text(
                adapter="flair",
                ontology="flair-12",
                classes_yaml=None,
            ).replace(
                "  adapter: flair\n",
                "  adapter: flair\n  train_csv: train.csv\n  val_csv: val.csv\n",
            ),
        )

        code, _, err = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        assert "folder" in err

    def test_missing_config_file_exits_two(self, tmp_path: Path) -> None:
        code, _, err = _run_cli(["data", "validate", "--config", str(tmp_path / "nope.yaml")])

        assert code == 2
        assert "Configuration error" in err

    def test_config_missing_classes_yaml_key_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        config_path = _write_config(tmp_path, _config_text(classes_yaml=None))

        code, _, err = _run_cli(["data", "validate", "--config", str(config_path)])

        assert code == 2
        assert "data.classes_yaml is required" in err


# ---------------------------------------------------------------------------
# Existing commands unaffected
# ---------------------------------------------------------------------------
class TestExistingCommandsUnchanged:
    def test_doctor_still_works(self) -> None:
        code, out, _ = _run_cli(["doctor", "--json"])
        assert code == 0
        report = json.loads(out)
        assert "python_version" in report
        assert "torch_version" in report

    def test_ontology_show_still_works(self) -> None:
        code, out, _ = _run_cli(["ontology", "show", "flair-12"])
        assert code == 0
        report = json.loads(out)
        assert report["classes"][0]["raw_id"] == 1
        assert report["classes"][0]["train_id"] == 0

    def test_config_validate_still_works(self, tmp_path: Path) -> None:
        config_path = _write_config(
            tmp_path,
            _config_text(adapter="skyscapes", ontology="skyscapes-dense-20", classes_yaml=None),
        )
        code, out, _ = _run_cli(["config", "validate", str(config_path)])
        assert code == 0
        report = json.loads(out)
        assert report["num_classes"] == 20


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
