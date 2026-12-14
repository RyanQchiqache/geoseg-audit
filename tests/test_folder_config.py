"""Configuration / schema support for the ``folder`` adapter.

These tests exercise ``load_experiment_config`` for the new ``folder`` adapter
and verify that:

* a valid folder configuration resolves (lazily) into a custom ontology built
  from ``data.classes_yaml`` and derives ``num_classes`` from it;
* a missing ``classes.yaml`` (absent key or absent file) is a config error;
* an invalid ontology (non-contiguous train IDs) is a config error;
* missing folder root / split structure is a config error under ``check_paths``;
* a prediction-only folder (images without masks) still configures cleanly and
  the folder adapter reports the split as prediction-only;
* the existing FLAIR and SkyScapes adapters behave exactly as before.

All fixtures are synthetic: classes files are plain YAML and folders use real
PNG images/masks written to ``tmp_path``. No torch/cv2/rasterio is required.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.config import ConfigError, load_experiment_config
from aerial_seg_lab.data import (
    LabelOntology,
    FolderAdapter,
    SPLIT_ROLE_PREDICTION,
)


H, W = 4, 5


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def _classes_yaml_text(name: str = "custom-scene", n_classes: int = 3) -> str:
    """A valid classes file with ``n_classes`` contiguous classes (raw 1..n)."""

    lines = [f"name: {name}", "ignore_index: 255", "classes:"]
    for index in range(n_classes):
        lines.append(f"  - raw_id: {index + 1}")
        lines.append(f"    train_id: {index}")
        lines.append(f"    name: class_{index}")
        lines.append(f"    color: [10, {10 + index}, {20 + index}]")
    return "\n".join(lines) + "\n"


def _invalid_classes_yaml_text() -> str:
    """Non-contiguous train IDs -> rejected by LabelOntology."""

    return (
        "name: bad\n"
        "classes:\n"
        "  - raw_id: 1\n"
        "    train_id: 0\n"
        "    name: a\n"
        "  - raw_id: 2\n"
        "    train_id: 5\n"
        "    name: b\n"
    )


def _config_text(*, adapter: str, ontology: str, root: str = "data",
                 classes_yaml: str | None = None, extra_data: str = "") -> str:
    data_block = (
        f"  adapter: {adapter}\n"
        f"  ontology: {ontology}\n"
        f"  root: {root}\n"
    )
    if classes_yaml is not None:
        data_block += f"  classes_yaml: {classes_yaml}\n"
    data_block += extra_data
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


def _png_rgb() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, size=(H, W, 3), dtype=np.uint8)


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_png_rgb(), mode="RGB").save(path, format="PNG")


def _write_mask(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((H, W), 1, dtype=np.uint8), mode="L").save(path, format="PNG")


def _make_folder(root: Path, *, masked_splits: tuple[str, ...] = ("train", "val"),
                 image_splits: tuple[str, ...] = ("train", "val")) -> None:
    """Create a folder dataset: images for every split, masks for ``masked_splits``."""

    for split in image_splits:
        _write_image(root / "images" / split / "a.png")
    for split in masked_splits:
        _write_mask(root / "masks" / split / "a.png")


def _folder_data_dir(tmp_path: Path, *, classes_yaml: bool = True,
                     n_classes: int = 3, masked: tuple[str, ...] = ("train", "val"),
                     classes_text: str | None = None) -> Path:
    """Materialise a synthetic dataset root (``data``) under ``tmp_path``."""

    root = tmp_path / "data"
    _make_folder(root, masked_splits=masked)
    if classes_yaml:
        (root / "classes.yaml").write_text(
            classes_text if classes_text is not None else _classes_yaml_text(n_classes=n_classes),
            encoding="utf-8",
        )
    return root


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------
class TestValidFolderConfig:
    def test_loads_folder_config_and_resolves_custom_ontology(self, tmp_path: Path) -> None:
        _folder_data_dir(tmp_path, n_classes=3)
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        config = load_experiment_config(path)

        assert config.data.adapter == "folder"
        assert config.data.classes_yaml == tmp_path / "data" / "classes.yaml"
        ontology = config.ontology
        assert isinstance(ontology, LabelOntology)
        assert ontology.name == "custom-scene"
        assert ontology.num_classes == 3
        assert ontology.train_id_to_name == {0: "class_0", 1: "class_1", 2: "class_2"}

    def test_as_dict_serialises_classes_yaml(self, tmp_path: Path) -> None:
        _folder_data_dir(tmp_path, n_classes=3)
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        data_dict = load_experiment_config(path).as_dict()["data"]

        assert data_dict["adapter"] == "folder"
        assert data_dict["classes_yaml"] == str(tmp_path / "data" / "classes.yaml")

    def test_check_paths_accepts_present_folder(self, tmp_path: Path) -> None:
        _folder_data_dir(tmp_path)
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        config = load_experiment_config(path, check_paths=True)

        assert config.data.adapter == "folder"


class TestDerivedNumClasses:
    @pytest.mark.parametrize("n_classes,expected", [(1, 1), (3, 3), (7, 7)])
    def test_num_classes_follows_custom_ontology(self, tmp_path: Path, n_classes: int, expected: int) -> None:
        _folder_data_dir(tmp_path, n_classes=n_classes)
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        config = load_experiment_config(path)

        assert config.num_classes == expected
        assert config.ontology.num_classes == expected
        assert sorted(config.ontology.raw_to_train) == list(range(1, expected + 1))

    def test_folder_decoupled_from_builtin_ontology_name(self, tmp_path: Path) -> None:
        # ``ontology`` is a required string slot, but the effective label space
        # comes from classes.yaml -- a 2-class file yields 2 even when the
        # declared name is a built-in (flair-12).
        _folder_data_dir(tmp_path, n_classes=2)
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="flair-12", classes_yaml="classes.yaml"),
        )

        config = load_experiment_config(path)

        assert config.data.ontology == "flair-12"
        assert config.num_classes == 2


# ---------------------------------------------------------------------------
# Missing / invalid classes.yaml
# ---------------------------------------------------------------------------
class TestClassesYamlErrors:
    def test_missing_classes_yaml_key_rejected(self, tmp_path: Path) -> None:
        _folder_data_dir(tmp_path)
        path = _write_config(tmp_path, _config_text(adapter="folder", ontology="custom-scene"))

        with pytest.raises(ConfigError, match="data.classes_yaml is required"):
            load_experiment_config(path)

    def test_missing_classes_yaml_file_rejected(self, tmp_path: Path) -> None:
        _folder_data_dir(tmp_path, classes_yaml=False)
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        with pytest.raises(ConfigError, match="cannot resolve data.classes_yaml"):
            load_experiment_config(path)

    def test_invalid_ontology_rejected(self, tmp_path: Path) -> None:
        _folder_data_dir(tmp_path, classes_text=_invalid_classes_yaml_text())
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        with pytest.raises(ConfigError, match="cannot resolve data.classes_yaml"):
            load_experiment_config(path)

    def test_invalid_ontology_error_wraps_loader(self, tmp_path: Path) -> None:
        # The underlying ClassesFileError/ValueError is normalised into a
        # ConfigError at the configuration boundary.
        _folder_data_dir(tmp_path, classes_text=_invalid_classes_yaml_text())
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        with pytest.raises(ConfigError) as exc_info:
            load_experiment_config(path)

        assert isinstance(exc_info.value, ConfigError)
        assert not isinstance(exc_info.value, KeyError)


# ---------------------------------------------------------------------------
# Missing folder root / split structure
# ---------------------------------------------------------------------------
class TestFolderPathErrors:
    def test_missing_root_rejected(self, tmp_path: Path) -> None:
        # No ``data`` directory at all; classes.yaml lives elsewhere.
        (tmp_path / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        path = _write_config(
            tmp_path,
            _config_text(
                adapter="folder", ontology="custom-scene",
                root="data", classes_yaml="../classes.yaml",
            ),
        )

        with pytest.raises(ConfigError, match="Required data paths do not exist"):
            load_experiment_config(path, check_paths=True)

    def test_root_without_images_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        with pytest.raises(ConfigError, match="Required data paths do not exist"):
            load_experiment_config(path, check_paths=True)

    def test_empty_images_tree_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        (root / "images").mkdir(parents=True)  # images/ exists but holds no splits
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        with pytest.raises(ConfigError, match="Required data paths do not exist"):
            load_experiment_config(path, check_paths=True)


# ---------------------------------------------------------------------------
# Prediction-only split
# ---------------------------------------------------------------------------
class TestPredictionOnlySplit:
    def test_folder_without_masks_configures_cleanly(self, tmp_path: Path) -> None:
        # Images for train+val, but NO masks directory -> every split is
        # prediction-only and the config must still validate.
        root = tmp_path / "data"
        _make_folder(root, masked_splits=(), image_splits=("train", "val"))
        (root / "classes.yaml").write_text(_classes_yaml_text(n_classes=3), encoding="utf-8")
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        config = load_experiment_config(path, check_paths=True)
        assert config.num_classes == 3

        adapter = FolderAdapter(config.data.root, config.ontology, splits=("train", "val"))
        report = adapter.report()
        for name in ("train", "val"):
            assert report.split(name).is_labeled is False
            assert report.split(name).role == SPLIT_ROLE_PREDICTION

    def test_partially_masked_folder_marks_only_unmasked_split_prediction(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root, masked_splits=("train",), image_splits=("train", "val"))
        (root / "classes.yaml").write_text(_classes_yaml_text(n_classes=3), encoding="utf-8")
        path = _write_config(
            tmp_path,
            _config_text(adapter="folder", ontology="custom-scene", classes_yaml="classes.yaml"),
        )

        config = load_experiment_config(path, check_paths=True)
        adapter = FolderAdapter(config.data.root, config.ontology, splits=("train", "val"))
        report = adapter.report()
        assert report.split("train").is_labeled is True
        assert report.split("val").is_labeled is False
        assert report.split("val").role == SPLIT_ROLE_PREDICTION


# ---------------------------------------------------------------------------
# Regression: existing adapters are unchanged
# ---------------------------------------------------------------------------
class TestExistingAdaptersRegression:
    def test_flair_still_loads_and_derives_twelve_classes(self, tmp_path: Path) -> None:
        path = _write_config(
            tmp_path,
            _config_text(
                adapter="flair", ontology="flair-12",
                extra_data="  train_csv: train.csv\n  val_csv: val.csv\n",
            ),
        )

        config = load_experiment_config(path)

        assert config.data.adapter == "flair"
        assert config.num_classes == 12
        assert config.ontology.name == "flair-12"
        assert config.data.classes_yaml is None

    def test_skyscapes_still_loads_and_derives_twenty_classes(self, tmp_path: Path) -> None:
        path = _write_config(
            tmp_path,
            _config_text(adapter="skyscapes", ontology="skyscapes-dense-20"),
        )

        config = load_experiment_config(path)

        assert config.data.adapter == "skyscapes"
        assert config.num_classes == 20
        assert config.ontology.name == "skyscapes-dense-20"
        assert config.data.classes_yaml is None

    def test_flair_ontology_mismatch_still_rejected(self, tmp_path: Path) -> None:
        path = _write_config(
            tmp_path,
            _config_text(
                adapter="flair", ontology="skyscapes-dense-20",
                extra_data="  train_csv: train.csv\n  val_csv: val.csv\n",
            ),
        )

        with pytest.raises(ConfigError, match="currently requires ontology"):
            load_experiment_config(path)

    def test_unknown_adapter_still_rejected(self, tmp_path: Path) -> None:
        path = _write_config(tmp_path, _config_text(adapter="tiff", ontology="flair-12"))

        with pytest.raises(ConfigError, match="data.adapter must be one of"):
            load_experiment_config(path)

    def test_flair_rejects_unknown_builtin_ontology(self, tmp_path: Path) -> None:
        path = _write_config(
            tmp_path,
            _config_text(
                adapter="flair", ontology="nope",
                extra_data="  train_csv: train.csv\n  val_csv: val.csv\n",
            ),
        )

        with pytest.raises(ConfigError, match="Unknown ontology"):
            load_experiment_config(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
