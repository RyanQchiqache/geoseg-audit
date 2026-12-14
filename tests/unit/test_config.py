import contextlib
import io
import tempfile
import textwrap
import unittest
from pathlib import Path

from aerial_seg_lab.cli import main
from aerial_seg_lab.config import ConfigError, load_experiment_config


VALID_FLAIR_CONFIG = """
schema_version: 1
project:
  name: test-run
  seed: 7
data:
  adapter: flair
  ontology: flair-12
  root: data
  train_csv: train.csv
  val_csv: val.csv
model:
  name: unet
  backend: smp
  encoder_name: resnet34
  encoder_weights: imagenet
  in_channels: 3
training:
  batch_size: 2
  epochs: 1
  learning_rate: 0.001
  num_workers: 0
  device: cpu
output:
  root: artifacts
"""


class ConfigSchemaTests(unittest.TestCase):
    def _write_config(self, root: Path, content: str = VALID_FLAIR_CONFIG) -> Path:
        path = root / "experiment.yaml"
        path.write_text(textwrap.dedent(content), encoding="utf-8")
        return path

    def test_loads_typed_config_and_derives_class_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = load_experiment_config(self._write_config(root))

            self.assertEqual(config.project.seed, 7)
            self.assertEqual(config.num_classes, 12)
            self.assertEqual(config.data.root, root / "data")
            self.assertEqual(config.data.train_csv, root / "data" / "train.csv")

    def test_path_check_accepts_present_flair_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "train.csv").write_text("image,mask\n", encoding="utf-8")
            (data / "val.csv").write_text("image,mask\n", encoding="utf-8")

            config = load_experiment_config(self._write_config(root), check_paths=True)

            self.assertEqual(config.data.adapter, "flair")

    def test_path_check_reports_all_missing_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_config(Path(directory))

            with self.assertRaisesRegex(ConfigError, "train.csv"):
                load_experiment_config(path, check_paths=True)

    def test_rejects_adapter_ontology_mismatch(self):
        invalid = VALID_FLAIR_CONFIG.replace("ontology: flair-12", "ontology: skyscapes-dense-20")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ConfigError, "currently requires ontology"):
                load_experiment_config(self._write_config(Path(directory), invalid))

    def test_rejects_unknown_keys(self):
        invalid = VALID_FLAIR_CONFIG.replace("  seed: 7", "  seed: 7\n  typo: true")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ConfigError, "Unknown keys in project"):
                load_experiment_config(self._write_config(Path(directory), invalid))

    def test_legacy_config_gets_migration_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ConfigError, "Legacy configs/config.yaml"):
                load_experiment_config(self._write_config(Path(directory), "project: {}"))

    def test_config_dict_round_trip_is_faithful(self):
        from aerial_seg_lab.config.schema import experiment_config_from_dict

        with tempfile.TemporaryDirectory() as directory:
            config = load_experiment_config(self._write_config(Path(directory)))
            payload = config.as_dict()
            rebuilt = experiment_config_from_dict(payload, source_path=config.source_path)

            self.assertEqual(rebuilt, config)
            self.assertEqual(rebuilt.num_classes, config.num_classes)

    def test_config_from_dict_rejects_unknown_version(self):
        from aerial_seg_lab.config.schema import experiment_config_from_dict

        with tempfile.TemporaryDirectory() as directory:
            config = load_experiment_config(self._write_config(Path(directory)))
            payload = {**config.as_dict(), "schema_version": 99}
            with self.assertRaisesRegex(ConfigError, "schema_version"):
                experiment_config_from_dict(payload, source_path=config.source_path)

    def test_cli_validate_returns_nonzero_for_invalid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_config(Path(directory), "schema_version: 99")
            error = io.StringIO()
            with contextlib.redirect_stderr(error):
                exit_code = main(["config", "validate", str(path)])

            self.assertEqual(exit_code, 2)
            self.assertIn("Configuration error", error.getvalue())


class LegacyConfigLoaderAnchorTest(unittest.TestCase):
    """Regression: after the restructure move, the legacy config loader must
    still resolve the repository-root legacy/configs/ directory.

    legacy/utilities/config_loader.py computes the root as
    Path(__file__).resolve().parents[2] (utilities -> legacy -> root), so the
    default <root>/legacy/configs/config.yaml still loads from the new location.
    """

    def _repo_root(self):
        # tests/unit/ -> tests/ -> repo root
        return Path(__file__).resolve().parents[2]

    def test_anchor_parents_2_is_repo_root(self):
        import legacy.utilities.config_loader as cl
        root = Path(cl.__file__).resolve().parents[2]
        self.assertEqual(root, self._repo_root())

    def test_default_config_loads_from_repo_root(self):
        import legacy.utilities.config_loader as cl
        cfg = cl.load_config("config.yaml")
        self.assertEqual(str(Path(cl.__file__).resolve().parents[2] / "legacy" / "configs" / "config.yaml"),
                         str(self._repo_root() / "legacy" / "configs" / "config.yaml"))
        self.assertIn("model", cfg)
        self.assertEqual(cfg.model.name, "unet")

    def test_shim_path_loads_same_config(self):
        from legacy.utilities.config_loader import load_config
        cfg = load_config("config.yaml")
        self.assertEqual(cfg.model.name, "unet")

    def test_missing_config_raises_file_not_found(self):
        import legacy.utilities.config_loader as cl
        with self.assertRaises(FileNotFoundError):
            cl.load_config("__definitely_absent__.yaml")


if __name__ == "__main__":
    unittest.main()

