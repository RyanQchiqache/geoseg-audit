"""CLI workflow: ``aerial-seg init`` and ``aerial-seg prepare``.

These tests exercise the two new dataset-initialisation commands end to end,
using only synthetic PNG fixtures (numpy + Pillow) written to ``tmp_path``:

* ``init``:
  - a folder dataset yields a deterministic JSON report, exit 0, and generates
    a draft ``classes.yaml`` and a validated ``config.yaml``;
  - a ZIP archive is staged, onboarding runs on the extracted dataset;
  - a directory with ``--copy-directory`` stages a self-contained copy;
  - a valid pre-existing ``classes.yaml`` is preserved (never overwritten);
  - an invalid metadata sidecar, an invalid ``classes.yaml``, a missing source,
    a staging root inside the repository, and a prediction-only (maskless)
    dataset are each rejected with exit 2;
  - re-running on the same dataset is byte-identical (deterministic).

* ``prepare``:
  - a valid config yields a deterministic preparation manifest, exit 0, and does
    not tile when no tile size is supplied;
  - tiling produces tiles and a manifest;
  - a re-run is deterministic (same tiles, same counts);
  - a non-folder adapter, an unresolvable config, and a missing config file are
    each rejected with exit 2.

The commands must not require torch/cv2/rasterio.
"""

from __future__ import annotations

import contextlib
import io
import json
import shlex
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from aerial_seg_lab.cli import main
from aerial_seg_lab.config import load_experiment_config
from aerial_seg_lab.data import cleanup_staging


H, W = 8, 8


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
    mask_value: int = 1,
) -> None:
    for split in image_splits:
        _write_image(root / "images" / split / "a.png")
    for split in mask_splits:
        _write_mask(root / "masks" / split / "a.png", mask_value)


def _zip_dataset(src_root: Path, zip_path: Path) -> None:
    """Zip the *contents* of ``src_root`` (images/, masks/, ...) at the archive root."""

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(src_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(src_root).as_posix())


def _classes_yaml_text(n_classes: int = 3) -> str:
    lines = ["name: custom-scene", "ignore_index: 255", "classes:"]
    for index in range(n_classes):
        lines.append(f"  - raw_id: {index + 1}")
        lines.append(f"    train_id: {index}")
        lines.append(f"    name: class_{index}")
        lines.append(f"    color: [10, {10 + index}, {20 + index}]")
    return "\n".join(lines) + "\n"


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


# ---------------------------------------------------------------------------
# init: happy path
# ---------------------------------------------------------------------------
class TestInitFolder:
    def test_folder_generates_classes_and_config(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)

        code, out, err = _run_cli(["init", "--dataset", str(root)])

        assert code == 0, f"stderr: {err}"
        report = json.loads(out)
        assert report["ok"] is True
        assert report["command"] == "init"
        assert report["onboarding"]["ok"] is True
        assert report["onboarding"]["raw_ids"] == [1]
        assert report["onboarding"]["num_classes"] == 1
        assert (root / "classes.yaml").is_file()
        assert (root / "config.yaml").is_file()

        generated = yaml.safe_load((root / "classes.yaml").read_text(encoding="utf-8"))
        assert generated["classes"][0]["raw_id"] == 1
        assert generated["classes"][0]["name"] == "class_1"  # clearly-marked placeholder

    def test_folder_onboarding_report_fields(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)

        code, out, _ = _run_cli(["init", "--dataset", str(root)])
        assert code == 0

        report = json.loads(out)
        onboarding = report["onboarding"]
        assert onboarding["labeled_splits"] == ["train", "val"]
        assert onboarding["prediction_splits"] == []
        assert onboarding["in_channels"] == 3
        assert onboarding["device"] == "cpu"
        # A draft ontology with no metadata must flag every class as a placeholder.
        assert any(warning["code"] == "placeholder-name" for warning in onboarding["warnings"])

    def test_inspection_embedded(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)

        code, out, _ = _run_cli(["init", "--dataset", str(root)])
        assert code == 0

        inspection = json.loads(out)["inspection"]
        assert inspection["split_names"] == ["train", "val"]
        train = next(s for s in inspection["splits"] if s["name"] == "train")
        assert train["labeled"] is True
        assert train["num_images"] == 1
        assert train["num_masks"] == 1

    def test_seed_and_project_name_forwarded(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)

        code, out, _ = _run_cli(
            ["init", "--dataset", str(root), "--seed", "7", "--project-name", "myproj"]
        )
        assert code == 0

        report = json.loads(out)
        assert report["onboarding"]["seed"] == 7
        assert report["onboarding"]["project_name"] == "myproj"
        config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        assert config["project"]["seed"] == 7
        assert config["project"]["name"] == "myproj"


class TestInitZip:
    def test_zip_stages_and_onboards(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)
        archive = tmp_path / "dataset.zip"
        _zip_dataset(src, archive)

        code, out, err = _run_cli(["init", "--dataset", str(archive)])

        assert code == 0, f"stderr: {err}"
        report = json.loads(out)
        assert report["staging"]["source_type"] == "zip"
        assert report["staging"]["staging_path"]
        staging_root = Path(report["staging"]["staging_path"])
        # Onboarding ran on the *staged* (extracted) dataset, not the archive.
        assert (staging_root / "classes.yaml").is_file()
        assert (staging_root / "config.yaml").is_file()
        assert report["onboarding"]["ok"] is True
        assert report["onboarding"]["raw_ids"] == [1]

    def test_zip_preserves_source_archive(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)
        archive = tmp_path / "dataset.zip"
        _zip_dataset(src, archive)
        before = archive.stat().st_size

        code, _, err = _run_cli(["init", "--dataset", str(archive)])
        assert code == 0, f"stderr: {err}"
        assert archive.stat().st_size == before  # source archive untouched


class TestInitDirectoryCopy:
    def test_copy_directory_stages_self_contained_copy(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)

        code, out, err = _run_cli(
            ["init", "--dataset", str(src), "--copy-directory"]
        )
        assert code == 0, f"stderr: {err}"

        report = json.loads(out)
        assert report["staging"]["staging_path"]
        staging_root = Path(report["staging"]["staging_path"])
        # The generated files land in the staged copy, not the source.
        assert (staging_root / "classes.yaml").is_file()
        assert (staging_root / "config.yaml").is_file()
        assert not (src / "classes.yaml").exists()
        assert not (src / "config.yaml").exists()


class TestInitPreservation:
    def test_existing_valid_classes_yaml_preserved(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        text = _classes_yaml_text(n_classes=3)
        (root / "classes.yaml").write_text(text, encoding="utf-8")

        code, out, err = _run_cli(["init", "--dataset", str(root)])

        assert code == 0, f"stderr: {err}"
        # The user's file is preserved byte-for-byte (not overwritten with a draft).
        assert (root / "classes.yaml").read_text(encoding="utf-8") == text
        report = json.loads(out)
        assert any(warning["code"] == "classes-preserved" for warning in report["onboarding"]["warnings"])
        assert report["onboarding"]["num_classes"] == 3

    def test_reinit_is_byte_identical(self, tmp_path: Path) -> None:
        # ``init`` writes classes.yaml/config.yaml, so a second run on the same
        # directory sees a different input state (the file now exists). The
        # determinism guarantee is therefore: identical *fresh* input -> identical
        # generated files. Use the same dir stem ("data") under two parents so the
        # draft name (derived from the stem) is stable, then compare the artifacts.
        roots = {}
        for parent in ("a", "b"):
            base = tmp_path / parent
            base.mkdir()
            root = base / "data"
            _make_folder(root)
            code, _, err = _run_cli(["init", "--dataset", str(root)])
            assert code == 0, f"{parent} stderr: {err}"
            roots[parent] = root

        for filename in ("classes.yaml", "config.yaml"):
            a = roots["a"].joinpath(filename).read_text(encoding="utf-8")
            b = roots["b"].joinpath(filename).read_text(encoding="utf-8")
            assert a == b, f"{filename} not byte-identical across identical fresh inputs"


# ---------------------------------------------------------------------------
# init: --output (stage source -> copy into a fresh project directory)
# ---------------------------------------------------------------------------
class TestInitOutput:
    """``init --output`` copies the staged source into a brand-new project dir.

    The source itself must never be modified; the generated ``classes.yaml`` /
    ``config.yaml`` / ``initialization_manifest.json`` must live in the project,
    and the project must remain usable (valid config + valid classes file) after
    any ZIP staging directory is removed.
    """

    def test_folder_output_creates_project_source_unmodified(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)
        project = tmp_path / "project"

        code, out, err = _run_cli(
            ["init", "--dataset", str(src), "--output", str(project)]
        )
        assert code == 0, f"stderr: {err}"

        report = json.loads(out)
        assert report["ok"] is True
        assert report["dataset_root"] == project.resolve().as_posix()
        # Generated artifacts land in the project, not the source.
        assert (project / "classes.yaml").is_file()
        assert (project / "config.yaml").is_file()
        assert (project / "initialization_manifest.json").is_file()
        assert report["onboarding"]["ok"] is True
        # The source directory is untouched: no generated files, data intact.
        assert not (src / "classes.yaml").exists()
        assert not (src / "config.yaml").exists()
        assert not (src / "initialization_manifest.json").exists()
        assert (src / "images" / "train" / "a.png").is_file()
        assert (src / "masks" / "train" / "a.png").is_file()

    def test_folder_output_preserves_user_files(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)
        (src / "notes.txt").write_text("keep me", encoding="utf-8")
        valid_classes = _classes_yaml_text(n_classes=3)
        (src / "classes.yaml").write_text(valid_classes, encoding="utf-8")
        project = tmp_path / "project"

        code, _, err = _run_cli(
            ["init", "--dataset", str(src), "--output", str(project)]
        )
        assert code == 0, f"stderr: {err}"

        # Custom (valid) user classes file is copied through byte-for-byte.
        assert (project / "classes.yaml").read_text(encoding="utf-8") == valid_classes
        # A non-dataset user file is preserved in the project.
        assert (project / "notes.txt").read_text(encoding="utf-8") == "keep me"
        assert (src / "notes.txt").read_text(encoding="utf-8") == "keep me"

    def test_zip_output_project_usable_after_staging_cleanup(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)
        archive = tmp_path / "dataset.zip"
        _zip_dataset(src, archive)
        project = tmp_path / "project"

        code, out, err = _run_cli(
            ["init", "--dataset", str(archive), "--output", str(project)]
        )
        assert code == 0, f"stderr: {err}"

        report = json.loads(out)
        staging_path = report["staging"]["staging_path"]
        assert report["staging"]["source_type"] == "zip"
        assert staging_path
        staging_dir = Path(staging_path)
        assert staging_dir.is_dir()  # extraction left on disk for now

        # Onboarding ran on the *project* (the copy), not the staging dir.
        assert (project / "classes.yaml").is_file()
        assert (project / "config.yaml").is_file()
        assert (project / "initialization_manifest.json").is_file()
        # The project is self-contained: it has its own copy of the data.
        assert (project / "images" / "train" / "a.png").is_file()
        assert (project / "masks" / "train" / "a.png").is_file()
        # The source archive is left untouched.
        assert archive.is_file()

        # Remove the temporary extraction; the project must still be fully valid.
        assert cleanup_staging(staging_path) is True
        assert not staging_dir.exists()
        config = load_experiment_config(project / "config.yaml", check_paths=True)
        assert config.data.root.is_dir()
        assert config.data.root == project.resolve()
        assert config.ontology.num_classes >= 1
        # The original source (not the project) is still unmodified.
        assert not (src / "classes.yaml").exists()

    def test_output_refuses_to_overwrite_existing_project(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _make_folder(src)
        project = tmp_path / "project"
        project.mkdir()
        (project / "existing.txt").write_text("sentinel", encoding="utf-8")

        code, _, err = _run_cli(
            ["init", "--dataset", str(src), "--output", str(project)]
        )
        assert code == 2
        assert "Init error" in err
        # The pre-existing project file is preserved (no copy clobbered it).
        assert (project / "existing.txt").read_text(encoding="utf-8") == "sentinel"


# ---------------------------------------------------------------------------
# init: invalid / edge inputs
# ---------------------------------------------------------------------------
class TestInitErrors:
    def test_missing_source_exits_two(self, tmp_path: Path) -> None:
        code, _, err = _run_cli(["init", "--dataset", str(tmp_path / "nope")])

        assert code == 2
        assert "Init error" in err

    def test_unsupported_source_exits_two(self, tmp_path: Path) -> None:
        not_a_zip = tmp_path / "data.txt"
        not_a_zip.write_text("hello", encoding="utf-8")

        code, _, err = _run_cli(["init", "--dataset", str(not_a_zip)])

        assert code == 2
        assert "Init error" in err

    def test_invalid_metadata_sidecar_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        (root / "class_metadata.json").write_text("{ this is not json", encoding="utf-8")

        code, _, err = _run_cli(["init", "--dataset", str(root)])

        assert code == 2
        assert "Init error" in err
        # A broken sidecar must never be silently ignored and must not produce files.
        assert not (root / "classes.yaml").exists()

    def test_invalid_existing_classes_yaml_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        # raw_id 1 -> train_id 0, raw_id 2 -> train_id 5: non-contiguous train IDs.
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

        code, _, err = _run_cli(["init", "--dataset", str(root)])

        assert code == 2
        assert "Init error" in err
        # The user's file is left untouched (not overwritten).
        assert "train_id: 5" in (root / "classes.yaml").read_text(encoding="utf-8")

    def test_staging_root_inside_repository_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Staging a ZIP into a base that lives inside a repository is unsafe.
        # Build a synthetic repo under tmp_path and chdir into it so the check is
        # CWD-independent (the repo is discovered by walking up from Path.cwd()).
        fake_repo = tmp_path / "repo"
        (fake_repo / ".git").mkdir(parents=True)
        dataset = fake_repo / "dataset"
        _make_folder(dataset)
        archive = fake_repo / "dataset.zip"
        _zip_dataset(dataset, archive)
        staging_base = fake_repo / "staging"

        monkeypatch.chdir(fake_repo)
        code, _, err = _run_cli(
            ["init", "--dataset", str(archive), "--staging-root", str(staging_base)]
        )

        assert code == 2
        assert "Init error" in err
        assert not staging_base.exists()

    def test_prediction_only_dataset_exits_two(self, tmp_path: Path) -> None:
        # Images exist but there is no masks/ tree at all -> nothing to onboard.
        root = tmp_path / "data"
        (root / "images" / "train").mkdir(parents=True)
        (root / "images" / "val").mkdir(parents=True)
        _write_image(root / "images" / "train" / "a.png")
        _write_image(root / "images" / "val" / "a.png")

        code, _, err = _run_cli(["init", "--dataset", str(root)])

        assert code == 2
        assert "Init error" in err

    def test_maskless_labeled_split_exits_two(self, tmp_path: Path) -> None:
        # A split declares a mask directory but the mask file is missing for the image.
        root = tmp_path / "data"
        (root / "images" / "train").mkdir(parents=True)
        (root / "masks" / "train").mkdir(parents=True)
        _write_image(root / "images" / "train" / "a.png")
        # masks/train exists but is empty -> no labeled masks discovered.

        code, _, err = _run_cli(["init", "--dataset", str(root)])

        assert code == 2
        assert "Init error" in err


# ---------------------------------------------------------------------------
# prepare: happy path
# ---------------------------------------------------------------------------
def _init_then_config(root: Path) -> None:
    """Build a folder dataset and a valid config.yaml via the public ``init`` path."""

    _make_folder(root)
    code, _, err = _run_cli(["init", "--dataset", str(root)])
    assert code == 0, f"stderr: {err}"


class TestPrepareNoTiling:
    def test_valid_config_exits_zero(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)

        code, out, err = _run_cli(["prepare", "--config", str(root / "config.yaml")])

        assert code == 0, f"stderr: {err}"
        report = json.loads(out)
        assert report["command"] == "prepare"
        assert report["ok"] is True
        assert report["tiling"] is None
        assert report["data"]["ok"] is True
        assert report["ontology"]["num_classes"] == 1
        assert report["adapter"] == "folder"
        # No tiling was requested, so no tiles directory should be created.
        assert not (root / "tiles").exists()

    def test_ontology_recorded(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)

        code, out, _ = _run_cli(["prepare", "--config", str(root / "config.yaml")])
        assert code == 0

        ontology = json.loads(out)["ontology"]
        assert ontology["ignore_index"] == 255
        assert ontology["raw_ids"] == [1]


class TestPrepareTiling:
    def test_tiling_produces_tiles_and_manifest(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)

        code, out, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4", "--overlap", "0.5"]
        )

        assert code == 0, f"stderr: {err}"
        report = json.loads(out)
        tiling = report["tiling"]
        assert tiling is not None
        assert tiling["ok"] is True
        assert tiling["tile_count"] > 0
        assert tiling["tile_size"] == 4
        assert tiling["output_root"] == (root / "tiles").as_posix()
        assert (root / "tiles" / "tile_manifest.json").is_file()
        # Both train and val were tiled.
        assert tiling["splits"] == ["train", "val"]

    def test_split_selection(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)

        code, out, err = _run_cli(
            [
                "prepare", "--config", str(root / "config.yaml"),
                "--tile-size", "4", "--split", "train",
            ]
        )
        assert code == 0, f"stderr: {err}"

        tiling = json.loads(out)["tiling"]
        assert tiling["splits"] == ["train"]
        # Only the train split should have tiles.
        assert (root / "tiles" / "images" / "train").is_dir()
        assert not (root / "tiles" / "images" / "val").exists()

    def test_reprepare_tiling_is_deterministic(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)
        argv = [
            "prepare", "--config", str(root / "config.yaml"),
            "--tile-size", "4", "--overlap", "0.5",
        ]

        code1, out1, _ = _run_cli(argv)
        code2, out2, _ = _run_cli(argv)
        assert code1 == 0 and code2 == 0

        r1, r2 = json.loads(out1), json.loads(out2)
        # Same tile coordinates and counts on every run (byte-stable manifest).
        assert r1["tiling"]["tiles"] == r2["tiling"]["tiles"]
        assert r1["tiling"]["tile_count"] == r2["tiling"]["tile_count"]

    def test_stride_and_overlap_mutually_exclusive(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)

        code, _, err = _run_cli(
            [
                "prepare", "--config", str(root / "config.yaml"),
                "--tile-size", "4", "--overlap", "0.5", "--stride", "4",
            ]
        )

        assert code == 2
        assert "Tiling error" in err


class TestPrepareArtifacts:
    """``prepare --tile-size`` writes a validated ``prepared_config.yaml`` plus a
    ``preparation_manifest.json`` alongside the tiles, and reports the exact
    ``aerial-seg train`` command to launch. The original user config is never
    modified; the prepared config resolves to the tiled dataset.
    """

    def test_writes_prepared_config_and_manifest(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)
        tiles = root / "tiles"

        code, out, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )
        assert code == 0, f"stderr: {err}"

        report = json.loads(out)
        assert report["ok"] is True
        # Both artifacts land in the tiling output root (default <root>/tiles).
        assert (tiles / "prepared_config.yaml").is_file()
        assert (tiles / "preparation_manifest.json").is_file()
        assert (tiles / "tile_manifest.json").is_file()
        # The report points at both artifacts and the training entrypoint.
        assert report["prepared_config"] == (tiles / "prepared_config.yaml").as_posix()
        assert report["manifest_path"] == (tiles / "preparation_manifest.json").as_posix()
        assert report["training_command"].startswith("aerial-seg train --config ")

    def test_prepared_config_resolves_to_tiled_dataset(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)
        tiles = root / "tiles"

        code, out, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )
        assert code == 0, f"stderr: {err}"

        prepared = tiles / "prepared_config.yaml"
        # It is a valid, self-contained config whose data root IS the tile set.
        config = load_experiment_config(prepared, check_paths=True)
        assert config.data.adapter == "folder"
        assert config.data.root == tiles.resolve()
        assert config.data.root.is_dir()
        assert (config.data.root / "images" / "train").is_dir()
        assert config.ontology.num_classes >= 1
        # The original config still points at the *source* dataset, not the tiles.
        original = load_experiment_config(root / "config.yaml", check_paths=True)
        assert original.data.root == root.resolve()

    def test_original_config_unchanged(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)
        original_text = (root / "config.yaml").read_text(encoding="utf-8")

        code, _, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )
        assert code == 0, f"stderr: {err}"

        # The user's config file is byte-identical (prepare writes a *new* file).
        assert (root / "config.yaml").read_text(encoding="utf-8") == original_text

    def test_training_command_and_artifact_paths(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)
        tiles = root / "tiles"

        code, out, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )
        assert code == 0, f"stderr: {err}"

        report = json.loads(out)
        prepared = tiles / "prepared_config.yaml"
        # training_command is exactly the documented entrypoint, quoting the path.
        expected = "aerial-seg train --config " + shlex.quote(str(prepared))
        assert report["training_command"] == expected
        # The manifest on disk matches the stdout report (deterministic).
        on_disk = json.loads((tiles / "preparation_manifest.json").read_text(encoding="utf-8"))
        assert on_disk["training_command"] == expected
        assert on_disk["prepared_config"] == report["prepared_config"]
        assert on_disk["manifest_path"] == report["manifest_path"]
        assert on_disk["command"] == "prepare"
        assert on_disk["ok"] is True
        assert on_disk["tiling"]["ok"] is True

    def test_prepare_no_tiling_writes_manifest_only(self, tmp_path: Path) -> None:
        # Without --tile-size there is no artifact root / prepared config; the
        # manifest lands beside the source config and training_command uses it.
        root = tmp_path / "data"
        _init_then_config(root)

        code, out, err = _run_cli(["prepare", "--config", str(root / "config.yaml")])
        assert code == 0, f"stderr: {err}"

        report = json.loads(out)
        assert report["tiling"] is None
        # No tiles, no prepared config; manifest sits next to the source config.
        assert not (root / "tiles").exists()
        assert not (root / "prepared_config.yaml").exists()
        assert (root / "preparation_manifest.json").is_file()
        assert report["prepared_config"] == (root / "config.yaml").as_posix()
        assert report["training_command"] == (
            "aerial-seg train --config " + shlex.quote(str(root / "config.yaml"))
        )


# ---------------------------------------------------------------------------
# prepare: invalid input
# ---------------------------------------------------------------------------
class TestPrepareErrors:
    def test_missing_config_exits_two(self, tmp_path: Path) -> None:
        code, _, err = _run_cli(["prepare", "--config", str(tmp_path / "nope.yaml")])

        assert code == 2
        assert "Configuration error" in err

    def test_unresolvable_classes_yaml_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        (root / "classes.yaml").write_text("name: bad\nclasses: []\n", encoding="utf-8")
        # Build a config that references the broken ontology.
        (root / "config.yaml").write_text(
            "schema_version: 1\n"
            "project:\n  name: p\n  seed: 1\n"
            "data:\n  adapter: folder\n  ontology: bad\n  root: .\n  classes_yaml: classes.yaml\n"
            "model:\n  name: unet\n  backend: smp\n  in_channels: 3\n"
            "training:\n  batch_size: 1\n  epochs: 1\n  learning_rate: 0.001\n"
            "  num_workers: 0\n  device: cpu\n"
            "output:\n  root: artifacts\n",
            encoding="utf-8",
        )

        code, _, err = _run_cli(["prepare", "--config", str(root / "config.yaml")])

        assert code == 2
        assert "Configuration error" in err

    def test_non_folder_adapter_rejected(self, tmp_path: Path) -> None:
        config_path = tmp_path / "flair.yaml"
        config_path.write_text(
            "schema_version: 1\n"
            "project:\n  name: p\n  seed: 1\n"
            "data:\n  adapter: flair\n  ontology: flair-12\n  root: data\n"
            "  train_csv: train.csv\n  val_csv: val.csv\n"
            "model:\n  name: unet\n  backend: smp\n  in_channels: 3\n"
            "training:\n  batch_size: 1\n  epochs: 1\n  learning_rate: 0.001\n"
            "  num_workers: 0\n  device: cpu\n"
            "output:\n  root: artifacts\n",
            encoding="utf-8",
        )

        code, _, err = _run_cli(["prepare", "--config", str(config_path)])

        assert code == 2
        assert "folder" in err

    def test_invalid_tile_size_exits_two(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _init_then_config(root)

        code, _, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "0"]
        )

        assert code == 2
        assert "Tiling error" in err

    def test_invalid_dataset_produces_no_artifacts(self, tmp_path: Path) -> None:
        # A labeled split whose image has no matching mask -> data validation
        # fails. ``prepare`` must exit 2 and leave *no* tiles, prepared config,
        # or preparation manifest behind (it bails before writing anything).
        root = tmp_path / "data"
        _make_folder(root)
        (root / "images" / "train" / "orphan.png").parent.mkdir(parents=True, exist_ok=True)
        _write_image(root / "images" / "train" / "orphan.png")  # no masks/train/orphan.png
        # Minimal valid config (valid classes so the only failure is the split).
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        (root / "config.yaml").write_text(
            "schema_version: 1\n"
            "project:\n  name: p\n  seed: 1\n"
            "data:\n  adapter: folder\n  ontology: custom-scene\n  root: .\n"
            "  classes_yaml: classes.yaml\n"
            "model:\n  name: unet\n  backend: smp\n  in_channels: 3\n"
            "training:\n  batch_size: 1\n  epochs: 1\n  learning_rate: 0.001\n"
            "  num_workers: 0\n  device: cpu\n"
            "output:\n  root: artifacts\n",
            encoding="utf-8",
        )

        code, _, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )

        assert code == 2
        assert "Configuration error" in err
        # No tiling/preparation artifacts were created.
        assert not (root / "tiles").exists()
        assert not (root / "tiles" / "tile_manifest.json").exists()
        assert not (root / "tiles" / "prepared_config.yaml").exists()
        assert not (root / "tiles" / "preparation_manifest.json").exists()
        assert not (root / "prepared_config.yaml").exists()
        assert not (root / "preparation_manifest.json").exists()


# ---------------------------------------------------------------------------
# Config loading is independent of the repository / working directory
# ---------------------------------------------------------------------------
class TestConfigLocationIndependence:
    """The generated and prepared configs must resolve against the *config
    file's directory*, not the current working directory, so projects created
    outside this repository (and re-used from elsewhere) stay loadable.
    """

    def test_generated_and_prepared_configs_load_outside_repo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "proj" / "data"
        _init_then_config(root)
        tiles = root / "tiles"

        code, _, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )
        assert code == 0, f"stderr: {err}"

        generated = root / "config.yaml"
        prepared = tiles / "prepared_config.yaml"
        assert generated.is_file()
        assert prepared.is_file()

        # Jump to an unrelated working directory (simulating "outside the repo").
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        # Relative paths resolve against each config's own directory, so both
        # still load and their data roots are exactly where the data lives.
        g = load_experiment_config(generated, check_paths=True)
        assert g.data.root == root.resolve()
        assert g.data.root.is_dir()
        assert (g.data.root / "images" / "train").is_dir()

        p = load_experiment_config(prepared, check_paths=True)
        assert p.data.root == tiles.resolve()
        assert (p.data.root / "images" / "train").is_dir()
        assert p.ontology.num_classes >= 1

    def test_prepared_config_is_absolute_and_location_stable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "proj" / "data"
        _init_then_config(root)
        tiles = root / "tiles"

        code, _, err = _run_cli(
            ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
        )
        assert code == 0, f"stderr: {err}"

        prepared = tiles / "prepared_config.yaml"
        # The prepared config embeds absolute data paths (location-independent).
        document = yaml.safe_load(prepared.read_text(encoding="utf-8"))
        assert Path(document["data"]["root"]).is_absolute()
        assert Path(document["data"]["classes_yaml"]).is_absolute()

        monkeypatch.chdir(tmp_path)
        config = load_experiment_config(prepared, check_paths=True)
        assert config.data.root == tiles.resolve()


# ---------------------------------------------------------------------------
# Determinism: identical fresh inputs -> byte-identical init + prepare artifacts
# ---------------------------------------------------------------------------
class TestDeterminism:
    def test_identical_fresh_inputs_byte_identical(self, tmp_path: Path) -> None:
        # Two projects built from byte-identical fresh sources at the *same*
        # absolute path (delete + recreate between runs). Every generated and
        # prepared artifact must be byte-for-byte identical.
        artifacts = [
            "classes.yaml",
            "config.yaml",
            "initialization_manifest.json",
            "tiles/prepared_config.yaml",
            "tiles/preparation_manifest.json",
        ]
        snapshots = []
        for _run in range(2):
            root = tmp_path / "data"
            if root.exists():
                shutil.rmtree(root)
            _make_folder(root)
            code, _, err = _run_cli(["init", "--dataset", str(root)])
            assert code == 0, f"run{_run} init stderr: {err}"
            code, _, err = _run_cli(
                ["prepare", "--config", str(root / "config.yaml"), "--tile-size", "4"]
            )
            assert code == 0, f"run{_run} prepare stderr: {err}"
            snapshots.append(
                {
                    rel: (root / rel).read_bytes()
                    for rel in artifacts
                    if (root / rel).is_file()
                }
            )

        for rel in artifacts:
            assert (tmp_path / "data" / rel).is_file(), f"missing artifact {rel!r}"
            a, b = snapshots[0][rel], snapshots[1][rel]
            assert a == b, f"{rel} is not byte-identical across identical fresh inputs"


# ---------------------------------------------------------------------------
# Existing commands unaffected
# ---------------------------------------------------------------------------
class TestExistingCommandsUnchanged:
    def test_doctor_still_works(self) -> None:
        code, out, _ = _run_cli(["doctor", "--json"])
        assert code == 0
        assert "python_version" in json.loads(out)

    def test_ontology_show_still_works(self) -> None:
        code, out, _ = _run_cli(["ontology", "show", "flair-12"])
        assert code == 0
        assert json.loads(out)["classes"][0]["raw_id"] == 1

    def test_data_validate_still_works(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        _make_folder(root)
        (root / "classes.yaml").write_text(_classes_yaml_text(), encoding="utf-8")
        config_path = tmp_path / "experiment.yaml"
        config_path.write_text(
            "schema_version: 1\n"
            "project:\n  name: folder-run\n  seed: 7\n"
            "data:\n  adapter: folder\n  ontology: custom-scene\n  root: data\n"
            "  classes_yaml: classes.yaml\n"
            "model:\n  name: unet\n  backend: smp\n  in_channels: 3\n"
            "training:\n  batch_size: 1\n  epochs: 1\n  learning_rate: 0.001\n"
            "  num_workers: 0\n  device: cpu\n"
            "output:\n  root: artifacts\n",
            encoding="utf-8",
        )

        code, out, _ = _run_cli(["data", "validate", "--config", str(config_path)])
        assert code == 0
        assert json.loads(out)["ok"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
