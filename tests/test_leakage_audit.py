"""Tests: leakage-audit foundation (split hygiene + train/val/test separation).

These tests exercise ``aerial_seg_lab.data.leakage_audit`` on synthetic folder
datasets (``images/{split}`` + ``masks/{split}``) built under ``tmp_path``.

Covered:

* inventory building (ID normalisation, missing splits);
* exact byte-identical duplicates (SHA-256) -> ``error`` (every split pair);
* mismatched and duplicate image/mask pair IDs -> ``warning``;
* cross-split groups (``error``), parent/hierarchical group overlap (``error``),
  missing groups (``warning``) and unavailable group metadata (``info``);
* the optional perceptual-hash boundary (``imagehash`` absent -> ``info``);
* deterministic, JSON/YAML-serialisable reporting.

No decoding is required except via PIL for producing the synthetic images.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aerial_seg_lab.data.leakage_audit import (
    AUDIT_SCHEMA_VERSION,
    CHECK_CROSS_SPLIT_GROUP,
    CHECK_EXACT_DUPLICATE,
    CHECK_MISSING_GROUP,
    CHECK_PAIR_ID,
    CHECK_PARENT_GROUP_OVERLAP,
    CHECK_PERCEPTUAL_NEAR_DUPLICATE,
    CHECK_UNAVAILABLE_GROUP,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    _group_ancestors,
    build_inventory,
    detect_duplicate_pair_ids,
    perceptual_available,
    qualify,
    report_to_yaml,
    run_leakage_audit,
    write_report_file,
)


# -- synthetic dataset helpers ------------------------------------------------


def _png_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _write_sample(
    root: Path,
    split: str,
    stem: str,
    image_seed: int,
    *,
    image_bytes: bytes | None = None,
    mask: bool = True,
) -> None:
    image_path = root / "images" / split / f"{stem}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(image_bytes if image_bytes is not None else _png_bytes(image_seed))
    if mask:
        mask_path = root / "masks" / split / f"{stem}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(100_000 + image_seed)
        arr = rng.integers(0, 2, (8, 8), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, "L").save(buf, format="PNG")
        mask_path.write_bytes(buf.getvalue())


def _clean_dataset(root: Path) -> None:
    """A leak-free dataset: unique bytes per sample, every image has a mask."""

    counts = {"train": 2, "val": 1, "test": 1}
    offset = {"train": 0, "val": 100, "test": 200}
    for split, count in counts.items():
        for index in range(count):
            seed = 1000 + offset[split] + index
            _write_sample(root, split, f"s{index}", image_seed=seed)


def _findings_by_check(report, check: str):
    return [f for f in report.findings if f.check == check]


# -- qualify -----------------------------------------------------------------


def test_qualify_format() -> None:
    assert qualify("train", "scene042") == "train:scene042"


# -- inventory ---------------------------------------------------------------


def test_build_inventory_maps_ids_per_split(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    inventory = build_inventory(tmp_path)

    by_name = {s.name: s for s in inventory.splits}
    assert set(by_name) == {"train", "val", "test"}
    assert set(by_name["train"].image_paths) == {"s0", "s1"}
    assert set(by_name["train"].mask_paths) == {"s0", "s1"}
    assert set(by_name["val"].image_paths) == {"s0"}


def test_build_inventory_tolerates_missing_splits(tmp_path: Path) -> None:
    _write_sample(tmp_path, "train", "a", image_seed=1)
    inventory = build_inventory(tmp_path)

    by_name = {s.name: s for s in inventory.splits}
    assert set(by_name["train"].image_paths) == {"a"}
    # val/test directories do not exist -> empty inventories, no error.
    assert by_name["val"].image_paths == {}
    assert by_name["test"].image_paths == {}


def test_build_inventory_restricts_split_list(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    inventory = build_inventory(tmp_path, splits=("train",))

    assert [s.name for s in inventory.splits] == ["train"]


# -- exact duplicates --------------------------------------------------------


def test_clean_dataset_has_no_exact_duplicates(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    report = run_leakage_audit(tmp_path, run_perceptual=False)

    assert _findings_by_check(report, CHECK_EXACT_DUPLICATE) == []


def test_identical_bytes_across_splits_are_errors(tmp_path: Path) -> None:
    shared = _png_bytes(7)
    _write_sample(tmp_path, "train", "s0", image_seed=1, image_bytes=shared)
    _write_sample(tmp_path, "val", "s0", image_seed=2, image_bytes=shared)
    # A third, unique sample must not be implicated.
    _write_sample(tmp_path, "train", "s1", image_seed=3)

    report = run_leakage_audit(tmp_path, run_perceptual=False)
    findings = _findings_by_check(report, CHECK_EXACT_DUPLICATE)

    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity == SEVERITY_ERROR
    assert finding.sample_ids == ("train:s0", "val:s0")
    assert finding.splits == ("train", "val")
    assert not report.ok
    assert report.error_count == 1


def test_identical_bytes_train_vs_test_are_errors(tmp_path: Path) -> None:
    shared = _png_bytes(21)
    _write_sample(tmp_path, "train", "s0", image_seed=1, image_bytes=shared)
    _write_sample(tmp_path, "test", "s0", image_seed=2, image_bytes=shared)

    report = run_leakage_audit(tmp_path, run_perceptual=False)
    findings = _findings_by_check(report, CHECK_EXACT_DUPLICATE)

    assert len(findings) == 1
    assert findings[0].sample_ids == ("test:s0", "train:s0")
    assert findings[0].splits == ("test", "train")
    assert not report.ok


def test_identical_bytes_val_vs_test_are_errors(tmp_path: Path) -> None:
    shared = _png_bytes(22)
    _write_sample(tmp_path, "val", "s0", image_seed=1, image_bytes=shared)
    _write_sample(tmp_path, "test", "s0", image_seed=2, image_bytes=shared)

    report = run_leakage_audit(tmp_path, run_perceptual=False)
    findings = _findings_by_check(report, CHECK_EXACT_DUPLICATE)

    assert len(findings) == 1
    assert findings[0].sample_ids == ("test:s0", "val:s0")
    assert findings[0].splits == ("test", "val")
    assert not report.ok


def test_identical_bytes_within_one_split_are_errors(tmp_path: Path) -> None:
    shared = _png_bytes(9)
    _write_sample(tmp_path, "train", "a", image_seed=1, image_bytes=shared)
    _write_sample(tmp_path, "train", "b", image_seed=2, image_bytes=shared)

    report = run_leakage_audit(tmp_path, run_perceptual=False)
    findings = _findings_by_check(report, CHECK_EXACT_DUPLICATE)

    assert len(findings) == 1
    assert findings[0].sample_ids == ("train:a", "train:b")
    assert findings[0].splits == ("train",)


# -- pair IDs ----------------------------------------------------------------


def test_mismatched_image_without_mask_is_warning(tmp_path: Path) -> None:
    _write_sample(tmp_path, "train", "ok", image_seed=1)
    # image present, mask intentionally absent
    _write_sample(tmp_path, "train", "orphan", image_seed=2, mask=False)

    report = run_leakage_audit(tmp_path, run_perceptual=False)
    findings = _findings_by_check(report, CHECK_PAIR_ID)

    assert len(findings) == 1
    assert findings[0].severity == SEVERITY_WARNING
    assert findings[0].sample_ids == ("train:orphan",)
    assert findings[0].splits == ("train",)


def test_mismatched_mask_without_image_is_warning(tmp_path: Path) -> None:
    # A mask with no matching image: write only the mask for "ghost".
    import io

    root = tmp_path
    _write_sample(root, "train", "ok", image_seed=1)
    mask_dir = root / "masks" / "train"
    mask_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(55)
    arr = rng.integers(0, 2, (8, 8), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "L").save(buf, format="PNG")
    (mask_dir / "ghost.png").write_bytes(buf.getvalue())

    report = run_leakage_audit(root, run_perceptual=False)
    findings = _findings_by_check(report, CHECK_PAIR_ID)

    assert any(finding.sample_ids == ("train:ghost",) for finding in findings)


def test_duplicate_ids_across_extensions_are_warnings(tmp_path: Path) -> None:
    root = tmp_path
    # Two files resolving to the same sample ID "a" (a.png + a.jpg).
    _write_sample(root, "train", "a", image_seed=1)
    jpg = root / "images" / "train" / "a.jpg"
    jpg.write_bytes(_png_bytes(2))

    findings = detect_duplicate_pair_ids(root)

    assert len(findings) == 1
    assert findings[0].check == CHECK_PAIR_ID
    assert findings[0].severity == SEVERITY_WARNING
    assert findings[0].sample_ids == ("train:a",)

    # And the full audit surfaces it too.
    report = run_leakage_audit(root, run_perceptual=False)
    assert any(
        CHECK_PAIR_ID == f.check and "train:a" in f.sample_ids
        for f in report.findings
    )


def test_prediction_only_split_has_no_pair_contract(tmp_path: Path) -> None:
    # val has images but no masks directory at all -> no pairing findings.
    root = tmp_path
    _write_sample(root, "val", "a", image_seed=1, mask=False)

    report = run_leakage_audit(root, run_perceptual=False, splits=("val",))
    assert _findings_by_check(report, CHECK_PAIR_ID) == []


# -- groups ------------------------------------------------------------------


def test_no_group_map_yields_unavailable_info(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    report = run_leakage_audit(tmp_path, run_perceptual=False)

    findings = _findings_by_check(report, CHECK_UNAVAILABLE_GROUP)
    assert len(findings) == 1
    assert findings[0].severity == SEVERITY_INFO
    assert findings[0].sample_ids == ()
    # Unavailable (no map) is distinct from missing (partial map).
    assert _findings_by_check(report, CHECK_MISSING_GROUP) == []
    # No cross-split finding when no group metadata is supplied.
    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []


def test_cross_split_group_is_error(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    group_map = {
        "train:s0": "scene-A",
        "val:s0": "scene-A",  # same group appears in train and val
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    findings = _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP)
    assert len(findings) == 1
    assert findings[0].severity == SEVERITY_ERROR
    assert findings[0].sample_ids == ("train:s0", "val:s0")
    assert findings[0].splits == ("train", "val")
    assert not report.ok


def test_missing_group_assignment_is_warning(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    # Assign groups to most samples but leave test:s0 unassigned.
    group_map = {
        "train:s0": "g1",
        "train:s1": "g1",
        "val:s0": "g2",
        # test:s0 intentionally absent
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    findings = _findings_by_check(report, CHECK_MISSING_GROUP)
    assert len(findings) == 1
    assert findings[0].severity == SEVERITY_WARNING
    assert findings[0].sample_ids == ("test:s0",)
    # No cross-split leakage in this arrangement.
    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []


def test_single_split_group_is_not_a_leakage(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    # Every group is confined to a single split -> no leakage, no missing.
    group_map = {
        "train:s0": "g-train",
        "train:s1": "g-train",
        "val:s0": "g-val",
        "test:s0": "g-test",
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []
    assert _findings_by_check(report, CHECK_MISSING_GROUP) == []


def test_parent_group_overlap_is_error(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    # Hierarchical groups that do NOT overlap on the full group ID but share a
    # parent "scene-A" across train and val: that parent spanning splits is the
    # leakage the GSA-007 hardening must catch.
    group_map = {
        "train:s0": "scene-A/tile-01",
        "val:s0": "scene-A/tile-02",
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    findings = _findings_by_check(report, CHECK_PARENT_GROUP_OVERLAP)
    assert len(findings) == 1
    assert findings[0].severity == SEVERITY_ERROR
    assert findings[0].sample_ids == ("train:s0", "val:s0")
    assert findings[0].splits == ("train", "val")
    # Distinct from a direct group-ID cross-split collision.
    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []
    assert not report.ok


def test_parent_group_overlap_three_level(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    group_map = {
        "train:s0": "region/scene-A/tile-01",
        "val:s0": "region/scene-A/tile-02",
        "test:s0": "region/scene-B/tile-01",
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    findings = _findings_by_check(report, CHECK_PARENT_GROUP_OVERLAP)
    parent_tokens = {
        finding.detail.split("parent group ")[1].split(" spans")[0]
        for finding in findings
    }
    # "region" spans all three splits; "region/scene-A" spans train+val.
    assert "'region'" in parent_tokens
    assert "'region/scene-A'" in parent_tokens
    # scene-B is confined to test -> no leakage for it.
    assert "'region/scene-B'" not in parent_tokens
    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []


def test_hierarchical_groups_single_split_per_parent_is_clean(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    group_map = {
        "train:s0": "scene-A/tile-01",
        "train:s1": "scene-A/tile-02",  # same parent, single split -> fine
        "val:s0": "scene-B/tile-01",
        "test:s0": "scene-C/tile-01",
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    assert _findings_by_check(report, CHECK_PARENT_GROUP_OVERLAP) == []
    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []
    assert _findings_by_check(report, CHECK_MISSING_GROUP) == []


def test_group_ancestors_helper() -> None:
    assert _group_ancestors("scene-A") == ()
    assert _group_ancestors("scene-A/tile-01") == ("scene-A",)
    assert _group_ancestors("a/b/c") == ("a", "a/b")
    # Empty segments ignored, no self-reference.
    assert _group_ancestors("/a/b") == ("a",)


def test_missing_group_distinguished_from_unavailable(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    # A partial map: some samples unassigned (missing) but a map IS provided,
    # so this must NOT be reported as unavailable.
    group_map = {
        "train:s0": "scene-A/tile-01",
        "val:s0": "scene-A/tile-02",  # parent overlap across train/val
        "train:s1": "scene-Z",  # single split, no leakage
        # test:s0 unassigned -> missing
    }
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    checks = {f.check for f in report.findings}
    assert CHECK_PARENT_GROUP_OVERLAP in checks
    assert CHECK_MISSING_GROUP in checks
    assert CHECK_UNAVAILABLE_GROUP not in checks
    assert CHECK_CROSS_SPLIT_GROUP not in checks

    missing = _findings_by_check(report, CHECK_MISSING_GROUP)[0]
    assert missing.severity == SEVERITY_WARNING
    assert missing.sample_ids == ("test:s0",)


def test_no_group_map_is_unavailable_not_missing(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=None)

    assert _findings_by_check(report, CHECK_UNAVAILABLE_GROUP)
    assert _findings_by_check(report, CHECK_MISSING_GROUP) == []
    assert _findings_by_check(report, CHECK_CROSS_SPLIT_GROUP) == []
    assert _findings_by_check(report, CHECK_PARENT_GROUP_OVERLAP) == []


def test_parent_overlap_report_is_deterministic(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    group_map = {
        "train:s0": "region/scene-A/tile-01",
        "val:s0": "region/scene-A/tile-02",
        "test:s0": "region/scene-B/tile-01",
    }
    a = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)
    b = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)
    assert a.to_dict() == b.to_dict()


# -- perceptual boundary -----------------------------------------------------


def test_perceptual_unavailable_yields_info(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    if perceptual_available():
        pytest.skip("imagehash is installed; the unavailable-boundary branch is n/a")

    report = run_leakage_audit(tmp_path, run_perceptual=True)
    findings = _findings_by_check(report, CHECK_PERCEPTUAL_NEAR_DUPLICATE)

    assert len(findings) == 1
    assert findings[0].severity == SEVERITY_INFO
    assert "imagehash" in findings[0].detail


def test_run_perceptual_false_omits_check(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    report = run_leakage_audit(tmp_path, run_perceptual=False)

    assert CHECK_PERCEPTUAL_NEAR_DUPLICATE not in report.checks_performed


# -- reporting / serialisation -----------------------------------------------


def test_report_to_dict_is_json_serialisable(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    report = run_leakage_audit(tmp_path, run_perceptual=False, source="cfg/run.yaml")

    payload = report.to_dict()
    assert payload["schema_version"] == AUDIT_SCHEMA_VERSION
    assert payload["source"] == "cfg/run.yaml"
    assert isinstance(payload["findings"], list)
    assert isinstance(payload["affected_sample_ids"], list)
    text = json.dumps(payload)
    assert json.loads(text)["ok"] == payload["ok"]


def test_report_to_yaml_is_stable(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    shared = _png_bytes(42)
    _write_sample(tmp_path, "train", "dup", image_seed=5, image_bytes=shared)
    _write_sample(tmp_path, "val", "dup", image_seed=6, image_bytes=shared)

    first = report_to_yaml(run_leakage_audit(tmp_path, run_perceptual=False))
    second = report_to_yaml(run_leakage_audit(tmp_path, run_perceptual=False))
    assert first == second
    assert first.endswith("\n")
    assert "schema_version: 1" in first


def test_run_leakage_audit_is_deterministic(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    group_map = {
        "train:s0": "g1",
        "train:s1": "g1",
        "val:s0": "g1",
        "test:s0": "g2",
    }

    a = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)
    b = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)

    assert a.to_dict() == b.to_dict()
    assert [f.sample_ids for f in a.findings] == [f.sample_ids for f in b.findings]


def test_findings_ordered_severity_then_check(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    shared = _png_bytes(4)
    _write_sample(tmp_path, "train", "d", image_seed=1, image_bytes=shared)
    _write_sample(tmp_path, "val", "d", image_seed=2, image_bytes=shared)
    group_map = {"train:s0": "g1", "val:s0": "g1"}

    report = run_leakage_audit(tmp_path, run_perceptual=False, group_map=group_map)
    severities = [f.severity for f in report.findings]

    rank = {SEVERITY_ERROR: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}
    assert severities == sorted(severities, key=rank.get)


def test_write_report_file(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    report = run_leakage_audit(tmp_path, run_perceptual=False)

    out = tmp_path / "out" / "audit" / "report.yaml"
    written = write_report_file(report, out)

    assert written == out
    assert out.is_file()
    assert out.read_text(encoding="utf-8") == report_to_yaml(report)


def test_report_counts_are_consistent(tmp_path: Path) -> None:
    _clean_dataset(tmp_path)
    shared = _png_bytes(11)
    _write_sample(tmp_path, "train", "d", image_seed=1, image_bytes=shared)
    _write_sample(tmp_path, "val", "d", image_seed=2, image_bytes=shared)
    _write_sample(tmp_path, "train", "orphan", image_seed=3, mask=False)

    report = run_leakage_audit(tmp_path, run_perceptual=False)
    assert report.error_count == sum(
        1 for f in report.findings if f.severity == SEVERITY_ERROR
    )
    assert report.warning_count == sum(
        1 for f in report.findings if f.severity == SEVERITY_WARNING
    )
    # one exact-duplicate error + one pair-id warning
    assert report.error_count == 1
    assert report.warning_count == 1
    assert not report.ok
    assert set(report.affected_sample_ids) == {
        "train:d",
        "val:d",
        "train:orphan",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
