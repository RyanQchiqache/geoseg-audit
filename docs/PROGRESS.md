# GeoSegAudit — Progress Ledger (GSA-001)

**Purpose:** freeze the verified baseline and record a durable, evidence-backed
progress ledger so future sessions start from confirmed state, not assumptions.
This is a *record*, not a plan: every line is backed by executed output or a
file path + line reference in the live repository.
**Created:** 2026-12-14
**Status:** GSA-000 ACCEPTED. GSA-001 baseline FROZEN. GSA-002 ACCEPTED. GSA-003 COMPLETE. GSA-006 COMPLETE. GSA-007 COMPLETE. GSA-008 COMPLETE + ACCEPTED.

---

## 1. Frozen baseline

| Item | Value | Verified |
|---|---|---|
| Baseline HEAD (original GSA-001 freeze) | `121fd78` (`121fd789b841f799162e313362a897212cbfa21f`) | `git rev-parse 121fd78` |
| Current HEAD | `8f70b4b` "Add schema metadata and leakage audit milestones" (GSA-000/002/003/006/007 committed) | `git rev-parse HEAD` |
| Branch | `main` | `git branch -vv` |
| Tracked working tree | clean except GSA-008 (below) | `git status --short` |
| Baseline tag | `thesis-baseline-v1` -> `7171e6e864724ae6a10a3d50f8a6242c16ddbc00` | `git rev-parse thesis-baseline-v1^{commit}` |
| Test count | **418 passed** (0 failed, 0 errors) — 386 pre-GSA-008 + 32 GSA-008 (27 spatial + 5 manifest integration) | full CPU suite |

### Exact CPU test command (frozen)

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider
```

### Verified results (this session, 2026-12-14)

- `git diff --check` -> clean, exit 0 (no whitespace / conflict-marker issues).
- Full CPU suite -> **418 passed in 11.75s** (exit 0) — 386 pre-GSA-008
  (356 baseline + 2 GSA-003 + 18 GSA-006 + 10 GSA-007) + 32 GSA-008
  (27 `tests/test_spatial_validation.py` + 5
  `tests/test_manifest_spatial_integration.py`).
- Targeted GSA-008: `tests/test_spatial_validation.py` -> **27 passed**;
  `tests/test_manifest_spatial_integration.py tests/test_manifest.py
  tests/test_manifest_metadata_integration.py
  tests/test_manifest_leakage_integration.py tests/test_spatial_validation.py`
  -> **54 passed** (backward compat confirmed).
- No-geo import check (shapely/pyproj blocked): package imports cleanly,
  `geo_available() is False`, `validate_spatial_metadata(crs, footprint)`
  -> `unavailable` (no `ImportError`), `validate_spatial_metadata()` ->
  `missing`, `to_dict()` JSON-serialisable.

### Tracked working-tree modifications (intentional, NOT committed)

GSA-000/002/003/006/007 are COMMITTED at `8f70b4b` "Add schema metadata and
leakage audit milestones" (the current HEAD). Only GSA-008 is still uncommitted
(ACCEPTED by owner; commit deferred pending owner authorization). None of the
GSA-008 changes are committed, pushed, or tagged without explicit owner
authorization:

```
M pyproject.toml                             (GSA-008: +[geo] optional group shapely/pyproj)
M src/aerial_seg_lab/data/__init__.py        (GSA-008: +spatial exports)
M src/aerial_seg_lab/__init__.py             (GSA-008: +spatial top-level exports)
M src/aerial_seg_lab/manifest.py             (GSA-008: +spatial_validation block)
?? src/aerial_seg_lab/data/spatial.py        (GSA-008: NEW spatial validation module)
?? tests/test_spatial_validation.py          (GSA-008: 27 tests)
?? tests/test_manifest_spatial_integration.py(GSA-008: 5 manifest integration tests)
```

---

## 2. Untracked local files (present, intentionally NOT committed)

```
?? .opencode/
?? AGENTS.md
?? GeoSegAudit_25_markdown_specs/
?? docs/AI_HANDOFF.md
?? docs/AI_MEMORY.md
?? docs/GEOSegAUDIT_RECONCILIATION.md   (GSA-000 deliverable)
?? docs/deep-research-report1.md
?? docs/PROGRESS.md                     (this ledger, new)
```

These are local/spec/memory artifacts. None are part of the committed baseline;
they must not be committed, pushed, or tagged without explicit owner authorization.

---

## 3. Task classifications (from GSA-000 reconciliation)

Source: `docs/GEOSegAUDIT_RECONCILIATION.md` (GSA-000 deliverable, accepted).
Legend: COMPLETE = code + passing tests present; PARTIAL = some acceptance
surface present; MISSING = no code/tests; BLOCKED = gated on owner/data/budget;
SPEC_ONLY = exists only as a proposal in the 25-file spec.

### COMPLETE (do not re-implement)
- **GSA-000** — spec/repo inspection (this reconciliation is its artifact).
- **GSA-002** — research & protocol review **ACCEPTED** (deliverable:
  `docs/RESEARCH_REVIEW_GSA002.md`; reference verification table with 2 spec-03
  corrections, competitor matrix, frozen semantic-v1 scope, novelty boundaries).
- **GSA-003** — versioned schema inventory **COMPLETE** (deliverable:
  `docs/SCHEMA_INVENTORY_GSA003.md`; 6 schemas inventoried; +2 compatibility
  tests in `tests/test_config.py`).
- **GSA-006** — dataset metadata contract **COMPLETE** (G1). Extended
  `data/card.py` `DatasetCard` with 5 optional, explicitly nullable fields —
  `scene_group_id`, `sample_id_provenance`, `crs`, `footprint`,
  `geography_status` (one of `known`/`unknown`/`unavailable`) — plus a
  `GEOGRAPHY_STATUSES` constant and a `_geography_status` validator.
  Backward compatible (all new fields default to `None`, old cards load
  unchanged). Updated deterministic `card_to_yaml` serialization and the
  `manifest.py` `dataset_card` block. No geography inferred from filenames;
  no geospatial dependency added; no CRS validation, spatial intersection,
  buffer, or split generation implemented. +18 tests across
   `tests/test_dataset_card.py` and `tests/test_manifest_metadata_integration.py`.
   376 passed at that point.
- **GSA-008** — spatial metadata validation **COMPLETE + ACCEPTED 2026-12-14.**
  New `src/aerial_seg_lab/data/spatial.py`: optional `[geo]` group
  (Shapely>=2.0,<3, pyproj>=3.6,<4) added to pyproject.toml (base deps
  UNCHANGED); lazy imports only in the spatial path. Canonical entry
  `validate_spatial_metadata(*, crs=None, footprint=None)` ->
  `SpatialValidationResult` (frozen dataclass: status, detail, crs, footprint,
  ok, is_error, to_dict; `SPATIAL_SCHEMA_VERSION=1`). 6 statuses, first-match
  priority: `missing` (not BOTH crs+footprint present) > `unavailable`
  (both present but shapely/pyproj absent) > `invalid_crs` >
  `malformed_geometry` > `crs_mismatch` > `valid`. CRS parsed via
  `pyproj.CRS.from_user_input`; footprint via `shapely.from_wkt` /
  `shapely.from_geojson` (string; GeoJSON detected by leading `{`/`[`). Mismatch
  heuristic: geographic CRS -> coords must be |lon|<=180,|lat|<=90; projected
  CRS -> all-|x|,|y|<=180 degree-scale coords = mismatch. NO geographic info
  inferred from filenames; NO spatial overlap/buffer/distance/split generation
  (those are GSA-009/010). `validate_card_spatial(card)` reads
  `card.crs`/`card.footprint` and delegates. `geo_available()` reflects the
  [geo] deps. Wired into `manifest.py` `build_run_manifest` as optional
  `spatial_validation` block (None default -> manifest byte-identical when
  omitted). Re-exported from data/__init__.py + top-level __init__.py. +32
  tests: `tests/test_spatial_validation.py` (27) +
  `tests/test_manifest_spatial_integration.py` (5). 418 passed.
- **GSA-007** — duplicate/group audit hardening **COMPLETE**. Hardened
   `data/leakage_audit.py`: new `parent_group_overlap` check (hierarchical
   group IDs whose shared parent/ancestor spans >1 split, e.g. `scene-A/tile-01`
   vs `scene-A/tile-02` -> parent `scene-A`, ERROR) and new `unavailable_group`
   check (no group map, INFO) now distinct from `missing_group` (partial map,
   WARNING). 5 distinguishable categories: exact_duplicate / pair_id /
   cross_split_group + parent_group_overlap / missing_group / unavailable_group.
   `_group_ancestors` helper. No CRS/footprint/spatial ops, no new deps. +10
   tests across `tests/test_leakage_audit.py` (+9) and
   `tests/test_manifest_leakage_integration.py` (+1). 386 passed.
- **GSA-004** — ontology validation (`data/ontology.py`, `data/ontologies.py`,
  `data/classes.py`).
- **GSA-005** — decoded shared-evaluator regression (golden IoU .5/1, macro
  .75, coverage .75 in `tests/test_cross_domain_decoded.py`).
- **GSA-016** — model compatibility + unified train/evaluate/predict CLI
  (`models/registry.py`, `models/training.py`, `cli.py`).

### PARTIAL (narrow scope before next steps)
- **GSA-001** — baseline + ledger (this document completes the ledger half;
  baseline replay is frozen above).
- **GSA-011** — canonical metrics (union/support/coverage + null semantics).
- **GSA-012** — boundary metric (legacy Boundary-F1 present; spec Boundary IoU
  missing).
- **GSA-017** — CPU end-to-end gate (single combined trace missing).

### MISSING (not started)
- **GSA-009** — spatial overlap & buffer.
- **GSA-010** — group/spatial split generator.
- **GSA-013** — calibration & uncertainty (ECE/NLL/Brier/entropy).
- **GSA-014** — grouped statistical analysis (pooled bootstrap, paired comparison).
- **GSA-015** — benchmark result package.
- **GSA-022** — CI / packaging / license gate.

### BLOCKED (owner / data / budget required)
- **GSA-018** — FLAIR/SkyScapes data & pilot protocol.
- **GSA-019** — cross-domain & taxonomy sensitivity.
- **GSA-020** — split sensitivity.
- **GSA-021** — multi-seed / reliability.

### SPEC_ONLY
- **GSA-023** — paper / release evidence.

---

## 4. Owner decisions still required

1. ~~GSA-002 scope~~ — **RESOLVED 2026-12-14.** GSA-002 ACCEPTED by owner.
2. ~~Geo dependency (GSA-008/009/010)~~ — **RESOLVED 2026-12-14 (GSA-008
   ACCEPTED).** Decision: `shapely` / `pyproj` are **OPTIONAL and lazily
   imported** — delivered as the optional `[geo]` group (Shapely>=2.0,<3,
   pyproj>=3.6,<4) with base dependencies UNCHANGED. They are imported only
   inside `spatial._parse_crs` / `spatial._parse_footprint`; `geo_available()`
   reports presence. Ordinary RGB datasets work without `[geo]`.
3. **Boundary metric definition (GSA-012):** confirm IoU-vs-F1, erosion width,
   and ignore/border handling before implementation.
4. **Calibration semantics (GSA-013):** confirm ECE binning, NLL clipping,
   Brier aggregation, and the "unavailable vs 0" rule.
5. **Package name:** the committed package is `aerial-seg-lab` while the spec's
   working name is "GeoSegAudit". A rename is a breaking change (console script
   + import paths) and must NOT be done without explicit owner approval.

---

## 5. Next task

**GSA-002 ACCEPTED; GSA-003 COMPLETE; GSA-006 COMPLETE; GSA-007 COMPLETE;
GSA-008 COMPLETE + ACCEPTED.**
GSA-004 (ontology validation) is **verified already COMPLETE**
(`data/ontology.py`, `data/ontologies.py`, `data/classes.py` + tests) and must
not be re-implemented.

**GSA-008 is COMPLETE and ACCEPTED by the owner (2026-12-14).** Deliverables:
new `src/aerial_seg_lab/data/spatial.py` (CRS/footprint validation, 6 statuses,
lazy `[geo]` imports), `[geo]` optional group in pyproject.toml, `manifest.py`
`spatial_validation` block, exports in `data/__init__.py` + `__init__.py`,
+32 tests. 418 passed; no-geo import path verified clean. **NOT committed
(owner deferred the commit). No further GSA-008 scope was added; the plain
`DatasetCard` crs/footprint strings are acceptable because `spatial.py` owns
validation.** No CLI behavior was wired (only add it if GSA-009 requires it).

Remaining candidates per owner instruction from the reconciliation:

- **GSA-009** — spatial overlap & buffer. Consumes GSA-008's validated
  CRS/footprint. **MUST be started as its own separate task (not bundled into
  GSA-008); await owner go-ahead before starting.**
- **GSA-011 / GSA-012 / GSA-017** — remaining PARTIAL tasks (canonical metrics,
  boundary metric, CPU end-to-end gate).
- Other MISSING tasks (GSA-010/013/014/015/022) are unblocked on data but not
  yet started.

GSA-008 is ACCEPTED. Owner to confirm which task to start next (GSA-009
must be started separately). No GSA-004 re-work.

---

## 6. Guardrails carried into future sessions

- No commit, push, or tag without explicit owner authorization.
- Preserve unrelated working-tree changes; the tracked tree stays clean.
- Do not silently modify evaluation semantics or fabricate test results.
- Keep `SharedLabelMapping` (`data/shared.py`) and `OntologyMapping`
  (`data/ontology_mapping.py`) separate (different roles).
- Keep the framework torch-optional at the core; `models/` requires torch and
  stays lazily imported.
- Memory files are guidance; source code and executed tests are the source of
  truth.

## Compatibility-shim verification — 2026-12-14

- Branch: `feature/restructure-verify-legacy-shims`.
- Legacy import paths for `datasets`, `preprocessing`, `utilities`, and `models`
  resolve from the repository root and from `/tmp` with the repository on
  `PYTHONPATH`; corresponding `legacy.*` imports also resolve.
- The framework source contains no imports of legacy top-level packages.
- Full CPU suite: **421 passed, 1 skipped** (CUDA unavailable in this shell).
- Wheel inspection was attempted but blocked because the environment lacks the
  `build` module and the existing repository `build/` directory is read-only.
- No files were moved, deleted, or edited by this verification.
- Result: import/test gates pass; wheel gate remains pending in a writable build
  environment.

### Wheel gate follow-up

- Built a clean wheel from `git archive HEAD` in a writable temporary tree
  because the repository's existing `build/` directory is read-only.
- Wheel contained 28 entries for `aerial_seg_lab` and metadata only.
- No top-level `datasets/`, `models/`, `preprocessing/`, `utilities/`,
  `visualisation_app/`, or `legacy/` packages were included.
- Compatibility verification remains **PASS**: imports pass, tests pass, and
  wheel package boundaries are clean.

## Repository structure Step 6 — visualisation app (in review)

- Branch: `feature/restructure-visualisation-app`, based on updated main.
- Moved `visualisation_app/` to `apps/visualisation_app/` with Git history
  preserved; added the root compatibility shim and `apps/README.md`.
- Updated only the required `vis_app.py` repository-root anchor from
  `parents[1]` to `parents[2]`.
- Legacy and relocated helper-module imports resolve from the repository root
  and an external working directory. The Streamlit module was syntax/import
  checked without starting a Streamlit server; direct bare import executes the
  existing UI script and therefore emits Streamlit bare-mode warnings.
- Full CPU suite: **421 passed, 1 skipped** (CUDA unavailable).
- A wheel built from a temporary copy of the current tree contains 28 entries,
  only `aerial_seg_lab` and metadata; `apps/`, `visualisation_app/`, and all
  legacy top-level packages are absent.
- No commit or push has been made; Step 6 awaits review.

## Repository structure Step 8 — config and environment relocation (in review)

- Branch: `feature/restructure-config-env`, based on updated `main`.
- Moved `configs/config.yaml` to `legacy/configs/config.yaml` and
  `requirements.txt` to `legacy/requirements.txt`.
- Updated `legacy/utilities/config_loader.py` to resolve the relocated legacy
  configuration while preserving its public API and default filename.
- Config loading succeeds from the repository root and an external working
  directory; legacy compatibility imports pass.
- Full CPU suite: **421 passed, 1 skipped** (CUDA unavailable).
- A temporary-tree wheel contains 28 entries for `aerial_seg_lab` and metadata
  only; legacy/config/research/apps files are not packaged.
- No commit or push has been made; Step 8 awaits review.

## Repository structure Step 9 — unit-test relocation (in review)

- Branch: `feature/restructure-config-env`.
- Moved the 13 framework unit-test modules specified by the plan into
  `tests/unit/`; no integration or legacy tests were moved.
- Updated the relocated config-loader regression's path expectations to reflect
  `tests/unit/` and the Step 8 `legacy/configs/` location.
- Full CPU suite: **421 passed, 1 skipped** (CUDA unavailable).
- Source-only wheel check: 28 entries, with no tests, legacy, configs, apps, or
  research files packaged.
- No commit or push has been made; Step 9 awaits review.

## Repository structure Step 10 — integration-test relocation (in review)

- Moved the 12 integration-test modules specified by the plan into
  `tests/integration/`; unit tests remain in `tests/unit/` and legacy tests
  remain flat for Step 11.
- No test assertions or implementation behavior were changed.
- Full CPU suite: **421 passed, 1 skipped** (CUDA unavailable).
- Source-only wheel check: 28 entries, with no tests, legacy, configs, apps, or
  research files packaged.
- No commit or push has been made; Steps 8–10 await review.

## Repository structure Steps 11–12 — complete

- Moved the six remaining legacy regression tests into `tests/legacy/`.
- Added `legacy/README.md` and `tests/README.md` documenting the preserved
  legacy surface and the unit/integration/legacy test layout.
- Added the relocated legacy-config local-file pattern to `.gitignore`.
- Full CPU suite: **421 passed, 1 skipped** (CUDA unavailable); legacy subset:
  **33 passed, 1 skipped**.
- Root and external compatibility imports, `aerial_seg_lab doctor`, and the
  source-only wheel check all pass. The wheel contains 28 entries: framework
  package plus metadata only.
- All restructuring steps are implemented locally. The canonical framework
  remains isolated under `src/aerial_seg_lab/`; old top-level imports are now a
  deliberate breaking change.

## Compatibility-shim removal (breaking cleanup, in review)

- Migrated all in-repository imports from the former top-level shims to
  canonical `legacy.*` and `apps.*` paths.
- Removed the five root shim packages: `datasets`, `preprocessing`,
  `utilities`, `models`, and `visualisation_app`.
- Full CPU suite remains **421 passed, 1 skipped**; canonical imports from the
  repository root and an external CWD pass.
- External scripts using the old top-level imports must migrate; the root and
  legacy READMEs document the new paths.

## Dataset-onboarding Milestone 1 — inspection API (implemented, in review)

- Branch: `feature/dataset-intake-inspection` (from `origin/main` @ `1b76c87`).
- Plan: `docs/DATASET_ONBOARDING_TILING_ROADMAP.md`.
- New `src/aerial_seg_lab/data/intake.py`: public, ontology-free, deterministic
  folder-dataset inspection API.
  - `inspect_dataset(root, *, splits=None)` -> `DatasetInspectionReport`.
  - `write_inspection_report(report, path)` -> deterministic sorted-keys JSON.
  - `INTAKE_SCHEMA_VERSION=1`; `SplitInspection` + `DatasetInspectionReport`
    are frozen `slots` dataclasses with `to_dict()`.
  - Reuses `folder.py` private helpers (`_relative_sample_id`, `_is_image`,
    `_is_mask`, `_KNOWN_SPLITS`). Pillow + NumPy only (no torch/cv2/rasterio).
  - Channel detection uses the ORIGINAL Pillow mode (`_MODE_CHANNELS`:
    1/L/I/F/P -> 1, RGB -> 3, RGBA/RGBX/CMYK -> 4), NOT `convert("RGB")`.
    `P` (palette/indexed) is treated as one indexed channel (common in
    segmentation datasets) and the original mode is preserved in the report
    via a new `image_modes` field; genuinely unsupported modes (e.g. `LA`)
    raise a clear `ValueError`.
- Semantics (verified): split is *labeled* iff `masks/<split>/` exists else
  *prediction*; a prediction split has no expected masks (nothing "missing");
  image channels/formats/dimensions reported for all images; unique raw mask IDs
  reported for labeled splits only; duplicate-ID and image/mask dimension
  mismatches detected; splits auto-discovered from `images/` subdirs (explicit
  `splits=` reports absent ones with `exists=False`).
- Exports added to `data/__init__.py` + top-level `__init__.py`.
- Tests: `tests/unit/test_dataset_intake.py` (**26 passed**, incl. channel
  detection + palette-mode regression tests); full CPU suite **448 passed**
  (was 422; +26, no regressions); `git diff --check` clean (exit 0).
- No commit/push/tag; awaits owner review. Milestone 2 (onboarding: classes.yaml
  / config generation + CLI) not started (owner go-ahead required).

## Dataset-onboarding Milestone 3 — safe folder/ZIP intake + staging (implemented, in review)

- Branch: `feature/dataset-zip-folder-intake` (from `origin/main` @ `2a7e2a9`,
  which includes Milestone 1 `f201644` and Milestone 2 `611a570`).
- Plan: `docs/DATASET_ONBOARDING_TILING_ROADMAP.md` (Stage 1).
- New `src/aerial_seg_lab/data/staging.py` (stdlib + Pillow + NumPy; NO
  torch/cv2/rasterio; reuses `intake.inspect_dataset` +
  `onboarding.onboard_dataset`).
  - `stage_dataset(source, *, staging_root=None, copy_directory=False,
    inspect=True, onboard=False, onboarding_kwargs=None, max_archive_bytes=...,
    max_extracted_bytes=..., max_file_count=...)` -> `StagingReport`.
  - `cleanup_staging(path, *, staging_root=None)` -> bool (rmtree only if the
    target is strictly inside the staging base).
  - `write_staging_report(report, path)` -> deterministic JSON;
    `STAGING_SCHEMA_VERSION=1`.
  - `StagingReport` is a frozen `slots` dataclass (`ok` property, `to_dict()`);
    `StagingError` / `UnsupportedArchiveError` / `MalformedArchiveError`.
  - Defaults: `DEFAULT_MAX_ARCHIVE_BYTES=100MiB`,
    `DEFAULT_MAX_EXTRACTED_BYTES=500MiB`, `DEFAULT_MAX_FILE_COUNT=20000`
    (all overridable).
- Source: directory (preserved in place by default, warning emitted;
  `copy_directory=True` copies) OR `.zip`. Non-zip file ->
  `UnsupportedArchiveError`; missing source -> `FileNotFoundError`.
- Safe ZIP extraction (NOT `extractall`): per-member rejection of absolute
  paths (unix + Windows), `..` traversal, symlink entries (`external_attr`),
  special files, and duplicate member paths; post-extraction symlink re-scan;
  `is_relative_to` containment on every dest; enforces archive/extracted-size
  and file-count limits.
- Staging-base safety: base auto-created; REFUSED if inside the repo (walk up
  to `.git`) or inside the source dataset / archive dir (never extracts into
  user data dir). Deterministic staging dir name
  `aerial_seg_staging_<sha256(source)[:16]>`.
- Reuse: `inspect=True` -> `inspect_dataset(detected_root).to_dict()`;
  `onboard=True` -> `onboard_dataset(...).to_dict()`. Inspection/onboarding
  failures are captured into `report.errors` (not raised); staging errors
  always raise. Dataset root = single wrapper dir holding `images/`|`masks/`
  peeled, else the staging root.
- No CLI (Stage 4), no tiling/reconstruction, no training changes, no new base
  deps. Exports added to `data/__init__.py` + top-level `__init__.py`.
- Tests: `tests/unit/test_dataset_staging.py` (**32 passed**: directory/zip/nested
  roots, onboarding reuse + failure capture + classes.yaml preservation, unsafe
  paths [traversal/absolute/Windows-absolute/duplicate/symlink/post-scan], limits
  [archive/extracted/filecount], invalid sources [malformed/unsupported/missing/
  repo-refuse/inside-source-refuse], reports + cleanup, exports).
- Full CPU suite: **532 passed** (was 500; +32, no regressions).
- No commit/push/tag; awaits owner review. Tiling/reconstruction (Stage 2) and
  CLI (Stage 4) not started.

## Dataset-onboarding Milestone 4A — model-independent image tiling (implemented, in review)

- Branch: `feature/dataset-tiling-preparation` (from `origin/main` @ `d483d19`,
  which includes Milestone 3 `72a9cda`).
- Plan: `docs/DATASET_ONBOARDING_TILING_ROADMAP.md` (Stage 2, tiling only).
- New `src/aerial_seg_lab/data/tiling.py` (stdlib + Pillow + NumPy; NO
  torch/cv2/rasterio; reuses `folder._is_image` / `_is_mask` /
  `_relative_sample_id`).
  - `tile_dataset(root, *, tile_size, overlap=None, stride=None,
    splits=None, image_pad_value=0, mask_pad_value=255, reject_small=False,
    output_root=None) -> TilingReport`.
  - `TilingReport` (frozen `slots` dataclass, `ok` / `tile_count` properties,
    `tiles_for_split(split)`, `to_dict()`); `TileRecord` (frozen `slots`,
    `to_dict()`); `TilingError`.
  - `write_tile_manifest(report, path)` -> `tile_manifest.json`
    (deterministic `sort_keys=True, indent=2`); `read_tile_manifest(path)`.
  - Constants: `TILING_SCHEMA_VERSION=1`, `DEFAULT_IMAGE_PAD_VALUE=0`,
    `DEFAULT_MASK_PAD_VALUE=255`, `MANIFEST_FILE_NAME="tile_manifest.json"`,
    `SUPPORTED_IMAGE_MODES=("L","P","RGB","RGBA","RGBX")`.
- Tiling semantics (DLR `patchify_image_or_masks` compatibility reference):
  `stride = int(tile_size * (1 - overlap))`; pad right/bottom to a multiple of
  `tile_size` (image fill 0, mask fill 255); tile origins
  `range(0, padded_dim - tile_size + 1, stride)`; row-major order. Image and
  mask are cut from the SAME padded grid so windows always align.
- **Image mode/channel preservation** (correction 1): images are decoded,
  padded, cropped and re-saved in their *original* mode — never converted to
  RGB. Supported modes `L`, `P`, `RGB`, `RGBA`, `RGBX` (other modes, e.g. `LA`,
  are   rejected with a report error). The original `image_mode` and
  `image_channels` are recorded on every `TileRecord`. For `P` images the
  **palette table** (a fresh `P` image has Pillow's blank default) and any
  per-index transparency are copied onto the padded image and retained through
  crop/save, with pixel indices unchanged. PNG cannot encode `RGBX` (4th band
  is filler), so `RGBX` tiles are written as `RGBA` while the manifest still
  records `RGBX` / 4 channels; no real data is lost.
- **Labeled-split pairing** (correction 2): if `masks/<split>/` exists, every
  image must have a matching mask — a missing mask is a deterministic report
  error (`missing mask in split ...`) and never yields an image-only training
  tile. Masks with no matching image are also reported (`unmatched mask in
  split ...`). Splits with no `masks/<split>/` directory are not labeled and
  tile images without masks (no pairing errors).
- Output layout: `<output_root>/images/<split>/<tile_id>.png` and
  `<output_root>/masks/<split>/<tile_id>.png`; manifest at
  `<output_root>/tile_manifest.json`. Tile ID
  `{sample_id}__row{row}_col{col}_y{y}_x{x}` (deterministic). `output_root`
  defaults to `<root>/tiles`; must differ from the dataset root.
- Determinism: canonical split order (train, val, test, then alphabetical),
  samples sorted by ID, tiles row-major.
- Errors: invalid config / missing root / `output_root == root` raise
  `TilingError`; per-sample issues (undecodable image/mask, unsupported image
  mode, image-mask dimension mismatch, missing mask in a labeled split, unmatched
  mask, `reject_small=True` on a sub-tile image) are captured into
  `report.errors` (not raised). `reject_small=False` (default) pads small
  images to a single tile.
- No CLI (Stage 4), no tiling-prediction / overlap reconstruction (Stage 3),
  no training changes, no new base deps. Exports added to `data/__init__.py` +
  top-level `__init__.py` (incl. `SUPPORTED_IMAGE_MODES`).
- Tests: `tests/unit/test_dataset_tiling.py` (**50 passed**: no-overlap grid,
  50% overlap -> stride, explicit stride, zero-overlap equivalence, non-divisible
  dims + right/bottom padding, image-zero / mask-255 pad values, image-mask window
  alignment, tile IDs, determinism, split preservation, small-image pad/reject
  paths,   invalid params, source-group isolation, exports; plus mode preservation
  for grayscale / palette (incl. palette-table + transparency round-trip) /
  RGB / RGBA / RGBX + unsupported-mode rejection, and labeled-split pairing for
  missing mask / unmatched mask / fully paired / unlabeled split).
- Full CPU suite: **583 passed** (was 532 before 4A; +51, no regressions).
- No commit/push/tag; awaits owner review. Overlap reconstruction (Stage 3) and
  CLI (Stage 4) not started.

## Dataset-onboarding Milestone 4B — overlap-aware tile reconstruction (implemented, in review)

- Branch: `feature/dataset-tiled-reconstruction` (from `origin/main` @ `7be5266`,
  which includes Milestone 4A merged).
- Plan: `docs/DATASET_ONBOARDING_TILING_ROADMAP.md` (Stage 3, reconstruction only).
- New `src/aerial_seg_lab/data/reconstruction.py` (stdlib + NumPy + Pillow; NO
  torch/cv2/rasterio; inverts the tiling geometry from `tiling.py`).
  - `reconstruct_predictions(manifest, predictions, *, blend_mode="vote",
    ignore_value=255, class_range=None, weights=None, strict=True)
    -> tuple[np.ndarray, ReconstructionReport]`.
  - `reconstruct_dataset(manifest, predictions, *, ...)
    -> list[tuple[np.ndarray, ReconstructionReport]]` (one per `(sample_id,
    split)` group, canonical split order).
  - `save_reconstruction(array, output_root, sample_id, split, *, kind,
    report=None) -> Path`; `write_reconstruction_report(report, path) -> Path`.
  - `ReconstructionError(ValueError)`; `ReconstructionReport` (frozen
    `slots` dataclass, `ok` property, `to_dict()`); `RECONSTRUCTION_SCHEMA_VERSION=1`,
    `RECONSTRUCTION_MANIFEST_NAME="reconstruction_manifest.json"`.
- Reconstruction semantics:
  - `blend_mode="vote"` (class masks): per-pixel majority vote over class
    indices; ties break to the LOWER class index (labels sorted before
    `argmax`). Ignore-value votes are tallied separately and never beat a real
    class; a pixel with no class votes and ignore votes resolves to
    `ignore_value`; no votes at all resolves to `0` (background).
  - `blend_mode="average"` (logits/probabilities): per-pixel weighted mean
    `sum(w*value)/sum(w)`; uncovered pixels -> `0.0`.
  - Weights: `None` (uniform `1.0`), a single float, a sequence, or a
    `Mapping[tile_id, float]`; only meaningful for `average` mode.
  - Canvas is allocated at the PADDED size so windows that extend into the
    padding region place correctly, then cropped to the original H x W
    (padding removal).
  - `strict=True` (default) raises `ReconstructionError` on missing tiles,
    duplicate tile IDs, out-of-bounds coordinates, dimension/rank mismatch, or
    class-range violation; `strict=False` records them in `report.errors`.
    Out-of-bounds tiles are skipped from placement in both modes.
  - Coverage diagnostics: `single_covered_pixels`, `multi_covered_pixels`,
    `uncovered_pixels`, `overlap_weighted_pixels`.
  - Deterministic: stable to tile order (label-sorted voting, fixed accumulation).
  - No CLI (Stage 4), no tiled inference/training, no new base deps. Exports
    added to `data/__init__.py` + top-level `__init__.py`.
- Tests: `tests/unit/test_dataset_reconstruction.py` (**32 passed**: no-overlap
  identity, 50% overlap averaging, majority voting + tie-break, padding removal,
  uncovered pixels, missing tile strict/lenient, duplicate ID strict/lenient,
  OOB strict/lenient, incompatible dims/rank, incompatible class range
  strict/lenient, determinism, ignore-label behaviour (3), multi-sample,
  save mask PNG / tensor .npy, write report JSON, empty manifest, no
  predictions, bad blend mode / ignore value / class range / weights length,
  weights applied, exports, report type).
- Full CPU suite: **615 passed** (was 583 before 4B; +32, no regressions).
  `git diff --check` clean (exit 0).
- No commit/push/tag; awaits owner review. CLI (Stage 4) not started.

## Dataset-onboarding Milestone 4C — dataset-init CLI (implemented, in review)

- Branch: `feature/dataset-init-cli` (from `origin/main` @ `7be5266`, which
  includes Milestones 4A + 4B).
- Plan: `docs/DATASET_ONBOARDING_TILING_ROADMAP.md` (Stage 4, CLI only).
- Modified `src/aerial_seg_lab/cli.py` ONLY (no new implementation modules; the
  CLI is a thin wrapper over existing public APIs — no logic duplication, no
  schema change, no new base deps, no torch/cv2/rasterio):
  - `aerial-seg init --dataset DIR_OR_ZIP [--output PROJ] [--staging-root BASE]
    [--copy-directory] [--project-name NAME] [--seed N] [--device cpu|cuda]
    [--in-channels N] [--max-archive-bytes N] [--max-extracted-bytes N]
    [--max-file-count N]` -> exit 0 (prints a deterministic combined JSON report:
    `staging` + `inspection` + `onboarding`, plus generated
    `classes.yaml`/`config.yaml`/`initialization_manifest.json` paths) or exit 2
    (`ValueError` / `OSError` / `StagingError` / `UnsupportedArchiveError` /
    `MalformedArchiveError` / `OnboardingError` / `FileNotFoundError` /
    `NotADirectoryError`).
    - `--output PROJ` stages the source, then `shutil.copytree`'s it into a fresh
      `PROJ`, and runs inspection + onboarding THERE (the source is never modified).
      Refused (exit 2 / `ValueError`) when `PROJ` already exists, when it
      contains/is contained by the source, or when the source has symlinks.
      Without `--output`, `onboard_dataset` writes into the dataset root (in
      place) and a ZIP is staged under the system temp dir.
    - `initialization_manifest.json` is written into the final dataset root.
  - `aerial-seg prepare --config CFG [--tile-size N] [--overlap F] [--stride N]
    [--image-pad-value N] [--mask-pad-value N] [--reject-small]
    [--output-root DIR] [--split NAME ...]` -> exit 0 (deterministic preparation
    manifest: `ontology` + `data` validation + optional `tiling`, plus
    `prepared_config`, `training_command`, `manifest_path`) or exit 2
    (`ConfigError` / `TilingError` / `FileNotFoundError` / `NotADirectoryError`
    / `ValueError`).
    - With `--tile-size N`: writes `<tiles>/tile_manifest.json`, a validated
      `prepared_config.yaml` (data.root -> the tile dir, absolute classes_yaml),
      and a `preparation_manifest.json`, all under the tiling output root
      (default `<dataset_root>/tiles`). The original config file is never
      modified. `training_command` = `aerial-seg train --config <shlex-quoted
      prepared_config>`.
    - Without `--tile-size`: no tiles, no `prepared_config.yaml`; a
      `preparation_manifest.json` is written beside the source config and
      `training_command` points at that source config.
    - Fails (exit 2) on invalid data (`data_report.ok` is False) BEFORE writing
      any tiles / prepared config / manifest.
  - `_init_report()` sequences `stage_dataset` -> `inspect_dataset` ->
    `onboard_dataset` (+ optional `shutil.copytree` into `--output`);
    `_prepare_report()` runs `load_experiment_config` (rejects non-folder adapter)
    -> `_data_validate_report` -> optional `tile_dataset` -> writes the
    `prepared_config.yaml` + `preparation_manifest.json`. Both import the data
    APIs LAZILY so the CLI stays torch-optional.
  - Exit codes and all pre-existing commands (`doctor`, `ontology`,
    `config validate`, `data validate`, `train`, `evaluate`, `predict`) are
    preserved unchanged.
- Design decisions:
  - `TilingConfig` is NOT added to `schema.py`; tiling params are CLI-only flags
    on `prepare` (avoids a config-schema change).
  - `init --output` is the persistent-project path: the staged source is COPIED
    into a brand-new directory and onboarding runs there (source untouched);
    `--staging-root` controls the ZIP-extraction location.
  - `prepare` writes durable artifacts to disk (not stdout-only): a validated
    `prepared_config.yaml` + `preparation_manifest.json` when tiling runs, and a
    `preparation_manifest.json` (beside the source config) when it does not.
  - Reports carry no timestamps; re-running on identical FRESH input at the same
    path yields byte-identical generated + prepared artifacts.
- Tests: `tests/integration/test_init_prepare_cli.py` (**42 passed**; the prior
  29 plus 13 new). New coverage this session:
  - `init --output`: folder + ZIP sources create the project (source unmodified);
    a valid user `classes.yaml` and a non-dataset file are preserved byte-for-byte;
    the ZIP project stays loadable after `cleanup_staging`; an existing `--output`
    dir is refused (exit 2, sentinel file preserved).
  - `prepare --tile-size`: writes `prepared_config.yaml` + `preparation_manifest.json`
    under the tile dir; the prepared config resolves to the tiled dataset (the
    original still points at the source, and its file text is unchanged);
    `training_command` matches the exact documented form; the on-disk manifest
    equals the stdout report; no-tiling writes a manifest beside the source config.
  - invalid dataset (labeled image with no mask): `prepare` exits 2 and leaves NO
    tiles / prepared config / preparation manifest.
  - config location-independence: the generated and prepared configs both load
    (`check_paths=True`) from an unrelated CWD; the prepared config uses absolute
    `data.root` / `data.classes_yaml`.
  - determinism: identical fresh inputs at the same path -> byte-identical
    `classes.yaml` / `config.yaml` / `initialization_manifest.json` /
    `tiles/prepared_config.yaml` / `tiles/preparation_manifest.json`.
- Exact test commands (this session):
  - `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 bench_venv/bin/python -B
    -m pytest tests/integration/test_init_prepare_cli.py -q -p no:cacheprovider`
    -> **42 passed** (in 2.51s).
  - `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 bench_venv/bin/python -B
    -m pytest -q -p no:cacheprovider` -> **684 passed, 1 skipped** (CUDA
    unavailable) in 14.32s.
  - `git diff --check` -> clean (exit 0).
- No commit/push/tag; awaits owner review.
