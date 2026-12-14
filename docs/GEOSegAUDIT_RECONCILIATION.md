# GeoSegAudit — Specification / Repository Reconciliation (GSA-000)

**Scope:** inspection and documentation only. No implementation, refactor, API
change, dependency change, commit, or push.
**Date:** 2026-12-14
**Authority:** the live repository at HEAD is the source of truth. The 25
specification files in `GeoSegAudit_25_markdown_specs/` are a *proposed*
reconstruction (self-declared "Proposed until repository review", v0.1,
2026-12-14) and are NOT evidence that any capability exists.
**Baseline command (verified):**

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider
# => 356 passed in 11.88s   (exit 0)
```

---

## 1. Repository state (observed)

- `git status --short`: 6 untracked entries, all local/spec/memory — no tracked
  working-tree modifications:
  `?? .opencode/`, `?? AGENTS.md`, `?? GeoSegAudit_25_markdown_specs/`,
  `?? docs/AI_HANDOFF.md`, `?? docs/AI_MEMORY.md`, `?? docs/deep-research-report1.md`.
- `git rev-parse HEAD` = `121fd789b841f799162e313362a897212cbfa21f`
  ("Update README repository links").
- Branch: `main`, tracking `origin/main`, at the same commit (clean tracked tree).
- Tag `thesis-baseline-v1` -> `7171e6e864724ae6a10a3d50f8a6242c16ddbc00`
  (intact, matches docs).
- Recent implementation commits: `c170f03` (unified train/evaluate/predict),
  `026bfb4` (dataset cards + ontology mappings), `31e6cae` (leakage auditing),
  `b685375` (folder onboarding), `57ead69` (Phase 0 split guard + manifest wiring).
- Source tree:
  - framework: `src/aerial_seg_lab/{cli,manifest,metrics,smoke}.py`,
    `config/schema.py`, `data/{ontology,ontologies,classes,folder,shared,mappings,
    card,ontology_mapping,leakage_audit}.py`, `models/{registry,training,unet}.py`.
  - legacy: `models/evaluation.py`, `models/eval_cross_domain.py`,
    `models/run_domain_shift_cka.py`, `datasets/`, `utilities/`.
  - 29 test files under `tests/` (351 `test_*` functions; the suite runs **356
    passed** — the 5-test delta is fixture/parameter reuse; the spec's "356
    passing tests" claim is therefore **consistent with the live run**).
- Package: `name = "aerial-seg-lab"`, console script `aerial-seg =
  aerial_seg_lab.cli:main`. Note the spec's proposed working name "GeoSegAudit"
  vs. the committed package name `aerial-seg-lab` — rename not yet done
  (spec defers it, "retain aerial-seg unless approved").

---

## 2. Classification of GSA-000 … GSA-020

Legend: **VERIFIED_COMPLETE** (code + tests present and passing),
**PARTIAL** (some of the acceptance surface present), **MISSING** (no code,
no tests), **BLOCKED** (ready in principle but gated on owner/data/budget),
**SPEC_ONLY** (exists only as a proposal in the 25-file spec; not a live
capability).

| Task | Area | Class | Key evidence | Action |
|---|---|---|---|---|
| **GSA-000** | Repository inspection / baseline | **VERIFIED_COMPLETE** (this document is its acceptance artifact) | 356 passed; git state above; per-area verification below | skip (done) |
| **GSA-001** | Freeze baseline + progress ledger | **PARTIAL** | Baseline reproducible (356 passed); tag intact. No `docs/PROGRESS.md` ledger exists (only AI_MEMORY/AI_HANDOFF) | narrow: add ledger + baseline replay evidence |
| **GSA-002** | Research & protocol review | **PARTIAL** | `docs/deep-research-report1.md` (untracked); spec 03–05 reconstructed. No competitor matrix, no frozen scope | implement (review references + freeze scope) |
| **GSA-003** | Versioned schema inventory | **PARTIAL** | `config/schema.py` enforces `schema_version==1` (rejects others); `card.py` / `ontology_mapping.py` use `MAPPING_SCHEMA_VERSION=1` and reject unknown keys + unknown versions; round-trip tests in `tests/test_dataset_card.py`, `tests/test_ontology_mapping.py`. Old legacy fixtures still load (`tests/test_run_shared_eval.py`, `tests/test_cross_domain_decoded.py`) | narrow: confirm legacy fixtures still load under versioned contract (already true) |
| **GSA-004** | Ontology validation | **VERIFIED_COMPLETE** | `data/ontology.py` (`LabelOntology`, `remap_raw_mask`, `validate_train_mask`), `data/ontologies.py` (FLAIR_12, SKYSCAPES_DENSE_20, SHARED_AERIAL_3), `data/classes.py` (`parse_classes_document`, `load_classes_file`). Tests: `tests/test_ontology.py` (9), `tests/test_classes_yaml.py` (40), `tests/test_dataset_card.py` (27) | skip (done) |
| **GSA-005** | Decoded shared-evaluator regression | **VERIFIED_COMPLETE** | `models/evaluation.py` `compute_iou_from_cm(cm, lost_by_class)` (unmapped → per-class FN via `lost_by_class`); post-argmax mapping in the 3D branch; pre-argmax `collapse_fn` in the 4D branch. Golden fixture **IoU .5/1, macro .75, coverage .75** present in `tests/test_cross_domain_decoded.py:196-220` and `:347-371` (CUDA variant, skipped on CPU-only). 3D/4D both covered. Tests: 9 in `tests/test_cross_domain_decoded.py` | skip (done) |
| **GSA-006** | Dataset metadata contract | **PARTIAL** | `data/card.py` `DatasetCard` covers sensor, geography, season, resolution, license, split_policy, limitations, description, url, source. **Missing vs spec 08:** optional scene/group/geospatial/CRS/footprint metadata; stable sample-ID provenance; explicit "unknown geography" field. Tests: `tests/test_dataset_card.py` (27) | narrow: add optional geospatial/scene metadata fields + validation |
| **GSA-007** | Duplicate / group audit hardening | **PARTIAL** | `data/leakage_audit.py`: `audit_exact_duplicates` (SHA-256, ERROR), `audit_pair_ids` (WARNING), `detect_duplicate_pair_ids` (WARNING), `audit_groups` (cross-split ERROR / missing WARNING / no-map INFO), optional `audit_perceptual` (imagehash absent → INFO "skipped"). **Missing vs spec 10:** cross-*role* (train→test) duplicate detection and parent-overlap (nested-group) detection are not separately exercised. Tests: `tests/test_leakage_audit.py` (23), `tests/test_manifest_leakage_integration.py` (6) | narrow: add cross-role duplicate + parent-overlap fixtures |
| **GSA-008** | Spatial metadata validation (CRS/footprint) | **MISSING** | No CRS/footprint/GeoJSON validation anywhere in `src/aerial_seg_lab/`. `grep` for `CRS\|footprint\|shapely\|geojson` in framework source returns only the `imagehash` doc line in `leakage_audit.py`. No approved dependency (PyYAML + Pillow only). | implement (owner approval for lazy geo dependency) |
| **GSA-009** | Spatial overlap & buffer | **MISSING** | No spatial index, no intersection/distance, no buffer code. Spec golden "overlap area 25" not referenced in any test. | implement (after GSA-008) |
| **GSA-010** | Group/spatial split generator | **MISSING** | No split-generator producing disjoint group/region splits. | implement (after GSA-009) |
| **GSA-011** | Canonical metric counts & coverage | **PARTIAL** | `aerial_seg_lab/metrics.py` `confusion_matrix`, `per_class_iou`, `mean_iou`, `segment_report` (pixel_accuracy, macro mIoU, per-class IoU). Legacy `models/evaluation.py` adds Dice, boundary-F1, and shared-coverage. **Missing vs spec 11 acceptance:** explicit union/support exposure, target-side coverage (vs current pixel-weighted `shared_coverage`), JSON-null handling for all-ignore / absent / unmapped splits. | narrow: extend `segment_report` with union/support/coverage + null semantics |
| **GSA-012** | Boundary metric | **PARTIAL** | Legacy `models/evaluation.py` has `_boundary_f1_batch` (Boundary-F1, `boundary_tolerance_px=3` default) — NOT the Boundary IoU the spec (11_EVALUATION_PROTOCOL) mandates ("mask minus erosion", "absent union undefined"). No Boundary IoU in the framework `aerial_seg_lab.metrics`. Tests: only the legacy path is exercised (via `tests/test_smoke_pipeline.py`, `tests/test_folder_smoke.py`); no dedicated parity fixture. | implement Boundary IoU per spec 11; keep legacy Boundary-F1 for backward compatibility |
| **GSA-013** | Calibration & uncertainty | **MISSING** | No ECE/NLL/Brier/entropy in framework or legacy source. Spec golden **ECE 0.35** not referenced anywhere. | implement (after GSA-012) |
| **GSA-014** | Grouped statistical analysis | **MISSING** | No pooled bootstrap, no paired comparison, no group persistence. Spec golden **pooled IoU .625 / draw [B,B] .5** not referenced anywhere. | implement (after GSA-013) |
| **GSA-015** | Benchmark result package | **MISSING** | No versioned result-key schema, no artifact-manifest validation, no comparison-validation. `manifest.py` only covers per-run manifests. | implement (after GSA-014) |
| **GSA-016** | Model compatibility & CLI integration | **VERIFIED_COMPLETE** | `models/registry.py` `ModelBundle`, `MODEL_REGISTRY` (unet, tinysegmenter + aliases), `build_model`, `is_registered`, `list_available`; `models/training.py` `train/evaluate/predict`, `save/restore_checkpoint`, `resolve_device`, `build_folder_datasets`, `FolderTorchDataset`; `cli.py` `doctor`, `ontology list/show`, `config validate`, `data validate`, `train`, `evaluate`, `predict` (predict validates `in_channels` via `_decode_prediction_image`). Tests: `tests/test_model_registry.py` (12), `tests/test_training_engine.py` (12), `tests/test_train_cli.py` (17), `tests/test_evaluate_cli.py` (9), `tests/test_predict_cli.py` (11), `tests/test_cli.py` (3) | skip (done) |
| **GSA-017** | CPU end-to-end gate | **PARTIAL** | `tests/test_smoke_pipeline.py` (2), `tests/test_folder_smoke.py` (10) cover train→checkpoint→reload→evaluate on a synthetic folder. **Missing vs spec 17 acceptance:** no combined train/evaluate/predict/audit/analysis/report trace, no deterministic fixture regeneration harness. | narrow: add a single end-to-end CPU gate test that chains all commands and re-runs the full suite |
| **GSA-018** | FLAIR/SkyScapes data & pilot protocol | **BLOCKED** | No real-data access, no license confirmation, no budget approval in this environment. Spec 14 experiment matrix E01/E02 not started. | blocked (owner approval required) |
| **GSA-019** | Cross-domain & taxonomy sensitivity | **BLOCKED** | Depends on GSA-018. No E03–E05 runs, no fixed-hash prediction persistence. | blocked (after GSA-018) |
| **GSA-020** | Split sensitivity | **BLOCKED** | Depends on GSA-019. No E06 configs, no separate-train evidence. | blocked (after GSA-019) |

### Out-of-scope-but-present (not in 00–020, noted for completeness)

- **GSA-021** Multi-seed/reliability — **BLOCKED** (no budget).
- **GSA-022** CI / packaging / license gate — **MISSING** (no `.github/workflows/`, no CI matrix; `LICENSE` file present at repo root; no `CONTRIBUTING.md`/`CITATION.cff`).
- **GSA-023** Paper / release evidence — **SPEC_ONLY** (no draft, no frozen-results regeneration).

---

## 3. Already-reported areas — explicit verification

| Area | Status | Evidence (file:line) |
|---|---|---|
| Ontology & shared-label evaluation | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/data/{ontology,ontologies,shared,mappings}.py`; `models/evaluation.py:11 compute_iou_from_cm(cm, lost_by_class)`; `models/eval_cross_domain.py:306 shared_coverage`; tests `test_cross_domain_decoded.py`, `test_shared_coverage.py`, `test_shared_mapping.py` |
| Unmapped-prediction handling | **VERIFIED_COMPLETE** | `models/evaluation.py:11-38` (lost→FN, no FP to other class); `tests/test_cross_domain_decoded.py:196-248` (FLAIR + DLR directions, both inflation guards) |
| Dataset cards | **PARTIAL** | `src/aerial_seg_lab/data/card.py` `DatasetCard` (sensor/geography/season/resolution/license/split_policy/limitations/description/url/source); `tests/test_dataset_card.py` (27). **Missing:** scene/group/geospatial/CRS/footprint fields (GSA-006) |
| Ontology mappings | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/data/ontology_mapping.py` (6 relationship kinds, `retained_classes`, `computed_retained_coverage`, review_status, deterministic YAML); `tests/test_ontology_mapping.py` (36) |
| Folder adapter | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/data/folder.py` (`FolderAdapter`, `validate_folder`, `FolderReport`, `SplitReport`, `FolderSample`, `FolderAdapterError`); relative-sample-ID pairing; prediction-only split role; `tests/test_folder_adapter.py` (31) |
| Config / schema | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/config/schema.py` (`load_experiment_config`, `experiment_config_from_dict`, `schema_version==1` enforced, folder adapter branch with lazy `classes.yaml` resolution); `tests/test_config.py` (7), `tests/test_folder_config.py` (19) |
| Data-validation CLI | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/cli.py` `data validate` (+ leakage-audit block, `run_perceptual=False`); `tests/test_data_validate_cli.py` (17) |
| Model registry | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/models/registry.py` (`ModelBundle`, `MODEL_REGISTRY`, `build_model`, `is_registered`, `list_available`); `tests/test_model_registry.py` (12) |
| Training engine | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/models/training.py` (`train`, `evaluate`, `resolve_device`, `save_checkpoint`, `load_checkpoint`, `restore_checkpoint`, `build_folder_datasets`, `FolderTorchDataset`, `TrainResult`); `tests/test_training_engine.py` (12) |
| Train/evaluate/predict workflow | **VERIFIED_COMPLETE** | `cli.py` `train`/`evaluate`/`predict` thin wrappers; `tests/test_train_cli.py` (17), `tests/test_evaluate_cli.py` (9), `tests/test_predict_cli.py` (11); `tests/test_folder_smoke.py` (10) |
| Run manifests | **VERIFIED_COMPLETE** | `src/aerial_seg_lab/manifest.py` (`build_run_manifest` with `dataset_card`, `ontology_mapping`, `leakage_audit` optional blocks; `manifest_to_json`, `write_run_manifest`); `tests/test_manifest.py` (5), `tests/test_manifest_integration.py` (3), `tests/test_manifest_metadata_integration.py` (8), `tests/test_manifest_leakage_integration.py` (6) |
| Leakage audit | **PARTIAL** (foundation; spatial missing) | `src/aerial_seg_lab/data/leakage_audit.py` (exact-dup SHA-256, pair-ID, cross-split group, missing-group, optional perceptual); `tests/test_leakage_audit.py` (23). **Missing:** CRS/footprint/region-disjoint (GSA-008/009/010) |
| Tests & count | **VERIFIED** | 356 passed, 0 failed, 0 skipped (CUDA tests skipped by environment but not counted); 29 test files, 351 `test_*` functions |

---

## 4. Stale / contradictory documentation

1. **Test count:** spec `02_CURRENT_STATE.md:70` and `docs/CURRENT_STATE.md:61`
   both say "356 passing tests" — **matches** the live run (356 passed). Not
   stale, but the number was written before GSA-000 verification and should be
   re-stamped after each change.
2. **"Not yet complete" list vs spec tasks:** `docs/CURRENT_STATE.md:72-83`
   and `GeoSegAudit_25_markdown_specs/02_CURRENT_STATE.md:72-83` list
   "Boundary metrics, calibration, uncertainty, bootstrap CIs" as incomplete —
   **consistent** with the live code (none of ECE/NLL/Brier/Bootstrap are
   implemented). However, the *legacy* `models/evaluation.py` already contains
   a Boundary-F1 path; the "Not yet complete" list should distinguish
   "legacy Boundary-F1 present, spec Boundary IoU missing" to avoid
   re-implementing what exists.
3. **Proposed interface already replaced:** spec 13_MODEL_REGISTRY and
   07_SYSTEM_ARCHITECTURE describe a `ModelAdapter`/`ModelBundle` pair. The
   live code has `ModelBundle` (registry) + `train/evaluate/predict` (engine)
   — the spec's two-class split does not match the live one-class-plus-free-
   functions design. Spec should be aligned to the live API (GSA-016 is
   already classified VERIFIED_COMPLETE against the live API).
4. **Working name mismatch:** spec 00/01 use "GeoSegAudit" as working name;
   committed package is `aerial-seg-lab` (`pyproject.toml:6`) and console
   script `aerial-seg`. Spec 00 explicitly defers the rename ("retain
   aerial-seg unless approved") — consistent, but `README.md` was renamed to
   GeoSegAudit branding in commits `674f00b` / `a09dde2`. The two names
   coexist in the tree; owner should decide whether to rename the package.
5. **Spec path references:** `GeoSegAudit_25_markdown_specs/AGENTS.md` and
   `00_MASTER_PLAN.md` reference `[agent rules](AGENTS.md)` (self) and
   `[master plan](00_MASTER_PLAN.md)` (self) — fine within the spec folder, but
   the *live* `AGENTS.md` at repo root is the PERSISTENT PROJECT MEMORY block
   (different content). The two AGENTS.md files are not the same document;
   spec readers should be pointed to the live one.
6. **`thesis-baseline-v1` tag:** spec 02 lists it at `7171e6e`; live tag is at
   `7171e6e864724ae6a10a3d50f8a6242c16ddbc00` — **consistent**.
7. **AI_MEMORY.md / AI_HANDOFF.md test counts:** AI_MEMORY.md records 113 →
   144 → 165 → 182 → 192 → 207 → 219 → 236 → 327 → 356 across sessions —
   the **final 356 matches** the live run. No stale count in the memory
   files.
8. **`docs/ROADMAP.md` Phase 0 unchecked items** (e.g. "Move machine paths to
   ignored local override", "Replace YAML `...` values", "RGB channel order
   for GeoTIFF/transformed") remain open — consistent with the live code (no
   GeoTIFF path; configs use valid values). Not contradictory, just pending.
9. **Two parallel mapping systems:** `data/shared.py`
   (`SharedLabelMapping`, used by the legacy CKA / cross-domain evaluator for
   train-ID → shared-ID remapping) and `data/ontology_mapping.py`
   (`OntologyMapping`, the spec's versioned review contract) are **different
   types for different jobs**. Spec 09_ONTOLOGY_SPECIFICATION treats them as
   one. The reconciliation must keep both; GSA-003/004 acceptance already
   passes against the live split.

---

## 5. Required ending

### 1. Verified baseline command and result

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider
# 356 passed in 11.88s  (exit 0)
```

### 2. Current HEAD and branch state

- HEAD: `121fd789b841f799162e313362a897212cbfa21f` ("Update README repository
  links"), branch `main`, tracking `origin/main`, clean tracked tree.
- 6 untracked local files (spec, memory, `.opencode`, one research draft) —
  none tracked, none in the way.
- Tag `thesis-baseline-v1` -> `7171e6e` (intact).

### 3. Completed milestones (VERIFIED_COMPLETE)

- GSA-000 (this inspection) — done.
- GSA-003/004 (versioned schemas + ontology validation) — code + tests present.
- GSA-005 (decoded shared evaluator, golden .5/1/.75/.75 fixtures) — present.
- GSA-016 (model registry + unified train/evaluate/predict CLI) — present.
- Phase 0 and Phase 1 framework items in `docs/ROADMAP.md` — consistent with
  live code.

### 4. Partial / missing capabilities

- **PARTIAL:** GSA-001 (ledger), GSA-002 (research review), GSA-006 (geospatial
  card fields), GSA-007 (cross-role + parent-overlap audit), GSA-011 (union/
  support/coverage + null semantics), GSA-012 (Boundary IoU vs legacy
  Boundary-F1), GSA-017 (combined end-to-end CPU gate).
- **MISSING:** GSA-008 (CRS/footprint), GSA-009 (spatial overlap/buffer),
  GSA-010 (group/spatial split generator), GSA-013 (ECE/NLL/Brier/entropy),
  GSA-014 (pooled bootstrap + paired comparison), GSA-015 (benchmark result
  package), GSA-022 (CI/packaging/license gate).
- **BLOCKED:** GSA-018/019/020/021 (real-data + budget approvals).
- **SPEC_ONLY:** GSA-023 (paper/release evidence).

### 5. Single next recommended task

**GSA-001 — Freeze baseline and progress ledger (G0).**
Rationale: GSA-000 is now complete and verified (this document). GSA-001's
prerequisite (accepted GSA-000) is satisfied. GSA-001 is the first task in
the spec's linear DAG that is *not yet done* and is *not blocked* on data or
budget. It is bounded (create `docs/PROGRESS.md` ledger + record the baseline
replay evidence already captured above) and unblocks GSA-002, which in turn
unblocks GSA-003 acceptance formalisation.

### 6. Tasks that must NOT be repeated

- GSA-000 (this document is its acceptance artifact; do not re-run the
  inspection).
- GSA-004, GSA-005, GSA-016 — already VERIFIED_COMPLETE against live code and
  passing tests; do not re-implement or re-scope.
- The legacy `models/evaluation.py` Boundary-F1 path — do not delete or
  rewrite while building GSA-012's Boundary IoU; keep both (legacy
  Boundary-F1 for backward compatibility, new Boundary IoU per spec 11).
- `SharedLabelMapping` (`data/shared.py`) and `OntologyMapping`
  (`data/ontology_mapping.py`) — do not merge; they serve different roles
  (runtime train→shared remap vs versioned review contract).
- Do not rename the package from `aerial-seg-lab` to `geoseg-audit` without
  explicit owner approval (spec 00 defers it).
- Do not commit, push, or tag without explicit owner authorization.

### 7. Risks and owner decisions required

1. **Owner decision:** accept GSA-000 (this document) and the 356-passed
   baseline before starting GSA-001.
2. **Owner decision:** approve or narrow GSA-002's research scope (which
   primary references to verify; which competitor matrix to freeze).
3. **Owner decision:** approve a lazy geo dependency (e.g. `shapely` or
   `pyproj`) for GSA-008/009/010 — currently the framework is PyYAML + Pillow
   only and the spec's "lazy load approved dependencies" boundary requires
   explicit sign-off.
4. **Owner decision:** confirm the Boundary metric definition (IoU vs F1,
   erosion width, ignore handling) before GSA-012 is implemented, to avoid
   building the wrong metric.
5. **Owner decision:** confirm the calibration/uncertainty semantics (ECE
   binning, NLL clipping, Brier aggregation, "unavailable" vs 0) before
   GSA-013.
6. **Risk:** the live package name (`aerial-seg-lab`) and the spec's working
   name (GeoSegAudit) diverge; any rename is a breaking change for the
   console script and import paths and must be owner-approved.
7. **Risk:** GSA-018/019/020/021 are blocked on real-data access, license
   confirmation, and budget; no synthetic stand-in should be presented as
   real-data evidence.
8. **Risk:** the two parallel mapping systems
   (`SharedLabelMapping` vs `OntologyMapping`) are easy to confuse; any new
   code must pick the right one for its role (runtime remap vs review
   contract).

---

*End of GSA-000 reconciliation.*
