# GeoSegAudit — Progress Ledger (GSA-001)

**Purpose:** freeze the verified baseline and record a durable, evidence-backed
progress ledger so future sessions start from confirmed state, not assumptions.
This is a *record*, not a plan: every line is backed by executed output or a
file path + line reference in the live repository.
**Created:** 2026-12-14
**Status:** GSA-000 ACCEPTED. GSA-001 baseline FROZEN. GSA-002 ACCEPTED. GSA-003 COMPLETE. GSA-006 COMPLETE. GSA-007 COMPLETE.

---

## 1. Frozen baseline

| Item | Value | Verified |
|---|---|---|
| Baseline HEAD | `121fd78` (`121fd789b841f799162e313362a897212cbfa21f`) | `git rev-parse HEAD` |
| Branch | `main` | `git branch -vv` |
| Remote / upstream | `origin/main` | `git rev-parse @{u}` |
| Ahead / behind upstream | 0 / 0 (in sync) | `git rev-list --left-right --count @{u}...HEAD` |
| Tracked working tree | clean (no tracked modifications) | `git status --short` (only `??` untracked entries) |
| Baseline tag | `thesis-baseline-v1` -> `7171e6e864724ae6a10a3d50f8a6242c16ddbc00` | `git rev-parse thesis-baseline-v1^{commit}` |
| Test count | **386 passed** (0 failed, 0 errors) — 356 baseline + 2 GSA-003 + 18 GSA-006 + 10 GSA-007 tests | full CPU suite |

### Exact CPU test command (frozen)

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider
```

### Verified results (this session, 2026-12-14)

- `git diff --check` -> clean, exit 0 (no whitespace / conflict-marker issues).
- Full CPU suite -> **386 passed in 10.40s** (exit 0) — 356 baseline + 2
  GSA-003 schema compatibility tests + 18 GSA-006 dataset-metadata tests +
  10 GSA-007 leakage-audit-hardening tests.
- Targeted: `tests/test_leakage_audit.py tests/test_manifest_leakage_integration.py`
  -> **39 passed**.

### Tracked working-tree modifications (intentional, NOT committed)

The frozen baseline HEAD is still `121fd78`. The working tree now carries the
intentional, owner-directed changes from GSA-003, GSA-006 and GSA-007 (all
untracked docs remain local artifacts). None are committed, pushed, or tagged
without explicit owner authorization:

```
M src/aerial_seg_lab/data/card.py            (GSA-006: +5 nullable fields, GEOGRAPHY_STATUSES, _geography_status)
M src/aerial_seg_lab/manifest.py             (GSA-006: dataset_card block +5 fields)
M src/aerial_seg_lab/data/__init__.py        (GSA-007: +CHECK_PARENT_GROUP_OVERLAP, +CHECK_UNAVAILABLE_GROUP)
M src/aerial_seg_lab/data/leakage_audit.py   (GSA-007: +parent_group_overlap, +unavailable_group, _group_ancestors)
M tests/test_config.py                       (GSA-003: +2 round-trip/version tests)
M tests/test_dataset_card.py                 (GSA-006: +16 metadata tests)
M tests/test_manifest_metadata_integration.py(GSA-006: +2 manifest integration tests)
M tests/test_leakage_audit.py                (GSA-007: +9 cross-role/parent-overlap/missing-vs-unavailable tests)
M tests/test_manifest_leakage_integration.py (GSA-007: +1 parent-overlap manifest test)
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
- **GSA-008** — spatial metadata validation (CRS/footprint).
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
2. **Geo dependency (GSA-008/009/010):** approve a lazy geo dependency
   (`shapely` / `pyproj`). Framework is currently PyYAML + Pillow only; adding
   one is an explicit, owner-approved decision per the spec's dependency rule.
3. **Boundary metric definition (GSA-012):** confirm IoU-vs-F1, erosion width,
   and ignore/border handling before implementation.
4. **Calibration semantics (GSA-013):** confirm ECE binning, NLL clipping,
   Brier aggregation, and the "unavailable vs 0" rule.
5. **Package name:** the committed package is `aerial-seg-lab` while the spec's
   working name is "GeoSegAudit". A rename is a breaking change (console script
   + import paths) and must NOT be done without explicit owner approval.

---

## 5. Next task

**GSA-002 ACCEPTED; GSA-003 COMPLETE; GSA-006 COMPLETE; GSA-007 COMPLETE.**
GSA-004 (ontology validation) is **verified already COMPLETE**
(`data/ontology.py`, `data/ontologies.py`, `data/classes.py` + tests) and must
not be re-implemented.

Remaining candidates per owner instruction from the reconciliation:

- **GSA-008** — spatial metadata validation (CRS/footprint). First MISSING
  task. **Blocked pending owner approval of a lazy geo dependency**
  (`shapely` / `pyproj`) per owner decision #2. (GSA-006 now stores the
  CRS/footprint fields but deliberately performs no CRS validation, spatial
  intersection, buffer, or split generation — those belong to GSA-008/009/010.)
- **GSA-011 / GSA-012 / GSA-017** — remaining PARTIAL tasks (canonical metrics,
  boundary metric, CPU end-to-end gate).
- Other MISSING tasks (GSA-013/014/015/022) are unblocked on data but not yet
  started.

Owner to confirm which to start. No GSA-004 re-work.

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
