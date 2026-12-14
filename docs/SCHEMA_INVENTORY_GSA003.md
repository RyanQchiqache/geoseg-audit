# GeoSegAudit — Versioned Schema Inventory (GSA-003)

**Scope:** inspection and documentation only, plus the single smallest missing
compatibility test. No public schema redesign, no merge of the two mapping
systems, no package rename, no new dependency, no commit or push.
**Date:** 2026-12-14
**Authority:** the live repository at HEAD is the source of truth.
**Baseline command (verified this session):**

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider
# => 358 passed in 10.31s   (exit 0)   [356 before this task's +2 tests]
```

GSA-003 acceptance ("Old fixtures still load; unknown versions rejected;
deterministic roundtrip") is met by the pre-existing test suite; one genuine gap
(a faithful `ExperimentConfig` dict round-trip) is now added. No public schema
changed.

---

## 1. Versioned schemas in the live repository

All version constants equal `1`. There are **two** schema families: *input*
schemas (loaded from disk, version-gated, fail-fast on unknown keys) and
*output* schemas (built in memory, emitted as a file, not re-loaded).

| # | Conceptual contract | Live impl (file:line) | Version const (file:line) | Serialization | Load path / version gate | Unknown-key rejection | Round-trip test (file:line) | Legacy/absent-field test |
|---|---|---|---|---|---|---|---|---|
| 1 | Experiment config | `config/schema.py` `ExperimentConfig` (:64) | `schema_version: int` field; gate at `:190`/`:310` (== 1) | YAML in → dict out (`as_dict` :85); JSON in `config.json` | Yes, two loaders: `load_experiment_config` (:169) YAML; `experiment_config_from_dict` (:292) JSON/dict | Yes (`_reject_unknown` :107; applied per-section) | `tests/test_predict_cli.py:253` (num_classes only) **+ new `test_config.py` `test_config_dict_round_trip_is_faithful`** | `test_config.py` `test_legacy_config_gets_migration_hint`; folder `classes_yaml` required when adapter is `folder` (schema.py:223/340) |
| 2 | Dataset card | `data/card.py` `DatasetCard` | `CARD_SCHEMA_VERSION = 1` (:23) | YAML both ways (`card_to_yaml`, `parse_card_document` :114) | Yes, `load_card_file` (:161); gate `:126` | Yes (`_ALLOWED_ROOT_KEYS` :27) | `tests/test_dataset_card.py:177` (faithful) + `:199` (source) + `:223` (byte-stable) | `test_dataset_card.py:246` (absent file raises) |
| 3 | Ontology mapping (review contract) | `data/ontology_mapping.py` `OntologyMapping` | `MAPPING_SCHEMA_VERSION = 1` (:34) | YAML both ways (`parse_mapping_document` :302, `mapping_to_yaml`) | Yes, `load_mapping_file` (:352); gate `:314` | Yes (root `:78` + per-relationship) | `tests/test_ontology_mapping.py:256` (faithful) + `:297` (retained coverage) | `test_ontology_mapping.py:307` (absent path raises) |
| 4 | Classes file (label ontology) | `data/classes.py` → `LabelOntology` (`data/ontology.py`) | *No* `schema_version` field; shape-validated | YAML both ways (`parse_classes_document` :71, `classes_to_yaml`) | Yes, `load_classes_file` (:125) | Yes (`_ALLOWED_ROOT_KEYS` :25, `_ALLOWED_CLASS_KEYS` :28) | `tests/test_classes_yaml.py:298` (faithful) + `:318` (non-default ignore_index) | `test_classes_yaml.py:351` (absent path raises) |
| 5 | Run manifest (audit artifact) | `manifest.py` `build_run_manifest` | `MANIFEST_SCHEMA_VERSION = 1` (:30) | JSON out only (`manifest_to_json`, `write_run_manifest`) | No (emit-only; no loader) | N/A (not an input) | `tests/test_manifest.py:102` (stable + writable) | `test_manifest_metadata_integration.py:107` (card block `None` when omitted) |
| 6 | Leakage audit report (audit artifact) | `data/leakage_audit.py` `LeakageAuditReport` | `AUDIT_SCHEMA_VERSION = 1` (:38) | YAML out only (`report_to_yaml` :513) | No (emit-only; no loader) | N/A (not an input) | `tests/test_leakage_audit.py:349` (stable) | `test_leakage_audit.py:12` (imagehash absent → `info`) |

Notes on the two families:

- **Input schemas (1–4)** are the GSA-003 surface: they are loaded from disk,
  carry a `schema_version` (config/card/mapping) or a strict shape contract
  (classes file), reject unknown keys and unsupported versions, and have a
  round-trip plus an absent-file negative test each.
- **Output schemas (5–6)** are produced by a run and written out. They are not
  re-loaded, so "unknown version rejected" does not apply to them by design;
  their "deterministic round-trip" is the byte-stability of the emitted
  document. They embed the *input* schemas' versions inside the manifest
  (card/mapping/audit blocks), so a run records exactly which contract it used.

---

## 2. Acceptance evidence

| Acceptance criterion | Evidence (file:line) | Status |
|---|---|---|
| Old fixtures still load | Pre-existing fixtures load in `test_config.py:46`, `test_dataset_card.py:53`, `test_ontology_mapping.py` sample, `test_classes_yaml.py`; absent/optional paths handled (`test_manifest_metadata_integration.py:107` card block `None`); missing `schema_version` in config → migration hint (`test_config.py:87`) | PASS |
| Unknown versions rejected | config `test_config.py:92` (CLI exit 2 on `schema_version: 99`) + **new `test_config.py` `test_config_from_dict_rejects_unknown_version`**; card `test_dataset_card.py:171`; mapping `test_ontology_mapping.py:250` | PASS |
| Deterministic round-trip | config **new `test_config.py` `test_config_dict_round_trip_is_faithful`** (full `as_dict` → `experiment_config_from_dict` equality; previously only `num_classes` asserted at `test_predict_cli.py:253`); card `test_dataset_card.py:177,223`; mapping `test_ontology_mapping.py:256`; classes `test_classes_yaml.py:298`; manifest `test_manifest.py:102`; audit `test_leakage_audit.py:349` | PASS |

### Commands and exit codes (this session)

```bash
# Targeted: the six input-schema test modules + manifest/leakage integration
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/test_config.py tests/test_dataset_card.py tests/test_ontology_mapping.py \
  tests/test_classes_yaml.py tests/test_manifest.py \
  tests/test_manifest_metadata_integration.py tests/test_manifest_leakage_integration.py \
  tests/test_leakage_audit.py
# => 152 passed   (exit 0)

# After adding the two config tests
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_config.py
# => 9 passed   (exit 0)

# Full CPU suite
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  bench_venv/bin/python -B -m pytest -q -p no:cacheprovider
# => 358 passed in 10.31s   (exit 0)
```

---

## 3. Changes made (smallest scope)

- `tests/test_config.py`: **+2 tests** (config dict round-trip equality;
  `experiment_config_from_dict` unknown-version rejection). No source, no schema,
  no API change.
- `docs/SCHEMA_INVENTORY_GSA003.md`: this deliverable (new).
- `docs/PROGRESS.md`: GSA-003 recorded (new).

**Explicitly NOT done (out of scope for GSA-003):** no merge of
`SharedLabelMapping` (`data/shared.py`, runtime remap) and `OntologyMapping`
(`data/ontology_mapping.py`, versioned review contract); no classes-file
`schema_version` field added (it is shape-validated, not versioned — adding a
version would be an incompatible public change requiring owner approval); no
manifest/audit loader added (emit-only by design).

---

## 4. Decisions / risks

- **Risk: none observed.** All acceptance criteria were already passing; the only
  gap added is a faithful config round-trip, verified to hold before adding the
  test (`as_dict` → `from_dict` returns an equal `ExperimentConfig`).
- **Open, owner-only:** package rename `aerial-seg-lab` → "GeoSegAudit" remains
  deferred (breaking change); no schema version bump is proposed.
