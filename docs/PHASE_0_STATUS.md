# Phase 0 status: integrity and foundations

Last updated: 2026-12-13

## Completed in the first framework slice

- Added repository hygiene rules for Python caches, local environments, IDE files, local configs, checkpoints, and generated outputs.
- Added initial `pyproject.toml` packaging and a `src/aerial_seg_lab` namespace. Both the distribution name and version are provisional before the first public release.
- Added a validated ontology contract that keeps raw dataset IDs separate from zero-based model training IDs.
- Added authoritative native metadata for the selected 12-class FLAIR task and 20-class SkyScapes-Dense task.
- Added `aerial-seg doctor` and `aerial-seg ontology` commands as the first public interface.
- Fixed ordinary OpenCV image loading in `SatelliteDataset` to return RGB consistently.
- Added early validation for empty datasets and different image/mask counts.
- Replaced SkyScapes `sorted(...) + zip(...)` pairing with deterministic identifier matching and explicit missing-file diagnostics.
- Removed unused import-time loading of a Hugging Face image processor from SkyScapes preprocessing.
- Added regression tests for ontologies, RGB conversion, dataset input validation, file pairing, and the CLI.
- Confirmed the project name **Aerial Seg Lab** and added the Apache-2.0 software license.
- Added strict, versioned YAML configuration with portable relative paths and `aerial-seg config validate`.
- Added portable FLAIR/U-Net and SkyScapes/U-Net example configurations.
- Added the approved `shared-aerial-3` ontology, distinct raw-mask/model-output mapping paths, retained-pixel coverage calculation, and protocol tests.

## Completed in the second framework slice

- Moved FLAIR and SkyScapes preprocessing onto the tested ontology API; removed the dead one-based `relabel_fn`/`relabel_fn_ignore` paths so raw-mask remapping goes exclusively through `FLAIR_12.remap_raw_mask` / `SKYSCAPES_DENSE_20.remap_raw_mask`.
- Separated labeled evaluation splits from unlabeled prediction splits in `SatelliteDataset` (`split_role`, `has_labels`, `require_labels`), with regression tests.
- Migrated cross-domain evaluation onto the versioned shared mappings. `eval_cross_domain.py` and `run_domain_shift_cka.py` now delegate all label correspondence to `aerial_seg_lab.data` (single source of truth), distinguish raw-mask relabeling from train-space prediction mapping, and report the retained-pixel coverage that must accompany any cross-domain mIoU. The old four-class protocol (including the incorrect `raw 9 -> bare soil` mapping) and the raw-on-zero-based-prediction bug are gone.
- Added a pure-numpy metrics module (`aerial_seg_lab.metrics`) with hand-computed tests for confusion matrix, per-class IoU, and macro mIoU.
- Added a synthetic CPU smoke pipeline (`aerial_seg_lab.smoke`): a tiny segmenter trained on generated data, checkpointed, reloaded, and re-evaluated, with a test asserting the reloaded model reproduces the original metrics and that training beats chance.
- Added run manifests (`aerial_seg_lab.manifest`) recording package version, git code state, seed, device, resolved config, ontology and shared-mapping versions, optional split fingerprint, and metrics; with `write_run_manifest` and stability tests.

## Intentionally not changed yet

- The active machine-specific config was not overwritten. A typed portable config and migration path will replace it safely.
- No model factory or training engine was migrated into the new package yet.

## Resolved scientific decision: shared ontology

An early draft used a four-class shared protocol (building, impervious surface, vegetation, bare soil). It was rejected for two reasons: SkyScapes-Dense has no bare-soil class (its raw `9` is **danger area**, so mapping it to bare soil is wrong), and the existing scripts applied raw one-based mappings to zero-based model predictions.

The approved protocol is a conservative three-class ontology (`building`, `artificial surface`, `vegetation`). It is implemented, versioned, and tested in the package, and the legacy cross-domain scripts now delegate to it. See [`SHARED_ONTOLOGY_PROTOCOL.md`](SHARED_ONTOLOGY_PROTOCOL.md).

## Decisions needed from the maintainer

1. Confirm whether the public project should distribute trained checkpoints or only recipes/configurations. This remains separate from the Apache-2.0 code license because weights can be affected by upstream model and dataset terms.

## Implementation slice (complete)

- [x] Move native relabeling in FLAIR/SkyScapes preprocessing onto the tested ontology API.
- [x] Separate labeled evaluation splits from unlabeled prediction splits.
- [x] Add a synthetic CPU end-to-end train/checkpoint/reload/evaluate smoke test.
- [x] Migrate cross-domain evaluation onto the versioned shared mappings.
- [x] Add run manifests recording resolved config, code state, ontology/mapping versions, and metrics.

