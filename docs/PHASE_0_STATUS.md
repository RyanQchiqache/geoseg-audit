# Phase 0 status: integrity and foundations

Last updated: 2026-12-12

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

## Intentionally not changed yet

- Existing uncommitted training, evaluation, CKA, configuration, and requirements work was preserved.
- Legacy cross-domain scripts were not patched around their current mappings. They will be migrated to the approved mapping API rather than edited in place without tests.
- The active machine-specific config was not overwritten. A typed portable config and migration path will replace it safely.
- No license was selected and no release was published.
- No model factory or training engine was migrated into the new package yet.

## Resolved scientific decision: shared ontology

The current four-class shared protocol is:

1. building;
2. impervious surface;
3. vegetation;
4. bare soil.

SkyScapes-Dense has no class named bare soil. Its raw class `9` is **danger area**, not bare soil. Mapping raw `9` to bare soil would therefore be incorrect. In addition, the existing scripts apply raw one-based mappings to zero-based model predictions.

The approved protocol is now a conservative three-class ontology (`building`, `artificial surface`, `vegetation`). It is implemented and tested in the new package. See [`SHARED_ONTOLOGY_PROTOCOL.md`](SHARED_ONTOLOGY_PROTOCOL.md).

## Decisions needed from the maintainer

1. Confirm whether the public project should distribute trained checkpoints or only recipes/configurations. This remains separate from the Apache-2.0 code license because weights can be affected by upstream model and dataset terms.

## Next implementation slice

1. Move native relabeling in FLAIR/SkyScapes preprocessing onto the tested ontology API.
2. Separate labeled evaluation splits from unlabeled prediction splits.
3. Add a synthetic CPU end-to-end train/checkpoint/reload/evaluate smoke test.
4. Migrate cross-domain evaluation onto the versioned shared mappings.
5. Add run manifests recording resolved config, code state, ontology/mapping versions, and metrics.

