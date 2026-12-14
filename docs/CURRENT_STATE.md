# Current State: Verified Implementation

Last reviewed: 2026-12-14

## Repository status

- Latest committed roadmap expansion: `bd40b86`.
- Latest committed implementation milestone: `31e6cae` (leakage auditing).
- Dataset cards and mappings: `026bfb4`.
- Unified train/evaluate/predict workflow: `c170f03`.
- `thesis-baseline-v1` remains at `7171e6e`.
- Local AI memory/tooling files are intentionally untracked.

## Verified completed capabilities

### Evaluation correctness

- Native FLAIR and SkyScapes ontologies with raw/train/shared IDs.
- Versioned shared mappings and coverage reporting.
- Decoded predictions mapped after argmax where required.
- Unmapped valid predictions counted as false negatives, not dropped.
- Ignored targets excluded consistently.
- Prediction-only splits rejected by evaluation entry points.

### Reproducibility

- Run manifests record configuration, Git state, seed, device, ontology, mapping, split, metrics, and policy metadata.
- Checkpoint save/reload and deterministic synthetic workflows are tested.
- Dataset cards and ontology mappings have deterministic serialization and validation.

### Generic semantic dataset workflow

- `classes.yaml` parser/writer and ontology validation.
- Folder adapter for `images/{split}` and `masks/{split}`.
- Relative sample-ID pairing, nested paths, missing-pair checks, dimension checks, and raw-label checks.
- Prediction-only image splits.
- Folder configuration with lazy custom ontology resolution.
- `aerial-seg data validate --config CONFIG` with deterministic JSON output.

### Public model and workflow APIs

- Model registry and `ModelBundle` abstraction.
- Lightweight U-Net and TinySegmenter registry entries.
- Shared CPU training engine.
- `aerial-seg train --config CONFIG`.
- `aerial-seg evaluate --run RUN_DIR`.
- `aerial-seg predict --checkpoint CKPT --input IMAGE --output DIR`.
- Checkpoint, metrics, prediction, and manifest artifacts.

### Leakage foundation

- Exact duplicate image hashing.
- Pair-ID mismatch and duplicate detection.
- Optional source-group cross-split checks.
- Optional perceptual-hash boundary when dependency is available.
- Deterministic audit reports and manifest integration.
- Audit summary embedded in `data validate` output.

## Verification evidence

The latest reported full suite contains **356 passing tests**. CUDA-specific tests may be skipped on a CPU-only environment. Synthetic tests cover ontology parsing, folder validation, config resolution, CLI behavior, model construction, training, checkpoint reload, evaluation, prediction, manifests, metadata, and leakage auditing.

## Not yet complete

- Spatial/geographic footprint auditing and explicit region-disjoint split generation.
- Boundary metrics, calibration, uncertainty, and bootstrap confidence intervals.
- Formal benchmark specification and multi-seed result matrices.
- At least five public datasets using one declared protocol.
- Instance segmentation task contract and COCO-style workflow.
- Panoptic segmentation task contract and PQ/SQ/RQ workflow.
- Streamlit integration using only the public APIs.
- Large-image tiling/reconstruction and geospatial export.
- Multiple modern model families and production-scale training.
- CI, contributor documentation, model cards, dataset cards for public releases, and paper artifacts.

## Immediate next milestone

Do not add all segmentation tasks at once. First complete the semantic research protocol:

1. Review and commit the current leakage foundation.
2. Define explicit scene/group/geospatial metadata policies.
3. Add optional spatially disjoint audit/split reports without breaking datasets that lack coordinates.
4. Add reliability metrics and multi-seed benchmark result schemas.
5. Run the first controlled cross-domain experiments on FLAIR and SkyScapes.

Only after that foundation is scientifically stable should instance segmentation be added as the second task contract.

