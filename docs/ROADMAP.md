# Roadmap: thesis prototype to reusable framework

This roadmap is outcome-based. Time estimates assume one primary maintainer and are planning ranges, not deadlines.

Implementation progress for the current phase is tracked in [`PHASE_0_STATUS.md`](PHASE_0_STATUS.md).

## Product goal

Enable a learner or researcher to install the project, validate a dataset, train or load a segmentation model, evaluate it under a declared label ontology, and reproduce the run without reading internal source code.

The initial supported promise should be narrow:

> RGB semantic segmentation for aerial imagery, with FLAIR and DLR SkyScapes examples, SMP and Hugging Face model adapters, tiled inference, and reproducible evaluation.

Multispectral inputs, more datasets, distributed training, and large hyperparameter sweeps should wait until this promise is stable.

## Phase 0 — Integrity and repository hygiene

Target: 3–7 focused days

### Work

- [ ] Preserve the current thesis results in a tagged archival branch/release before refactoring.
- [x] Add `.gitignore` rules for virtual environments, IDE state, caches, outputs, checkpoints, local configs, and temporary scripts.
- [x] Add an OSI-approved software license after confirming ownership with the thesis supervisor/institution. Apache-2.0 selected.
- [ ] Move machine paths and checkpoints to an ignored local override; commit only portable example configs.
- [ ] Replace YAML `...` values with valid defaults or required fields and validate config before any model/data work.
- [x] Stop mutating CUDA/Hugging Face environment variables at import time.
- [x] Define canonical native ontologies for FLAIR and SkyScapes, including raw ID, train ID, name, color, and ignore behavior.
- [x] Define separate raw-to-shared and train-ID-to-shared maps and review them against official dataset class definitions.
- [ ] Disable or clearly mark scientifically invalid cross-domain paths until the mappings pass tests.
- [x] Fix train/validation/test semantics: labeled loaders go to evaluation; unlabeled loaders go only to prediction.
- [ ] Make all ordinary image readers return RGB and pair image/mask files by a checked identifier.

### Required tests

- [x] Every raw class maps to its expected train ID or ignore ID.
- [x] Every train ID maps to the expected shared class or ignore ID.
- [x] Image/mask pairing fails loudly for missing, duplicate, or unmatched files.
- [ ] RGB channel order is identical for PNG/JPEG/TIFF and memory/path inputs. Ordinary OpenCV paths are covered; GeoTIFF and transformed paths still need fixtures.
- [ ] A synthetic dataset can complete one CPU train, validation, checkpoint, reload, and evaluation cycle.

### Exit criteria

- A clean clone contains no personal paths and passes `python -m pytest` on CPU.
- One documented baseline run completes from a single command.
- No reported metric compares predictions and masks from different ontologies.

## Phase 1 — Framework core

Target: 2–3 weeks

### Packaging and commands

- [x] Adopt a `src/` layout and `pyproject.toml`.
- [x] Provide a console command, provisionally `aerial-seg`.
- [ ] Implement these commands first:

  ```text
  aerial-seg doctor --config CONFIG
  aerial-seg data validate --config CONFIG
  aerial-seg train --config CONFIG
  aerial-seg evaluate --run RUN_DIR
  aerial-seg predict --checkpoint CKPT --input IMAGE --output DIR
  ```

- [ ] Keep programmatic Python APIs for the same operations; the CLI should be a thin wrapper.

### Stable contracts

- [x] Introduce typed, validated configuration with actionable error messages.
- [ ] Create dataset and model registries; avoid model-name conditionals spread across modules.
- [ ] Unify training and inference model construction into one `ModelAdapter`/`ModelBundle` implementation.
- [ ] Give each dataset adapter an ontology and split manifest.
- [ ] Extract tiling/reconstruction into a tested, model-independent service with overlap handling.
- [ ] Split evaluation metrics into pure functions and test them against small hand-computed confusion matrices.

### Reproducible artifacts

Every run directory should contain:

```text
run_id/
├── config.resolved.yaml
├── manifest.json
├── environment.txt
├── split_manifest.csv
├── checkpoints/
├── metrics.json
├── per_class_metrics.csv
└── samples/
```

The manifest should record package version, git commit and dirty state, seed, device, model/pretrained revision, dataset version, ontology version, split fingerprint, preprocessing, and metric protocol.

### Exit criteria

- Training and inference use the same checkpoint and preprocessing code.
- Adding a new SMP model requires a registry entry, not changes to the engine.
- Adding a folder dataset requires an adapter plus ontology, not edits to the trainer.
- CI runs unit tests and a CPU smoke experiment on every pull request.

## Phase 2 — Learning experience

Target: 1–2 weeks

### Progressive path

- [ ] A 10-minute quickstart with a tiny downloadable or generated dataset and a lightweight U-Net.
- [ ] A “semantic segmentation concepts” tutorial covering masks, logits, losses, ignore labels, IoU, imbalance, and leakage.
- [ ] A “bring your own dataset” tutorial using `images/{split}` and `masks/{split}` plus a class YAML file.
- [ ] A model-comparison tutorial that explains controlled comparisons and compute tradeoffs.
- [ ] A large-image inference tutorial explaining tiles, overlap, seams, geospatial metadata, and output export.
- [ ] A domain-shift tutorial that distinguishes native-label, shared-label, and label-free analyses.

### User experience

- [ ] Make the Streamlit app consume the public prediction API only.
- [ ] Show checkpoint metadata and ontology before inference.
- [ ] Add a dataset inspector: image/mask preview, class histogram, invalid labels, missing pairs, and patch coverage.
- [ ] Add friendly diagnostics for insufficient VRAM, unavailable checkpoints, invalid class counts, and incompatible inputs.
- [ ] Provide CPU, CUDA, and UI dependency extras instead of one large environment freeze.

### Exit criteria

- A new user can finish the quickstart without editing Python or exporting `PYTHONPATH`.
- The custom-dataset tutorial is covered by an integration test.
- The UI cannot select a class count or ontology incompatible with its checkpoint.

## Phase 3 — Reproducible benchmark and domain-shift module

Target: 2–4 weeks after Phases 0–2

### Protocol before results

- [ ] Write a versioned benchmark specification covering datasets, licenses, exact splits, RGB/band selection, resolution, crop policy, augmentations, model initialization, optimization budget, seeds, early stopping, and metrics.
- [ ] Use at least three fixed seeds for comparative claims and report mean plus dispersion.
- [ ] Record per-class IoU and class support, not only macro mIoU.
- [ ] Separate model latency from input decoding/preprocessing and state batch size, warm-up, hardware, precision, and synchronization method.
- [ ] Define boundary metric semantics, tolerance units, and treatment of ignore regions.
- [ ] Add data-leakage checks based on source scene/domain identifiers, not random patches.

### Shared-label benchmark

- [x] Store mappings as versioned framework data rather than literals in evaluation scripts.
- [x] Include mapping provenance and expert rationale for every merged class.
- [x] Test both target masks and model outputs with synthetic examples for every class.
- [ ] Choose and document one aggregation rule. Prefer aggregating native class probabilities into shared probabilities before selecting the shared prediction; validate how this works for each model family.
- [ ] Report coverage: the fraction of target pixels retained after mapping to the shared ontology.
- [ ] Do not compare shared mIoU across mappings with different retained-pixel coverage without disclosing it.

### CKA study

- [ ] Define the scientific question and expected interpretation before selecting layers.
- [ ] Validate hooks and tensor shapes for every supported model version.
- [ ] State whether source/target samples are paired; avoid interpreting unpaired CKA as sample-level correspondence.
- [ ] Fix sampling, pooling, batch count, preprocessing, and random seed in the protocol.
- [ ] Add bootstrap intervals or repeated subsampling for stability.
- [ ] Relate representation similarity to performance cautiously; do not imply causation from correlation.

### Exit criteria

- A clean environment can regenerate every table and figure from versioned run manifests.
- Cross-domain results have mapping tests, coverage statistics, and uncertainty estimates.
- The benchmark report clearly separates exploratory findings from confirmatory claims.

## Phase 4 — Community release

Target: 1–2 weeks for the first release, then ongoing

- [ ] Add `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue forms, pull-request template, and a governance/maintainer statement.
- [ ] Add `CITATION.cff` with ORCID and a preferred citation when available.
- [ ] Publish versioned documentation and an API reference.
- [ ] Use semantic versioning and maintain a changelog.
- [ ] Release to PyPI only after installation tests work in fresh Linux CPU and CUDA environments.
- [ ] Archive stable GitHub releases with Zenodo and place the version DOI in the citation metadata.
- [ ] Publish model cards for released checkpoints and dataset cards/protocol notes for adapters.
- [ ] Mark beginner-friendly issues and create a small contributor test dataset that needs no restricted data.

### Exit criteria for `v0.1.0`

- Installable package and CLI.
- CPU quickstart and documented CUDA path.
- One stable FLAIR baseline and one stable SkyScapes baseline.
- Tested inference on a user image.
- Versioned ontologies and metrics.
- CI, license, contribution guide, citation file, and archived release.

## Backlog order

| Order | Work item | Why now |
| --- | --- | --- |
| 1 | Ontology and cross-domain correctness | Protects the scientific claims |
| 2 | Valid labeled test flow | Makes the primary workflow complete |
| 3 | Portable config and import cleanup | Lets anyone else run it |
| 4 | Synthetic smoke tests and CI | Prevents regressions during extraction |
| 5 | Unified model adapter | Removes the largest source of behavior drift |
| 6 | Package and CLI | Creates the public framework surface |
| 7 | Run manifests and benchmark spec | Makes results reproducible and citable |
| 8 | Teaching docs and dataset inspector | Makes it genuinely useful to learners |
| 9 | Community/release infrastructure | Makes contribution sustainable |
| 10 | New models and datasets | Valuable only after extension points are stable |

## Decisions to make together

Recommended defaults are in parentheses.

1. Scope: aerial imagery only for `v0.1`, or general semantic segmentation? (**Aerial first; keep interfaces general.**)
2. Primary user: learner, researcher, or practitioner? (**Learner-first UX with research-grade artifacts.**)
3. First golden path: FLAIR or SkyScapes? (**FLAIR for onboarding if its official split can be automated; retain SkyScapes as the fine-grained benchmark.**)
4. Framework name? (**Choose a short new package name; keep the thesis title as the paper/project subtitle.**)
5. Configuration style: YAML only or YAML plus Python API? (**Both, backed by one typed schema.**)
6. Training engine: keep a small custom PyTorch engine or adopt a larger trainer? (**Keep the custom engine initially; avoid a migration until tests define behavior.**)
7. Checkpoint hosting: GitHub releases, Hugging Face Hub, or both? (**Hugging Face for model cards/checkpoints, Zenodo for immutable release artifacts.**)
8. License: permissive or copyleft? (**Discuss ownership first; a permissive OSI license usually lowers contribution friction.**)

## Definition of done for any framework feature

A feature is complete only when it has:

- a documented public API or CLI behavior;
- typed inputs and validated errors;
- unit tests and, where appropriate, an integration test;
- no machine-specific path or hidden network dependency;
- a reproducibility record when it changes experimental results;
- migration/release notes when it changes an existing public behavior.
