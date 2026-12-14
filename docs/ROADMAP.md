# Roadmap: thesis prototype to reusable framework

This roadmap is outcome-based. Time estimates assume one primary maintainer and are planning ranges, not deadlines.

Implementation progress for the current phase is tracked in [`PHASE_0_STATUS.md`](PHASE_0_STATUS.md).

## Verification snapshot · 2026-12-14

The current framework passes **356 tests** in `bench_venv`. Phase 0 and Phase 1 items 1–7 (the `doctor`, `config`, `data validate`, `train`, `evaluate`, and `predict` commands plus their programmatic APIs, the model registry, training engine, reusable folder adapter, split/leakage auditing, dataset cards, and versioned ontology mappings) are implemented; the archival tag `thesis-baseline-v1` remains at `7171e6e`. Spatial/geographic leakage, uncertainty metrics, benchmark result matrices, and public benchmark experiments remain incomplete. AI session memory files are intentionally local and untracked.

## Product goal

Enable a learner or researcher to install the project, validate a dataset, train or load a segmentation model, evaluate it under a declared label ontology, and reproduce the run without reading internal source code.

The initial supported promise should be narrow:

> Train and evaluate an RGB semantic segmentation model on any dataset that follows the documented image-and-mask format. FLAIR and DLR SkyScapes are built-in examples and benchmark adapters.

Support additional annotation formats through import adapters that produce the same dataset contract. Multispectral inputs, distributed training, and large hyperparameter sweeps can follow once the first workflow is stable.

## Long-term platform vision: a unified segmentation research lab

The long-term target is broader than semantic-segmentation training. The project should become a **dataset- and task-agnostic segmentation research laboratory** for semantic, instance, and panoptic segmentation.

Users should be able to bring a dataset, declare its task and annotation contract, select a compatible model, and run a reproducible experiment without rewriting the framework. The system must not collapse all tasks into one mask representation; each task has its own target, model-output, conversion, and metric contracts while sharing configuration, validation, checkpointing, manifests, and reporting infrastructure.

The supported task contracts are:

```text
semantic:  image -> per-pixel class mask
instance:  image -> instance masks + class IDs
panoptic:  image -> thing instances + stuff semantic regions
```

Every dataset adapter will declare its task, input modality, annotation format, ontology, split policy, and optional scene/geospatial metadata. Every model adapter will declare supported tasks, input channels, output contract, and conversion requirements. Incompatible dataset/model combinations must fail before training with an actionable error.

Semantic segmentation remains the reference implementation and current research focus. Instance segmentation is added as the second task to validate that the abstractions are genuinely reusable; panoptic segmentation follows only after both semantic and instance contracts are stable.

The research contribution is not merely “train any model.” It is a transparent protocol for comparing segmentation systems when datasets differ in task, taxonomy, annotation format, geography, sensor, and evaluation policy.

## Long-term research contribution

The project should grow beyond an automatic training wrapper. The intended contribution is an **ontology-aware, domain-shift-aware benchmark laboratory for aerial semantic segmentation**. Existing training and dataset tools make individual experiments easier, but they do not by themselves make results across heterogeneous aerial datasets scientifically comparable. The project will address the practical gap between research methods for heterogeneous label spaces and a reproducible workflow that an ordinary researcher can apply to a new dataset.

The central research question is:

> How much do aerial segmentation results and cross-domain claims change when label definitions, retained-label coverage, geographic leakage, annotation quality, and domain shift are measured explicitly rather than hidden inside dataset-specific code?

The year-scale outcome is a versioned benchmark protocol and open implementation that can:

1. accept a new dataset through a documented contract;
2. validate files, labels, splits, leakage risks, and ontology metadata;
3. align native taxonomies through explicit, versioned mappings;
4. train multiple model families under fixed, reproducible budgets;
5. evaluate native and shared-label transfer without silently dropping unknown pixels;
6. report coverage, uncertainty, calibration, boundaries, class support, and confidence intervals alongside mIoU; and
7. emit manifests sufficient to regenerate tables, figures, and predictions.

The training UI/CLI is therefore the execution layer. The scientific contribution is the transparent protocol and benchmark that makes heterogeneous aerial segmentation claims comparable and auditable.

## Phase 0 — Integrity and repository hygiene

Target: 3–7 focused days

### Work

- [x] Tag the committed thesis baseline locally as `thesis-baseline-v1` at `7171e6e`.
- [x] Add `.gitignore` rules for virtual environments, IDE state, caches, outputs, checkpoints, local configs, and temporary scripts.
- [x] Add an OSI-approved software license after confirming ownership with the thesis supervisor/institution. Apache-2.0 selected.
- [ ] Move machine paths and checkpoints to an ignored local override; commit only portable example configs.
- [ ] Replace YAML `...` values with valid defaults or required fields and validate config before any model/data work.
- [x] Stop mutating CUDA/Hugging Face environment variables at import time.
- [x] Define canonical native ontologies for FLAIR and SkyScapes, including raw ID, train ID, name, color, and ignore behavior.
- [x] Define separate raw-to-shared and train-ID-to-shared maps and review them against official dataset class definitions.
- [ ] Disable or clearly mark scientifically invalid cross-domain paths until the mappings pass tests.
- [x] Add an explicit labeled/prediction split role and label guard to `SatelliteDataset`.
- [x] Enforce the label guard at evaluation entry points and test that unlabeled data is still accepted for prediction (Bug 4).
- [x] Route native FLAIR and SkyScapes preprocessing through the versioned ontology API.
- [ ] Make all ordinary image readers return RGB and pair image/mask files by a checked identifier.

### Required tests

- [x] Every raw class maps to its expected train ID or ignore ID.
- [x] Every train ID maps to the expected shared class or ignore ID.
- [x] Image/mask pairing fails loudly for missing, duplicate, or unmatched files.
- [ ] RGB channel order is identical for PNG/JPEG/TIFF and memory/path inputs. Ordinary OpenCV paths are covered; GeoTIFF and transformed paths still need fixtures.
- [x] The standalone synthetic CPU smoke test trains, evaluates on a separate synthetic split, saves and reloads a checkpoint, and reproduces the metrics. The public training workflow still needs a separate integration test.

### Exit criteria

- A clean clone contains no personal paths and passes `python -m pytest` on CPU.
- One documented baseline run completes from a single command.
- No reported metric compares predictions and masks from different ontologies.

## Phase 1 — Framework core

Target: 2–3 weeks

### Packaging and commands

- [x] Adopt a `src/` layout and `pyproject.toml`.
- [x] Provide a console command, provisionally `aerial-seg`.
- [x] Implement these commands first:

  ```text
  aerial-seg doctor --config CONFIG
  aerial-seg data validate --config CONFIG
  aerial-seg train --config CONFIG
  aerial-seg evaluate --run RUN_DIR
  aerial-seg predict --checkpoint CKPT --input IMAGE --output DIR
  ```

- [x] Keep programmatic Python APIs for the same operations; the CLI should be a thin wrapper.

### Stable contracts

- [x] Introduce typed, validated configuration with actionable error messages.
- [x] Create dataset and model registries; avoid model-name conditionals spread across modules. (Model registry implemented; the dataset adapter contract is the folder adapter below.)
- [ ] Unify training and inference model construction into one `ModelAdapter`/`ModelBundle` implementation.
- [ ] Give each dataset adapter an ontology and split manifest.
- [x] Provide a reusable folder adapter for `images/{train,val}` and `masks/{train,val}`. Pair files by relative sample ID, require matching image and mask dimensions, and accept single-channel PNG masks carrying integer class IDs. Read class names, raw IDs, and the optional ignore ID from `classes.yaml`. Derive the model's output channels and zero-based training IDs from that file.
- [x] Validate that train and validation files are disjoint and detect exact duplicates. When users provide grouping metadata, verify that each source scene, patient, or video belongs to only one split. Require an explicit validation split for the first release. (Exact-duplicate, mismatched-pair-ID, cross-split grouping, and optional perceptual-hash auditing implemented; spatial/geographic leakage and the hard split-requirement are still open.)
- [ ] Extract tiling/reconstruction into a tested, model-independent service with overlap handling.
- [x] Add and unit-test pure confusion-matrix, IoU, and segmentation report functions in `aerial_seg_lab.metrics`.
- [ ] Use the shared metrics contract consistently in the public evaluation workflow.

### Phase 1 implementation sequence

The generic workflow is built in small, independently testable slices:

1. `classes.yaml` parser and ontology validation. **Done.**
2. Folder adapter with relative-ID pairing and prediction-only splits. **Done.**
3. Folder configuration and lazy custom-ontology resolution. **Done.**
4. `aerial-seg data validate --config CONFIG` with deterministic JSON output. **Done.**
5. CPU train/checkpoint/reload/evaluate smoke test. **Done.**
6. Public `train`, `evaluate`, and `predict` commands using the same programmatic APIs. **Done.**
7. Dataset and model registries, so adding a model or adapter does not require engine conditionals. **Done.**

Leakage auditing (split hygiene and train/val/test separation), dataset cards, and versioned ontology mappings are also implemented (see the Verification snapshot above).

Each slice must include synthetic tests, preserve existing FLAIR/SkyScapes behavior, and avoid real-data or network requirements.

### How the parts fit together

```text
Dataset folder / ZIP / existing dataset adapter
  -> validation, class mapping, and split manifest
  -> shared dataset loader and preprocessing
  -> model registry and training engine
  -> validation metrics, sample predictions, and run artifacts
```

Dataset adapters interpret source files and annotation formats. A shared contract supplies the model with an image, a per-pixel mask, and split and class metadata. The training engine consumes that contract for every dataset. Keep FLAIR and SkyScapes adapters for their original layouts, labels, splits, and cross-domain benchmark mappings. Run custom datasets with their own class definitions. Apply the shared aerial mapping only in comparisons where both datasets have an explicit, reviewed mapping.

The first folder format covers RGB images with one class per pixel. Color masks, polygon or RLE annotations, and geospatial or multispectral inputs can use additional adapters once their label and input conventions are defined. A dataset without labeled masks can be used for prediction.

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

- [x] Add and unit-test the run-manifest builder and JSON writer.
- [x] Have an actual verification run write `manifest.json` alongside its metrics and test the emitted file (Bug 5).

### Exit criteria

- Training and inference use the same checkpoint and preprocessing code.
- Adding a new SMP model requires a registry entry, not changes to the engine.
- A new dataset that follows the folder format can train through one command with its own `classes.yaml`. Support for new source formats lives in adapters.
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

- [ ] Make the Streamlit app use the public APIs for validation, training, evaluation, and prediction.
- [ ] Add a guided training workflow. Start with a local dataset folder, then add ZIP import with limits on archive and extracted size and verification that files stay within the run's staging directory.
- [ ] Let users preview validation results, choose a compatible model preset (start with U-Net), and start training without editing Python or YAML. Generate and show the resolved config. Display epoch progress, training and validation loss, per-class IoU, and sample predictions. Export the best checkpoint, class mapping, and run artifacts together.
- [ ] Show checkpoint metadata and ontology before inference.
- [ ] Add a dataset inspector: image/mask preview, class histogram, invalid labels, missing pairs, and patch coverage.
- [ ] Add friendly diagnostics for insufficient VRAM, unavailable checkpoints, invalid class counts, and incompatible inputs.
- [ ] Provide CPU, CUDA, and UI dependency extras instead of one large environment freeze.

### Exit criteria

- A new user can finish the quickstart without editing Python or exporting `PYTHONPATH`.
- The custom-dataset tutorial is covered by an integration test.
- An integration test uses a small custom RGB dataset with its own label IDs and no FLAIR or SkyScapes metadata. It validates the dataset, trains a U-Net preset on CPU, and produces a reloadable checkpoint, validation report, and run manifest through the same API the UI uses.
- A new user can select a supported dataset folder, choose U-Net, and retrieve the checkpoint and validation report without editing code.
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

### Research-grade benchmark additions

These are the main additions that turn the framework into a useful community artifact rather than only a training utility:

- [x] Define a versioned ontology-mapping format with mapping types (`exact`, `merge`, `partial`, `source-only`, `target-only`, `unknown`), provenance, rationale, and reviewer status. (Versioned mapping format with provenance, rationale, and source/target-only support implemented; reviewer-status workflow and the full relationship-type taxonomy remain to be formalised.)
- [ ] Build an ontology-audit report showing which native classes are retained, merged, excluded, or unrepresented in every comparison.
- [x] Add a dataset-card contract recording sensor, geography, season, ground sampling distance, annotation source, class definitions, split policy, license, and known limitations. (Dataset-card contract implemented; class definitions are carried by the `classes.yaml` ontology.)
- [ ] Add split-leakage auditing using source-scene IDs where available, image hashes/perceptual hashes for near duplicates, and spatial grouping when coordinates or tile metadata exist. (Partially done: exact-duplicate, pair-ID, and optional perceptual-hash auditing are implemented; **spatial/geographic leakage is not yet implemented**.)
- [ ] Add annotation-quality diagnostics: invalid labels, class support, connected-component noise, boundary disagreement proxies, and optional human-reviewed audit subsets.
- [ ] Add reliability reporting: confidence calibration, expected calibration error, entropy/uncertainty maps, abstention or unknown-pixel rates, and bootstrap confidence intervals.
- [ ] Build a cross-domain result matrix whose cells contain native score, shared score, retained-pixel coverage, unmapped-prediction count, and uncertainty—not just one aggregate mIoU.
- [ ] Compare dataset-specific training, naïve multi-dataset training, ontology-aware training, and domain-adaptation baselines under the same compute and seed budget.
- [ ] Publish a small golden benchmark of fixed public datasets and mappings, while allowing user datasets to run the same protocol without being uploaded to the project.

### Exact benchmark workflow

For every dataset pair and model protocol, the runner will:

1. load a versioned dataset card and native ontology;
2. validate files, masks, split disjointness, source-scene grouping, and class support;
3. resolve an explicit mapping version or refuse the shared comparison;
4. train with a fixed config, initialization, augmentation policy, budget, and at least three seeds;
5. save checkpoints and a run manifest containing code, data, ontology, mapping, and split fingerprints;
6. evaluate in native label space first;
7. evaluate in shared label space by aggregating logits before argmax where possible, or by documented post-argmax mapping for decoded models;
8. count unmapped predictions as false negatives on valid retained targets, never as silently ignored pixels;
9. report per-class support, IoU/Dice, coverage, unknown rates, boundary metrics, calibration, and bootstrap intervals; and
10. write machine-readable results that regenerate the benchmark tables and plots.

### Phase 3 exit criteria

- [ ] At least five public aerial datasets use the same validated protocol.
- [ ] Every cross-dataset score has a mapping version, coverage value, split/leakage report, and uncertainty estimate.
- [ ] A new researcher can add a folder-format dataset and reproduce the benchmark without editing evaluator source code.
- [ ] The release includes baseline results for dataset-specific, naïve multi-dataset, ontology-aware, and domain-shift protocols.
- [ ] The paper/report clearly separates engineering infrastructure, benchmark protocol, and scientific findings.

## Phase 4 — Training automation and community interface

Target: months 8–10

- [ ] Add model presets and a registry for U-Net, a modern CNN/encoder-decoder, and a transformer-based model.
- [ ] Implement a single train/evaluate/predict API used by both CLI and Streamlit.
- [ ] Add dataset upload/staging with archive safety checks, validation preview, and resumable runs.
- [ ] Show ontology, class histograms, split warnings, training curves, per-class metrics, uncertainty maps, and sample predictions.
- [ ] Export checkpoint, resolved config, manifest, ontology, mapping, and report as one reproducible artifact.
- [ ] Add resource-aware presets for CPU, single-GPU, mixed precision, and limited VRAM.

The interface must remain a consumer of the public framework APIs; no scientific logic should live only in the UI.

## Phase 5 — Release, adoption, and research paper

Target: months 10–12 and ongoing

- [ ] Publish the benchmark specification, dataset cards, ontology mappings, and baseline artifacts.
- [ ] Add CI for CPU smoke tests and selected GPU tests; publish versioned releases and immutable archives.
- [ ] Provide contributor documentation and a tiny public test dataset.
- [ ] Release a reproducibility package that regenerates all benchmark tables and figures.
- [ ] Write the paper around the benchmark problem, taxonomy/coverage protocol, leakage auditing, and empirical cross-domain findings.
- [ ] Collect community feedback from at least two external datasets or users and revise the contract before `v1.0`.

## Phase 6 — Unified task contracts

Target: after the semantic workflow and benchmark protocol are stable

### Shared interfaces

- [ ] Define typed `TaskSpec`, `AnnotationContract`, `ModelOutputContract`, `DatasetAdapter`, and `Evaluator` interfaces.
- [ ] Require every dataset adapter to declare task, modality, annotation format, ontology, splits, and optional scene/geospatial metadata.
- [ ] Require every model adapter to declare supported tasks, input channels, output contract, and any conversion policy.
- [ ] Reject incompatible task/model combinations before loading data or training.
- [ ] Keep common infrastructure shared: configuration, manifests, checkpointing, seeds, run artifacts, CLI, and experiment reports.

### Instance segmentation

- [ ] Add a COCO-style instance dataset adapter with synthetic fixtures first.
- [ ] Add instance ontology and category validation, including thing/background semantics.
- [ ] Add an instance model preset and registry contract.
- [ ] Add AP50/AP75, size-stratified AP, precision/recall, missed-instance, and duplicate-instance reports.
- [ ] Add instance prediction export and checkpoint/reload integration tests.
- [ ] Verify that semantic datasets cannot silently enter the instance workflow without an explicit conversion policy.

### Panoptic segmentation

- [ ] Define thing/stuff/panoptic ID contracts and conversion rules.
- [ ] Add a panoptic annotation adapter and synthetic panoptic fixtures.
- [ ] Add a compatible panoptic model preset.
- [ ] Add PQ, SQ, RQ, thing/stuff breakdowns, per-class metrics, and void/unknown handling.
- [ ] Add panoptic prediction export and end-to-end checkpoint/reload tests.
- [ ] Explicitly document which conversions are lossless, lossy, or unsupported.

### Exit criteria

- [ ] Semantic, instance, and panoptic workflows each have an independent validated dataset contract.
- [ ] A single run manifest records task, annotation contract, ontology, model output contract, metrics, and conversion policy.
- [ ] Adding a new dataset requires an adapter and metadata, not changes to the training engine.
- [ ] Adding a compatible model requires a registry entry and task contract, not evaluator rewrites.
- [ ] Cross-task comparisons clearly distinguish valid conversions from incomparable results.

## Phase 7 — Unified research benchmark

Target: final year-scale research phase

- [ ] Build a benchmark matrix across task, dataset, model, domain, ontology policy, and split policy.
- [ ] Report task-appropriate metrics together with coverage, leakage status, uncertainty, calibration, seed dispersion, and compute cost.
- [ ] Compare dataset-specific training, naïve multi-dataset training, ontology-aware training, and domain-adaptation protocols where the task contracts permit it.
- [ ] Study semantic-to-instance and semantic-to-panoptic transfer only under explicit, documented conversion policies.
- [ ] Publish reproducible baselines, dataset cards, mappings, split reports, manifests, and generated tables/figures.
- [ ] Separate engineering infrastructure, benchmark protocol, and scientific conclusions in the final paper.

### Shared-label benchmark

- [x] Store mappings as versioned framework data rather than literals in evaluation scripts.
- [x] Include mapping provenance and expert rationale for every merged class.
- [x] Test both target masks and model outputs with synthetic examples for every class.
- [x] Count unmapped predictions on retained targets as false negatives in the CKA evaluator without adding false positives to another class. Regressions cover repeated misses and ignored targets (Bug 1).
- [x] Compute pixel-weighted coverage from native train IDs and save target-split coverage for both directions in the main cross-domain evaluator (Bug 2).
- [ ] Apply the source ontology mapping to already-decoded predictions, including Mask2Former output. Preserve the logits aggregation path and test both branches and directions (Bug 3).
- [ ] Choose and document one aggregation rule. Prefer aggregating native class probabilities into shared probabilities before selecting the shared prediction; validate how this works for each model family.
- [ ] Include coverage in CKA exports and verify coverage on complete benchmark splits before publishing results.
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
