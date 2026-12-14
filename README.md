<div align="center">

# GeoSegAudit

**An ontology-aware, reproducible research laboratory for heterogeneous aerial semantic
segmentation, with a roadmap toward instance and panoptic segmentation.**

Built from the bachelor thesis
*“Benchmarking State-of-the-Art Semantic Segmentation Models for Urban and Off-Road Aerial Imagery,”*
and being re-engineered into a tested, scriptable research framework.

<br>

![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-4c6ef5)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Development Status](https://img.shields.io/badge/Status-Pre--Alpha%20%C2%B7%20unreleased-orange)
![Tests](https://img.shields.io/badge/Tests-356%20passing-2ea44f)

</div>

---

## Why this is more than a training wrapper

**GeoSegAudit** (the Python distribution is currently `aerial-seg-lab`) is built around a research question, not a convenience script:

> **How much do aerial segmentation results and cross-domain claims change when label
> definitions, retained-label coverage, geographic leakage, and annotation quality are
> measured explicitly — instead of being hidden inside dataset-specific code?**

Most tooling lets you *train* a model. This project is aimed at making heterogeneous
aerial-segmentation claims **comparable, auditable, and reproducible**: every result is
produced under a declared label ontology, a declared split, and an attached audit and
manifest that record exactly what the score does and does not measure.

### What is implemented today, what is infrastructure, what is future work

| Layer | Status |
| --- | --- |
| Validated `classes.yaml` ontologies + folder dataset adapter | ✅ implemented |
| `data validate`, `train`, `evaluate`, `predict` CLI + Python API | ✅ implemented |
| Model registry, CPU training engine, checkpoint save/reload | ✅ implemented |
| Split & leakage auditing (exact-duplicate, pair-ID, group, perceptual boundary) | ✅ implemented |
| Dataset cards + versioned ontology mappings (native → shared) | ✅ implemented |
| Reproducible run manifests + metrics | ✅ implemented |
| Spatial/geographic leakage, calibration, uncertainty, confidence intervals | 🚧 planned |
| Formal benchmark spec, multi-seed result matrices, ≥5 public datasets | 🚧 planned |
| Instance segmentation (COCO-style), panoptic (PQ/SQ/RQ) | 🚧 planned |

See [docs/CURRENT_STATE.md](docs/CURRENT_STATE.md) for the verified list and
[docs/ROADMAP.md](docs/ROADMAP.md) for the plan.

---

## End-to-end workflow

The primary path a researcher follows — bring a dataset in, get an auditable result out,
without editing framework source:

```mermaid
flowchart LR
    A["Dataset<br/>images/ + masks/ + classes.yaml"] --> B["Ontology / classes.yaml"]
    B --> C["Validation & leakage audit"]
    C --> D["Model registry"]
    D --> E["Train (fixed config & seed)"]
    E --> F["Evaluate (native & shared)"]
    F --> G["Predict / export"]
    E --> H["Reproducible manifest & report"]
    F --> H
```

### Architecture layers

```mermaid
flowchart TD
    subgraph Surface
        CLI["aerial-seg CLI"]
        API["Python API"]
    end
    subgraph Contracts
        CFG["Typed config (schema v1)"]
        DATA["Dataset adapter (folder)"]
        ONT["Versioned ontologies & mappings"]
        MOD["Model registry / ModelBundle"]
    end
    subgraph Engine
        TRN["Training engine"]
        EVAL["Evaluation (native + shared)"]
        AUD["Leakage / split audit"]
        MET["Metrics"]
        MAN["Run manifest"]
    end
    CLI --> Contracts
    API --> Contracts
    CFG --> DATA
    DATA --> ONT
    ONT --> TRN
    MOD --> TRN
    TRN --> EVAL
    EVAL --> AUD
    EVAL --> MET
    TRN --> MAN
    EVAL --> MAN
```

### Native → shared-label evaluation

```mermaid
flowchart LR
    P["Model predictions"] --> N["Native label space<br/>(always reported first)"]
    P --> M["Reviewed ontology mapping<br/>(exact / merge / partial / source-only / target-only)"]
    M --> S["Shared label space"]
    S --> U["Unmapped valid predictions<br/>counted as errors, never dropped"]
    N --> R["Report"]
    U --> R
    S --> R
```

---

## Features

| Capability | What it does | Status |
| --- | --- | --- |
| **Dataset validation** | Pair, dimension, and label checks across every declared split | ✅ |
| **`classes.yaml` ontologies** | Raw IDs, train IDs, names, colors, ignore index; built-in FLAIR-12, SkyScapes-Dense-20, shared-aerial-3 | ✅ |
| **Folder adapter** | `images/{split}` + `masks/{split}`, relative sample-ID pairing, prediction-only splits | ✅ |
| **Model registry** | `unet`, `tinysegmenter`; add a model by adding a registry entry, not engine branches | ✅ |
| **`train` / `evaluate` / `predict`** | One command path, shared engine, identical for CLI and Python API | ✅ |
| **Checkpoint reload** | Deterministic save → reload → re-evaluate | ✅ |
| **Ontology mappings** | Versioned native→shared relationships with provenance and rationale | ✅ |
| **Leakage auditing** | Exact-duplicate hashing, pair-ID mismatch/duplicates, cross-split group checks, optional perceptual-hash boundary | ✅ |
| **Run manifests** | Config, Git state, seed, device, ontology, mapping, split, metrics | ✅ |
| **Reproducible metrics** | Confusion matrix, per-class IoU/Dice, segmentation report | ✅ |
| Spatial / geographic leakage | Region-disjoint splits and footprints | 🚧 |
| Reliability metrics | Calibration, uncertainty, bootstrap CIs | 🚧 |
| Instance & panoptic tasks | COCO-style and PQ/SQ/RQ workflows | 🚧 |

✅ implemented · 🚧 planned

---

## What's New

Recent committed milestones, newest first.

| Date | Milestone | Commit |
| --- | --- | --- |
| 2026-12-14 | Unified `train` / `evaluate` / `predict` workflow | [`c170f03`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Segmentation-Models-For-Urban-and-Off-Road-Aerial-Imagery/commit/c170f03) |
| 2026-12-14 | Dataset cards and versioned ontology mappings | [`026bfb4`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Segmentation-Models-For-Urban-and-Off-Road-Aerial-Imagery/commit/026bfb4) |
| 2026-12-14 | Dataset leakage auditing (split & train/val/test separation) | [`31e6cae`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Segmentation-Models-For-Urban-and-Off-Road-Aerial-Imagery/commit/31e6cae) |
| 2026-12-14 | Generic folder dataset onboarding | [`b685375`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic/commit/b685375) |
| 2026-12-14 | CPU train → checkpoint → reload → evaluate smoke test | [`3e42446`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic/commit/3e42446) |
| 2026-12-14 | Model registry and training engine | [`c170f03`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic/commit/c170f03) |
| 2026-12-14 | Phase 0 evaluation correctness (shared-ontology mapping, coverage) | [`0e7c4eb`](https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic/commit/0e7c4eb) |

---

## Status & version

**Development version (pre-alpha, unreleased).** The package version is
`0.0.0`; there is no published release, package index, or DOI. The project is under
active development and the public workflow is stabilising. A version and release badge
will appear here when a real release exists — not before.

---

## Installation

Verified against this repository. Training, evaluation, and prediction additionally
require `torch` (and `segment-anything` for the `unet` backend), which are not declared
in the base dependencies.

```bash
# 1. Clone
git clone https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic.git
cd Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install the package plus the test extra (pytest)
pip install -e ".[test]"
# For a real training run, add the heavy dependencies in the same environment, e.g.:
# pip install torch segment-anything

# 4. Run the test suite (CPU-safe; CUDA tests auto-skip without a GPU)
python -m pytest
```

---

## Quickstart (CPU)

The public command path. A minimal `classes.yaml` and the folder layout shown below are
**illustrative** examples of the contract; the only configuration files shipped in the
repository are `configs/examples/flair_unet.yaml` and
`configs/examples/skyscapes_unet.yaml` (for the built-in FLAIR / SkyScapes adapters).

```bash
aerial-seg doctor                    # environment & built-in ontologies
aerial-seg ontology list             # flair-12, shared-aerial-3, skyscapes-dense-20

# Validate a folder dataset (deterministic JSON report, includes the leakage-audit summary)
aerial-seg data validate --config path/to/experiment.yaml

# Train, then evaluate, then predict — all on CPU with a light model
aerial-seg train     --config path/to/experiment.yaml
aerial-seg evaluate  --run path/to/run_dir --split val
aerial-seg predict   --checkpoint path/to/run_dir/model.ckpt \
                     --input path/to/image.png \
                     --output path/to/prediction_dir
```

A minimal folder-dataset config (illustrative):

```yaml
schema_version: 1
project:
  name: folder-quickstart
  seed: 7
data:
  adapter: folder
  ontology: custom-scene
  root: data
  classes_yaml: classes.yaml
model:
  name: unet                   # or tinysegmenter (lighter, no encoder)
  backend: smp
  encoder_name: resnet34
  encoder_weights: imagenet
  in_channels: 3
training:
  batch_size: 2
  epochs: 2
  learning_rate: 0.01
  device: cpu
output:
  root: artifacts
```

> Example configs for the built-in adapters live in
> [configs/examples/](configs/examples/). They point at external FLAIR / SkyScapes
> data and are not runnable without that data.

---

## Dataset format

The initial RGB semantic-segmentation contract:

```
dataset/
├── images/
│   ├── train/
│   └── val/
├── masks/
│   ├── train/
│   └── val/
└── classes.yaml
```

- **Relative sample-ID pairing** — `images/train/foo/bar.png` pairs with
  `masks/train/foo/bar.png` by relative path; missing, duplicate, or unmatched files fail
  loudly.
- **Raw mask IDs** — masks carry integer *raw* class IDs, remapped to zero-based *train*
  IDs via `classes.yaml`.
- **Ignore index** — a declared ignore ID (e.g. `255`) is excluded from training and
  metrics.
- **Prediction-only splits** — an `images/{split}` directory without a matching
  `masks/{split}` is treated as prediction-only; it is rejected by `evaluate` but accepted
  by `predict`.
- **Custom ontology resolution** — `classes.yaml` names, raw IDs, colors, and ignore
  behaviour are resolved lazently at load time, so the model's output channels and
  training IDs are derived from the file.
- **Current limitation** — RGB semantic segmentation only. Multispectral, GeoTIFF,
  polygon/RLE, instance, and panoptic inputs require additional adapters (roadmap).

### `classes.yaml` example

```yaml
name: custom-scene
ignore_index: 255
classes:
  - raw_id: 1
    train_id: 0
    name: ground
    color: [200, 30, 30]
  - raw_id: 2
    train_id: 1
    name: roof
    color: [30, 200, 30]
  - raw_id: 3
    train_id: 2
    name: water
    color: [30, 30, 200]
```

---

## Research evaluation

- **Native vs shared-label evaluation** — native (dataset-specific) results are always
  reported first. Shared-label results are permitted only when a reviewed mapping exists.
- **Ontology mappings** — versioned relationships (`exact`, `merge`, `partial`,
  `source-only`, `target-only`) with provenance and rationale.
- **Retained-label coverage** — how much of the target split is actually covered by the
  mapping, recorded for both directions.
- **Unmapped predictions** — predictions on valid retained targets that the mapping cannot
  place are counted as **errors (false negatives)**, never silently dropped.
- **Split / leakage audits** — exact-duplicate hashing, pair-ID consistency, cross-split
  group checks, and an optional perceptual-hash near-duplicate boundary; the summary is
  embedded in the `data validate` report.
- **Manifests** — every run records config, Git state, seed, device, ontology & mapping
  versions, split fingerprint, and metrics so results can be regenerated.
- **Why mIoU alone is insufficient** — a single macro number hides class support, retained
  coverage, leakage, and which classes drive the score. The project reports per-class
  support and IoU, coverage, and audit status alongside the aggregate.

---

## Roadmap

Detailed plans live in the linked documents.

- [Project vision](docs/PROJECT_VISION.md) — the target system and scientific questions.
- [Current state](docs/CURRENT_STATE.md) — what is verified today.
- [Roadmap](docs/ROADMAP.md) — phased plan and progress.

Future phases, in order:

1. **Semantic benchmark reliability** — multi-seed result matrices, formal benchmark spec.
2. **Spatial / geographic auditing** — region-disjoint splits, footprint leakage checks.
3. **Reliability metrics** — boundary metrics, calibration, uncertainty, bootstrap CIs.
4. **Instance segmentation** — COCO-style adapter, instance ontology, AP metrics.
5. **Panoptic segmentation** — thing/stuff contracts, PQ/SQ/RQ.
6. **Community release & research paper** — adapters, cards, mappings, reproducible
   artifacts, and a paper separating infrastructure from scientific findings.

---

## Datasets & reference models

The thesis evaluated a set of modern architectures. The legacy reference implementations
remain in the repository under `models/`; the tested `unet` and `tinysegmenter` entries are
what the current `aerial-seg` workflow builds on. Reference architectures originally
benchmarked include U-Net, DeepLabV3+, UPerNet, and Mask2Former.

- Datasets: [DLR SkyScapes](https://www.dlr.de/en/eoc/about-us/remote-sensing-technology-institute/photogrammetry-and-image-analysis/public-datasets/dlr-skyscapes) ·
  [FLAIR](https://ignf.github.io/FLAIR/FLAIR2/flair_2.html)
- Additional reading: [Shared ontology protocol](docs/SHARED_ONTOLOGY_PROTOCOL.md) ·
  [Scientific & community plan](docs/SCIENTIFIC_COMMUNITY_PLAN.md) ·
  [Phase 0 status](docs/PHASE_0_STATUS.md)

---

## Contributing

The project is in pre-alpha. The public API and dataset contract are still stabilising, so
contributions are welcome on: dataset-format issues, ontology/mapping coverage, leakage
and reliability metrics, and test coverage. Open an issue or pull request against the
`main` branch; run `python -m pytest` before submitting.

---

## Citation

There is no formal citation or publication yet. Until a paper or versioned release exists,
please reference the repository directly:

```bibtex
@software{aerial_seg_lab,
  title   = {GeoSegAudit: an ontology-aware laboratory for heterogeneous aerial segmentation},
  author  = {Qchiqache, Ryan},
  url     = {https://github.com/RyanQchiqache/Benchmarking-SOTA-Semantic-Semantic-Semantic-Semantic-Semantic},
  version = {0.0.0 (development)},
  year    = {2026},
}
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Dataset and model artifacts
retain their own upstream terms.
