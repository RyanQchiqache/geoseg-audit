# Repository audit

Audit date: 2026-12-12

Remediation has started. See [`PHASE_0_STATUS.md`](PHASE_0_STATUS.md) for the current implementation state; findings below describe the repository at audit time.

## Executive assessment

This repository is a promising research prototype, not yet a reusable framework. It already covers most of the semantic-segmentation lifecycle:

- aerial-image and mask loading;
- dataset-specific preprocessing for FLAIR and DLR SkyScapes;
- patch extraction and augmentation;
- a model factory spanning `segmentation_models_pytorch` and Hugging Face models;
- training, checkpointing, evaluation, and TensorBoard logging;
- patch-wise inference and a Streamlit application;
- early work on cross-domain evaluation and representation analysis with CKA.

The best framework opportunity is not “another training loop.” It is an approachable, reproducible aerial-segmentation laboratory that gives students one interface for classical CNN and transformer models, makes dataset label ontologies explicit, and supports defensible in-domain and cross-domain comparisons.

The project should not advertise publishable cross-domain results yet. The current label mappings and evaluation routes have correctness problems, and the main training route does not have a valid labeled test flow. Scientific integrity and one reproducible baseline should be fixed before adding more models or datasets.

## What is here today

| Area | Current assets | Framework potential | Current maturity |
| --- | --- | --- | --- |
| Data | `SatelliteDataset`, `FlairDataset`, TIFF/PNG/JPEG reading | A common dataset contract and user-defined adapters | Prototype |
| Preprocessing | FLAIR CSV ingestion, DLR folder ingestion, patching, relabeling | Dataset registry, tiling service, and ontology transforms | Prototype |
| Models | U-Net, U-Net++, FPN, DeepLabV3+, SegFormer, UPerNet, Mask2Former builders | Backend-neutral model registry and adapter API | Good raw material, duplicated paths |
| Training | AMP, AdamW, schedulers, early stopping, checkpoints, TensorBoard | A configurable trainer with stable run manifests | Prototype |
| Evaluation | mIoU, per-class IoU, accuracy, boundary F1, latency, VRAM | A standard benchmark/evaluator API | Useful, needs validation |
| Research | FLAIR/DLR shared taxonomy experiments and layerwise CKA | Domain-shift benchmark as a distinctive research module | Experimental; not publication-ready |
| Inference | Unified model bundle, patch prediction, large-image tiling | `predict` API and CLI | Strong starting point |
| User experience | Streamlit upload, overlay, legend, downloads | Teaching/demo front end | Useful demo, coupled to local config |

## Highest-priority findings

### P0: protect scientific validity

1. **The cross-domain label protocol is internally inconsistent.**

   Training converts raw FLAIR labels `1..12` to model outputs `0..11`, and raw DLR labels `1..20` to outputs `0..19`. In `run_domain_shift_cka.py`, the raw-label relabelers are then applied to zero-based model predictions. This creates an off-by-one semantic mapping. Raw-mask-to-shared and model-output-to-shared mappings must be separate, explicit, and tested.

2. **One DLR mapping contains a duplicate Python dictionary key.**

   `DLR_TO_SHARED` in `models/eval_cross_domain.py` assigns key `0` to both impervious surface and vegetation. Python silently keeps the later value. This mapping must have a single authoritative, reviewed source.

3. **`eval_cross_domain.py` currently evaluates incompatible native taxonomies.**

   Its docstring promises a four-class shared-label protocol, and shared datasets are constructed, but the active calls evaluate a FLAIR model against native DLR masks and a DLR model against native FLAIR masks. Those mIoU values have no valid class correspondence. Remove this route, label it exploratory, or restore a tested shared-ontology implementation.

4. **The alternative shared evaluator is not yet model-general.**

   `run_shared_eval()` assumes a tensor or `.logits`, while Mask2Former exposes query-class and query-mask outputs that need processor post-processing. It also maps hard predictions after argmax. A benchmark must define whether native probabilities/logits are aggregated into shared classes before argmax or native predictions are mapped after argmax; the two procedures are not equivalent.

5. **There is no valid end-to-end test split in the training entry point.**

   FLAIR preparation returns `None` because `main()` does not pass `test_csv_path`, then `train_and_evaluate()` constructs a `DataLoader(None)`. DLR's test dataset is image-only, but the evaluator expects `(image, mask)`. Decide on a labeled held-out test protocol and keep unlabeled prediction separate from evaluation.

6. **Channel ordering can silently change by ingestion route.**

   `SatelliteDataset._load_image()` reads ordinary images with OpenCV but does not convert BGR to RGB. The DLR bulk loader does convert. The same image can therefore have different channel semantics depending on how it entered the system.

Until these six issues have regression tests, treat existing in-domain metrics as historical evidence and cross-domain metrics as provisional.

### P0: make one baseline runnable on another machine

1. The active configuration contains user-specific absolute paths, `...` placeholders, an empty checkpoint, and experimental encoder values such as `february_2026`/`trial`.
2. `model_pipeline.py` forces offline Hugging Face mode, GPU `0`, CUDA launch blocking, and allocator settings at import time. These should be user options, not library behavior.
3. DLR image/mask pairing uses `sorted(...)` plus `zip(...)`; it neither matches by identifier nor checks equal counts. A missing file can silently shift or truncate pairs.
4. Dataset and preprocessing modules load the global config and build transforms/processors at import time. Importing a reusable library should not select a model, download/load a processor, mutate environment variables, or print all encoders.
5. The current README command relies on source-tree imports and a manual `PYTHONPATH`, rather than an installable package and CLI.

### P1: reduce maintenance risk

- Training and inference have separate model factories with different defaults and checkpoint behavior.
- Dataset-specific labels, class names, colors, and shared mappings are spread across dataset, utility, UI, and research files.
- `utilities/logger_config.py` defines `setup_logger` twice; the second definition replaces the first.
- `visualisation.py` has incompatible call signatures (`visualize_prediction` is called with arguments it does not accept) and assumes ordinary tensor logits for all models.
- `utilities/utils.py` mixes paths, label conversion, visualization, debugging, global configuration, and checkpoint serialization.
- `models/model_helpers/` appears to contain older implementations alongside the active factory, including a Keras import not represented by the environment.
- `requirements.txt` resembles a full environment freeze: it includes CUDA runtime packages, both OpenCV GUI and headless variants, transitive packages, and a generic `utils` package. This makes CPU installation and dependency maintenance unnecessarily difficult.
- Large commented-out code blocks and temporary scripts obscure the supported path.

### P1: add basic project infrastructure

At audit time, the tracked repository had no project-level `.gitignore`, package metadata, tests, CI workflow, software license, contribution guide, code of conduct, security policy, changelog, or machine-readable citation file. Local virtual environments, IDE files, caches, outputs, and temporary scripts were already present as untracked files. These should be addressed before public collaboration.

## Recommended framework boundary

The stable public core should contain five contracts:

1. `DatasetAdapter`: returns an image, native mask, metadata, and ontology identifier.
2. `Ontology`: owns class IDs, names, colors, ignore index, and mappings between taxonomies.
3. `ModelAdapter`: owns model construction, preprocessing, forward/loss behavior, post-processing, and checkpoint I/O.
4. `Experiment`: owns validated configuration, seeding, splits, training, and a run manifest.
5. `Evaluator`: consumes predictions and targets in the same declared ontology and produces metrics with protocol metadata.

The Streamlit app, CLI, tutorials, and research studies should call these contracts. They should not each reconstruct models or interpret labels independently.

## A practical target architecture

```text
src/aerial_seg_lab/
├── cli.py
├── config/
│   ├── schema.py
│   └── validation.py
├── data/
│   ├── base.py
│   ├── registry.py
│   ├── tiling.py
│   ├── ontology.py
│   └── adapters/{flair,skyscapes,folder}.py
├── models/
│   ├── base.py
│   ├── registry.py
│   └── adapters/{smp,huggingface}.py
├── engine/{train,evaluate,predict}.py
├── metrics/{segmentation,boundary,efficiency}.py
├── research/{domain_shift,cka}.py
└── artifacts/{manifest,checkpoint,report}.py
apps/streamlit_app.py
configs/{quickstart,flair,skyscapes}/
examples/
tests/{unit,integration}/
docs/
```

This is a destination, not a request for a large rewrite. Extract one vertical slice at a time while the existing scripts continue to work.

## Verification performed in this audit

- Inspected all tracked Python, YAML, requirements, and README files, plus the active uncommitted cross-domain work.
- Confirmed that all repository Python files compile with Python 3.12.
- Confirmed lightweight imports for config, augmentation, datasets, evaluation, and the model factory inside the existing virtual environment.
- Did not run training, dataset-dependent tests, checkpoint loading, GPU benchmarks, or metric reproduction because the datasets and checkpoint paths are machine-specific and no automated test fixtures exist.

## Overall judgment

The project has real potential because it combines three things that are usually separated: a beginner-facing experiment workflow, support for multiple model ecosystems, and domain-shift research on aerial imagery. Its moat is the explicit treatment of geospatial label ontologies and cross-domain evaluation—not the number of architectures in the factory.

The next milestone should be deliberately small: one command, one tiny or documented dataset path, one model, one deterministic run, one checkpoint, one evaluation report, and one test that proves every label means what the report says it means.
