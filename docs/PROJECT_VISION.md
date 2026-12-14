# Project Vision: A Unified Segmentation Research Laboratory

## 1. Purpose

This project extends the bachelor-thesis codebase from a study of FLAIR and SkyScapes domain shift into a reproducible research laboratory for heterogeneous aerial segmentation.

The system should let a researcher bring a dataset, declare its task and label semantics, select a compatible model, run a controlled experiment, and receive an auditable result package without editing framework source code.

The scientific purpose is stronger than automatic training:

> Make segmentation results comparable and trustworthy when datasets differ in task, taxonomy, annotation format, geography, sensor, resolution, and split policy.

## 2. Scope of the final system

The platform will support three task contracts:

```text
semantic:  image -> per-pixel class mask
instance:  image -> instance masks + class IDs
panoptic:  image -> thing instances + stuff regions
```

The tasks share configuration, dataset discovery, model registries, checkpointing, manifests, split auditing, and reporting. They do not share an invalid universal target representation: each task keeps its own annotation, model-output, conversion, and metric contract.

## 3. User workflow

```text
dataset + metadata
    -> validate files, labels, splits, ontology, and leakage
    -> choose compatible task/model/protocol
    -> train with fixed configuration and seeds
    -> checkpoint and record a manifest
    -> evaluate native labels
    -> optionally evaluate an explicit shared taxonomy
    -> predict/export results
    -> compare runs with uncertainty, coverage, and audit status
```

The user-facing surfaces are a Python API, a CLI, and eventually a Streamlit interface. They must call the same engine; scientific logic must not exist only in the UI.

## 4. Dataset contract

Every adapter declares:

- task and annotation format;
- input modality and channel count;
- native ontology and ignore/void policy;
- split names and split role;
- sample pairing rule;
- optional scene, flight, region, temporal, and geospatial metadata;
- license, provenance, and known limitations.

The initial RGB folder contract is:

```text
dataset/
├── images/{train,val,...}/
├── masks/{train,val,...}/
└── classes.yaml
```

Additional adapters may support COCO instances, panoptic IDs, GeoTIFF, polygons, RLE, multispectral imagery, or geospatial footprints. Each adapter must convert to a typed task contract rather than leaking format-specific assumptions into the training engine.

## 5. Ontology and mapping contract

Native labels are never silently treated as universal labels. A versioned ontology records raw IDs, train IDs, names, colors, ignore IDs, and provenance.

Cross-dataset mappings record exact, merge, partial, source-only, target-only, and unknown relationships, together with rationale, reviewer status, and retained coverage.

Native evaluation is always reported first. Shared-label evaluation is permitted only when a reviewed mapping exists. Unmapped predictions on valid targets remain visible as errors; they are never silently dropped.

## 6. Model contract

Every model adapter declares:

- supported tasks;
- input channels and modality assumptions;
- output contract;
- supported checkpoint/pretrained revisions;
- conversion requirements;
- resource expectations.

An incompatible dataset/model/task combination must fail before training. Adding a model should require a registry entry, not changes throughout the engine.

## 7. Research evaluation protocol

Every run records:

- resolved configuration and seed;
- model and pretrained revision;
- dataset card and split fingerprint;
- ontology and mapping versions;
- leakage/split audit;
- hardware, precision, batch size, and compute budget;
- checkpoints and code revision;
- metrics and prediction artifacts.

Metrics are task-specific:

- semantic: IoU, Dice, accuracy, class support, boundaries, calibration, uncertainty;
- instance: AP50/AP75, size-stratified AP, precision/recall, missed and duplicate instances;
- panoptic: PQ, SQ, RQ, thing/stuff breakdown, void and unknown handling.

Comparative claims require fixed splits, at least three seeds where practical, dispersion or confidence intervals, and explicit coverage/leakage limitations.

## 8. Scientific questions

The benchmark should investigate:

1. How much do scores change after explicit ontology alignment?
2. How much do random tile splits inflate apparent generalization?
3. Does ontology-aware multi-dataset training improve unseen-domain transfer?
4. Which classes, sensors, resolutions, and geographies cause failures?
5. Does uncertainty or calibration predict cross-domain failure?
6. How do semantic, instance, and panoptic tasks degrade differently under domain shift?
7. Which reported improvements survive stricter split and coverage protocols?

## 9. Year-scale execution order

### Stage A — Stable semantic foundation

Finish public train/evaluate/predict, model registry, manifests, folder validation, and leakage reporting. Keep the existing FLAIR/SkyScapes benchmark reproducible.

### Stage B — Research benchmark metadata

Complete dataset cards, ontology mappings, split provenance, leakage policies, benchmark specifications, and result matrices.

### Stage C — Reliability and domain shift

Add geographic/group-aware splits, boundary metrics, calibration, uncertainty, bootstrap intervals, and fixed multi-seed cross-domain experiments.

### Stage D — Instance segmentation

Add a COCO-style adapter, instance ontology, compatible model, AP metrics, prediction export, and synthetic end-to-end tests.

### Stage E — Panoptic segmentation

Add thing/stuff/panoptic contracts, conversion policies, PQ/SQ/RQ, compatible models, and panoptic export.

### Stage F — Community release

Publish adapters, dataset cards, mappings, benchmark manifests, reproducibility scripts, documentation, model cards, releases, and a paper separating infrastructure from scientific findings.

## 10. Definition of success

Success is not the number of supported models. It is a trusted workflow where:

- a new researcher can add a dataset without editing engine source;
- incompatible labels and tasks fail clearly;
- every result states what it measures and what it cannot claim;
- cross-dataset scores include mapping and coverage context;
- leakage, uncertainty, and split limitations are visible;
- published tables and figures can be regenerated from versioned run artifacts.

