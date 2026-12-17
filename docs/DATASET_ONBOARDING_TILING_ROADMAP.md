# Dataset onboarding and large-image tiling roadmap

## Goal

Make a labeled dataset usable with one command while keeping an advanced,
fully editable path. A user should be able to provide images and masks under
`train/`, `val/`, and `test/`; GeoSegAudit should inspect the data, generate a
draft ontology and training configuration, validate the result, and prepare
large images for training without silently changing labels or creating leakage.

The generated files remain ordinary project files so users can review and edit
them before training:

```text
dataset/
├── images/{train,val,test}/
├── masks/{train,val,test}/
├── classes.yaml       # generated draft, user-confirmable
└── config.yaml        # generated defaults, user-editable
```

## Existing implementation to reuse

`legacy/preprocessing/dlr_preprocessing.py::patchify_image_or_masks` already
provides a useful reference implementation:

- square patches with configurable `patch_size`;
- fractional overlap converted to a stride;
- right/bottom padding for images and masks;
- zero padding for images and `255` ignore padding for masks;
- paired image/mask patch extraction in `load_folder`;
- an explicit `patchify_enabled=False` escape hatch.

It is legacy-specific and not sufficient as the public service because it uses
global settings, returns arrays without source coordinates, has no manifest or
reconstruction API, and is not connected to the generic folder adapter. Its
padding and overlap semantics should become golden regression fixtures, not be
copied blindly.

## Implementation stages

### 1. Dataset inspection and onboarding

Add a public `aerial-seg init`/onboarding API that:

- discovers `images/<split>` and optional `masks/<split>` directories;
- validates image/mask pairing and split roles;
- detects channels, dimensions, file formats, and mask IDs;
- reads optional class metadata from JSON/YAML/Markdown when a documented
  parser can do so;
- generates a draft `classes.yaml` with raw IDs and placeholder names when
  semantic names are unavailable;
- generates a validated default `config.yaml` with model, device, seed,
  epochs, batch size, output directory, and ontology references;
- marks inferred values and warnings in a machine-readable onboarding report.

Never invent semantic class names silently. Placeholder names must be clearly
marked for confirmation.

### 2. Public tiling service

Create a model-independent tiling module under `src/aerial_seg_lab/data/` or a
dedicated preprocessing package. It should support:

- tile size, overlap or stride, padding mode, and mask ignore value;
- paired image/mask tiling with identical windows;
- deterministic tile IDs containing source ID and `(row, column, y, x)`;
- edge padding and an option to reject images smaller than a tile;
- preservation of split and group/scene identity;
- a tile manifest recording source path, coordinates, original size, padding,
  overlap, and ontology version;
- no cross-split tiles from the same source image or scene.

The DLR behavior (512 tiles, 50% overlap, image-zero/mask-255 padding) becomes
the first compatibility fixture.

### 3. Reconstruction and tiled prediction

Add overlap-aware reconstruction for logits or class masks:

- weighted averaging for logits and deterministic voting for masks;
- configurable overlap blending;
- removal of padding to the original dimensions;
- seam and coverage diagnostics;
- optional geospatial transform preservation for georeferenced inputs.

Training and prediction must use the same tile manifest so results remain
reproducible.

### 4. CLI and generated workflow

Add thin CLI commands around the public APIs:

```text
aerial-seg init --dataset DATASET --output PROJECT
aerial-seg prepare --config PROJECT/config.yaml
aerial-seg train --config PROJECT/config.yaml
aerial-seg evaluate --run RUN_DIR
aerial-seg predict --run RUN_DIR --input LARGE_IMAGE --output OUTPUT
```

`init` should generate files but not train automatically. `prepare` should be
explicit, deterministic, resumable, and write a preparation manifest.

### 5. Research-grade safeguards

Add tests and reports for:

- raw-ID discovery and class-name uncertainty;
- image/mask pairing and shape mismatch;
- deterministic tile coordinates and manifests;
- padding and ignore-label preservation;
- no source-scene leakage across splits;
- overlap coverage and reconstruction identity on synthetic arrays;
- large-image memory limits and bounded streaming behavior;
- backward-compatible non-tiled datasets.

## Completion criteria

The milestone is complete when a new user can provide a correctly structured
labeled dataset, run onboarding, review generated `classes.yaml` and
`config.yaml`, prepare tiles, train, evaluate, and reconstruct predictions—while
every inferred choice and tile transformation is recorded in manifests and
covered by deterministic tests.
