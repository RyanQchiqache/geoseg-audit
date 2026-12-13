# Shared aerial ontology protocol, version 1

Status: approved for implementation; benchmark results remain provisional until the evaluation engine consumes this API and full-dataset coverage has been reported.

## Purpose

FLAIR-12 and SkyScapes-Dense-20 do not share a native taxonomy. Native class IDs must never be compared directly. This protocol defines a conservative common space for cross-domain evaluation while ignoring classes without a credible correspondence.

## Shared classes

| Shared ID | Name | FLAIR-12 source classes | SkyScapes-Dense-20 source classes |
| --- | --- | --- | --- |
| 0 | Building | Building | Building |
| 1 | Artificial surface | Impervious surface | Paved road, paved parking place, bikeways, sidewalks, danger area, lane-markings, impervious surface |
| 2 | Vegetation | Coniferous, deciduous, brushwood, vineyard, herbaceous vegetation, agricultural land | Low vegetation, tree |

All other native classes map to ignore index `255`.

## Why three classes

The earlier experimental protocol included bare soil as a fourth shared class and mapped SkyScapes raw class `9` to it. The released SkyScapes-Dense class table defines raw class `9` as **danger area**. SkyScapes-Dense has no bare-soil class, so that comparison was invalid.

The three-class protocol retains only correspondences with a defensible semantic interpretation. “Artificial surface” is used instead of “impervious surface” because the SkyScapes side merges several separately annotated paved classes.

## Two required mapping paths

Dataset masks and model predictions use different ID systems:

- Raw FLAIR IDs are `1..12`; model outputs are `0..11`.
- Raw SkyScapes IDs are `1..20`; model outputs are `0..19`.

The framework therefore exposes separate operations:

1. `remap_raw_mask()` for released dataset masks;
2. `remap_train_mask()` for model predictions or already-relabelled masks.

Applying raw one-based mappings to zero-based predictions is forbidden and covered by regression tests.

## Evaluation requirements

- Report retained-pixel coverage for each domain and split.
- Compute metrics only where the target mask is not ignored.
- Aggregate native class probabilities into shared probabilities before argmax when model outputs permit it.
- If a model only exposes hard semantic predictions, disclose post-argmax mapping as a protocol deviation.
- Version any mapping change because it can change every reported cross-domain metric.
- Include per-shared-class IoU and support alongside macro mIoU.

## Known limitations

- The artificial-surface correspondence is necessarily broader on SkyScapes because its paved surfaces are fine-grained.
- Agricultural land is treated as vegetation while plowed land is excluded; seasonal appearance can challenge this assumption.
- Ignoring unmatched classes changes evaluation coverage. Results are comparable only when mapping version and coverage are both disclosed.

