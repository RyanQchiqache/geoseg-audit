# GSA-002 — Research & Protocol Review

**Status:** ready_for_review
**Base HEAD:** `121fd789b841f799162e313362a897212cbfa21f` (main = origin/main)
**Scope:** documentation/research only. No code, no dependencies, no dataset/weight downloads, no roadmap changes, no commit/push/tag.
**Sources:** spec 03–06 (reconstruction v0.1, proposed until repository review), live repository at HEAD, and primary sources fetched during this session.

## 1. Reference verification

All references were resolved to a primary source. Two errors in spec 03 are corrected below. Mark unknown rather than assume absent.

| Work | Verified identity | Status | Note |
|---|---|---|---|
| FLAIR | Garioud et al., 2022, arXiv 2211.12979; code https://github.com/IGNF/FLAIR-1 | verified | 10 cm resolution, France; not in spec 03 table (add). DLR license terms are reported, not a legal determination. |
| SkyScapes | Azimi et al., "SkyScapes — Fine-Grained Semantic Understanding of Aerial Scenes", ICCV 2019, arXiv **2007.06102** | **corrected** | Spec 03 cites arXiv **1903.07061**, which is a Twitter-harvesting paper — wrong ID. |
| Roberts et al. | "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", Ecography 40(8):913–929, 2017, DOI 10.1111/ecog.02881 | verified | dependence-aware validation. |
| MSeg | Lambert, Liu, Sener, Hays, Koltun, "MSeg: A Composite Dataset for Multi-Domain Segmentation", CVPR 2020; TPAMI 45(1):796–810, 2023, DOI 10.1109/TPAMI.2022.3151200; arXiv 2112.13762; code https://github.com/mseg-dataset/mseg-api | verified | multi-domain taxonomy harmonization + relabeling; closest prior to RQ1/RQ3. |
| Bevandic et al. | "Learning Semantic Segmentation from Multiple Datasets with Label Shifts", BMVC 2022; related: arXiv 2207.08445 (universal taxonomies), 2108.11224 (overlapping labels) | **partially verified** | ECVA page returned 403; ECCV/BMVC venue not confirmed from primary page. Cite with venue pending confirmation. |
| Boundary IoU | Cheng, Girshick, Dollár, Berg, Kirillov, "Boundary IoU: A Boundary-Based Metric for Evaluating and Training Instance Segmentation Models", CVPR 2021, arXiv 2103.16562 | verified | spec 11 mandates Boundary IoU (not yet built in framework). |
| Guo et al. | "On Calibration of Modern Neural Networks", ICML 2017, arXiv 1706.04599 | verified | ECE / temperature-scaling foundations. |
| ValUES | https://github.com/IML-DKFZ/values | verified | segmentation uncertainty under ambiguity and shift. |
| TorchGeo | Stewart et al., "TorchGeo: Deep Learning With Geospatial Data", ACM TOS 11(4):1–28, 2025; code **https://github.com/torchgeo/torchgeo** (org is `torchgeo`, not `microsoft/torchgeo`) | **corrected** | CRS-aware datasets/samplers/transforms; MIT. |
| MMSegmentation | OpenMMLab, "MMSegmentation: OpenMMLab Semantic Segmentation Toolbox and Benchmark", Apache-2.0; code https://github.com/open-mmlab/mmsegmentation | verified | unified benchmark; supports Potsdam/Vaihingen/LoveDA/iSAID; has `boundary_loss` (loss, not Boundary IoU metric). |

## 2. Competitor matrix

| Capability | TorchGeo | MMSegmentation | MSeg | Bevandic 2022 | ValUES | **GeoSegAudit (repo)** |
|---|---|---|---|---|---|---|
| CRS / geographic-aware data loading | yes | no | no | no | no | partial (GeoTIFF; CRS not yet enforced) |
| Unified label-space harmonization | no | no | **yes** (relabeling) | **yes** (universal taxonomies) | no | two mapping systems (runtime remap + review contract) |
| Native per-dataset mIoU/IoU | no | yes | yes | yes | yes | yes (framework `metrics.py`) |
| Cross-domain / shared-taxonomy mIoU | no | partial | **yes** (zero-shot transfer) | **yes** | partial | partial (review contract defined, not fully wired) |
| Boundary-sensitive metric | no | `boundary_loss` (training loss) | no | no | no | **Boundary-F1 in legacy `models/evaluation.py` only**; Boundary IoU mandated, not built |
| Calibration (ECE/NLL/Brier) | no | no | no | no | **yes** | not built (GSA-013) |
| Spatial/region-disjoint splits (leakage control) | patch sampler (random) | no | no | no | no | not built (GSA-007) |
| Coverage / support accounting (target vs prediction) | no | no | partial | partial | partial | **designed (04/05/11)**; not implemented |
| Reproducible run manifests / audit layer | no | no | no | no | no | **yes (core differentiator)** |
| Pre-registration / conclusion-stability analysis | no | no | no | no | no | **designed (05/12)**; not implemented |

**Reading.** No single tool combines (a) geospatial-aware loading, (b) auditable shared-taxonomy coverage accounting, (c) spatial-split leakage control, and (d) a reproducibility/audit layer. MSeg and Bevandic 2022 are the closest prior work on label-space harmonization and zero-shot cross-domain transfer; MMSegmentation and TorchGeo cover training/benchmark and data plumbing respectively. The proposed differentiator is the **joint auditable protocol** and the **empirical stability analysis of cross-domain conclusions under defensible taxonomy and split policies**, not any isolated metric.

## 3. Frozen semantic-v1 research scope (provisional, per spec 04 alternative C)

Primary scope, in priority order:

1. **RQ1 — Taxonomy sensitivity.** On identical, fixed predictions, how much do cross-domain IoU and coverage change across pre-approved shared-taxonomy mappings? Primary metric: mIoU on common support. Report signed paired differences, target coverage, prediction coverage.
2. **RQ3 — Conclusion stability.** How stable are architecture rankings across approved taxonomy/split policies? Report Kendall tau-b, pairwise reversals, per-model deltas. No significance claim from rank correlation alone.
3. **RQ4 — Reliability.** Calibration (ECE/NLL/Brier) and Boundary IoU under domain shift, native probabilities only unless a coherent shared-probability contract is approved.
4. **RQ2 — Spatial dependence.** Random tile split vs region-disjoint split vs a common untouched holdout. Requires verified spatial metadata and budget approval; **fallback to A (taxonomy-only) if geographic metadata is inadequate**, with the narrowed claim disclosed.

First controlled case: **FLAIR + SkyScapes** (both verified, both fine-grained aerial). FLAIR 10 cm France; SkyScapes 31 categories. Mappings must be independently reviewed and frozen before any test-score inspection.

**Out of scope for semantic-v1:** learned taxonomy alignment (alternative D, future); change detection; instance/panoptic; open-vocabulary; new dependencies; GPU/cloud runs.

## 4. Novelty boundaries — what is NOT claimed as new

Explicitly **not** novel (established in the literature above):
- Cross-dataset label harmonization / universal taxonomies (MSeg, Bevandic 2022).
- Zero-shot cross-domain segmentation transfer (MSeg).
- Boundary-sensitive evaluation (Boundary IoU, CVPR 2021; `boundary_loss` in MMSegmentation).
- Calibration metrics and temperature scaling (Guo 2017).
- Dependence-aware / spatial cross-validation (Roberts 2017).
- CRS-aware geospatial data loading (TorchGeo).

**Claimed contribution (narrow, auditable):**
- An **auditable evaluation layer** that reports coverage (target vs prediction vs common support) alongside mIoU, keyed to versioned run manifests, so that cross-domain conclusions are reproducible and auditable.
- A **joint protocol + empirical analysis of conclusion stability** (RQ1 + RQ3 together) under defensible taxonomy and split policies — the combination, not any single piece.
- **Spatial-split leakage control** (RQ2) applied to aerial fine-grained segmentation with documented residual confounding.

If a close published protocol already provides the same joint functionality + empirical analysis, recast as a replication/software contribution (spec 04 falsification gate). If model rankings are stable and effects small, report that rather than manufacture a positive result.

## 5. Residual / unknown items (mark unknown, do not assume)

- Bevandic 2022 exact venue (ECCV vs BMVC) — not confirmed from primary page.
- FLAIR/SkyScapes license redistribution terms — reported, not a legal determination.
- Whether SkyScapes 31 categories and FLAIR 10 cm resolution survive to the exact released splits used — to be verified against actual releases before RQ1 (spec 03 review procedure).
- DLR license terms for SkyScapes — to be checked before redistribution.

## 6. Owner decisions still required (carried forward from GSA-001)

1. **GSA-002 scope freeze** — this document (in progress; owner acceptance pending).
2. Lazy geospatial dependency for GSA-008/009/010.
3. Boundary-metric definition for GSA-012 (Boundary IoU per spec 11, replacing legacy Boundary-F1).
4. Calibration semantics for GSA-013 (native probabilities only vs shared-probability contract).
5. Package rename `aerial-seg-lab` → GeoSegAudit (deferred; requires approval).

## 7. Files changed this task

- **Created:** `docs/RESEARCH_REVIEW_GSA002.md` (this file).
- **Read (no change):** specs 03–06, AGENTS.md, `pyproject.toml`, `src/aerial_seg_lab/metrics.py`, `models/evaluation.py`, `src/aerial_seg_lab/data/shared.py`, `src/aerial_seg_lab/data/ontology_mapping.py`.
- **No code, no test, no dependency, no roadmap change.**

## 8. Verification

- Reference IDs confirmed against arXiv export API and project GitHub pages (this session).
- Two spec-03 errors corrected (SkyScapes arXiv ID; TorchGeo org).
- Competitor matrix grounded in fetched repository READMEs (TorchGeo, MMSegmentation, MSeg).
- No baseline re-run required (documentation-only task); frozen baseline from GSA-001 remains 356 passed.
