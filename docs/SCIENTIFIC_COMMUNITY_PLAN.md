# Scientific and community contribution plan

## Recommended positioning

Position the project as an **educational and reproducible aerial semantic-segmentation laboratory**, not as a collection of model scripts and not as a claim to reimplement every state-of-the-art method.

A clear statement of need could be:

> Aerial segmentation learners and researchers need one transparent workflow that makes label ontologies, tiling, model-specific preprocessing, cross-dataset evaluation, and reproducibility explicit across both convolutional and transformer model families.

That is credible, useful, and differentiated by the work already present in the repository.

## Potential contributions

### 1. Software contribution

A small backend-neutral API can make SMP and Hugging Face semantic-segmentation models behave consistently for training, checkpointing, evaluation, and tiled inference. The contribution is the stable contract and reproducibility layer, not merely wrapping upstream libraries.

### 2. Educational contribution

The project can become a progression from concepts to experiments:

- inspect an annotated aerial tile;
- train a small U-Net;
- understand confusion matrices and IoU;
- compare CNN and transformer preprocessing;
- run tiled inference on a large image;
- study class imbalance and boundary quality;
- reproduce a controlled domain-shift experiment.

Tutorials should explain what the framework is doing and expose intermediate artifacts. A “magic” trainer would weaken this contribution.

### 3. Benchmark contribution

A versioned protocol for FLAIR and DLR SkyScapes can be useful if it records exact splits, taxonomies, preprocessing, training budgets, uncertainty, efficiency methodology, and dataset licenses. Results should be generated from manifests rather than copied manually into tables.

### 4. Ontology contribution

The strongest distinctive component may be a tested representation of:

- raw dataset IDs;
- contiguous training IDs;
- display names and colors;
- ignored/void labels;
- many-to-one mappings into a shared evaluation ontology;
- mapping provenance and retained-pixel coverage.

This can generalize beyond these two datasets and prevent a common class of invalid cross-dataset comparisons.

### 5. Domain-shift research contribution

Once corrected, the repository can study whether architecture family, layer depth, or representation stability relates to cross-domain segmentation performance. The scientifically valuable package would include:

- a pre-registered or frozen evaluation protocol;
- mapping and leakage tests;
- multiple seeds and uncertainty;
- layer-selection rationale;
- CKA stability analysis;
- qualitative failures linked to class-level metrics.

This is better suited to a benchmark/workshop paper than the initial software release. The software must be reliable before research conclusions are attached to it.

## Collaboration model

Create contribution paths of increasing difficulty:

| Contributor level | Good contribution |
| --- | --- |
| First-time learner | Fix a tutorial, add a glossary example, improve an error message |
| ML student | Add a metric test, tiny model fixture, or visualization |
| Dataset expert | Review ontology IDs, add a dataset adapter/card, validate split logic |
| Model expert | Add a model adapter with checkpoint round-trip and smoke tests |
| Researcher | Add a protocol-backed experiment or reproduce an existing result |
| Maintainer | Review public contracts, releases, compatibility, and scientific claims |

Each issue should state the expected files, acceptance test, compute/data requirement, and whether results affect the benchmark. Label issues such as `good first issue`, `dataset-adapter`, `model-adapter`, `reproduction`, `needs-domain-review`, and `changes-results`.

## Governance and scientific review

- Keep code review and result review distinct. Passing tests does not establish that an ontology mapping or experimental claim is scientifically sound.
- Require two approvals for changes to benchmark splits, ontologies, metric definitions, or published result tables: one software review and one domain/protocol review when possible.
- Version any change that can alter reported numbers.
- Preserve older benchmark specifications and state which version a paper or model card used.
- Record contributor roles using a recognized taxonomy such as CRediT in papers/releases where appropriate.
- Publish a correction policy: incorrect results remain traceable, are marked superseded, and are regenerated rather than silently replaced.

## Reproducibility and artifact policy

For every published comparison, release:

- resolved configs and seeds;
- split file names or stable sample identifiers, subject to dataset terms;
- dataset version and official citation;
- code commit/release DOI;
- environment/container definition;
- run manifests and raw per-class metrics;
- scripts that regenerate tables and figures;
- checkpoint metadata and model cards;
- representative qualitative successes and failures.

Do not put third-party datasets into the repository. Link to official downloads, preserve their required attribution, and document which derived artifacts may be redistributed. FLAIR states that its datasets use Etalab Open Licence 2.0. The official SkyScapes page identifies DLR material as CC BY-NC-ND 3.0 and requests citation; because “NoDerivatives” and non-commercial terms can constrain redistribution, verify the exact dataset/download terms before publishing samples, modified labels, or bundled fixtures.

Useful official references:

- FLAIR project and license: <https://ignf.github.io/FLAIR/>
- DLR SkyScapes dataset, benchmark definitions, attribution, and download: <https://www.dlr.de/en/eoc/about-us/remote-sensing-technology-institute/photogrammetry-and-image-analysis/public-datasets/dlr-skyscapes>

## Release and citation path

### First public release

1. Confirm code ownership and choose an OSI-approved software license. **Completed: Apache-2.0.**
2. Stabilize the Phase 0 protocol and CPU smoke test.
3. Create `v0.1.0` with a changelog, model/dataset cards, and known limitations.
4. Add `CITATION.cff`; GitHub uses it to expose a “Cite this repository” action.
5. Connect releases to Zenodo so a versioned software archive receives a DOI.
6. Put the version DOI back into citation metadata and documentation.

Official guidance:

- GitHub citation files: <https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files>
- Zenodo repository integration: <https://help.zenodo.org/docs/vcs/enable-repository/>
- Zenodo software metadata: <https://help.zenodo.org/docs/vcs/describe-software/>

### Publication routes

These are complementary, not mutually exclusive:

- **Thesis and institutional repository:** archive the original scientific work and clearly relate it to later framework releases.
- **Software paper:** after the package has an open license, documentation, tests, a meaningful user community/use history, and a stable release, a venue such as the Journal of Open Source Software is a plausible target. JOSS explicitly expects open research software, documentation, tests, and a meaningful community contribution; it is not a venue for presenting new research results.
- **Benchmark or workshop paper:** use this for the validated cross-domain ontology, model comparison, and CKA findings. The experimental novelty and evidence belong here.
- **Zenodo software releases:** use version DOIs so others can cite the exact code that produced a result.
- **Hugging Face Hub:** publish permitted checkpoints with model cards describing training data, intended use, limitations, metrics, and the code release DOI.

JOSS guidance: <https://joss.readthedocs.io/en/latest/submitting.html>

## Community-facing documentation set

The first mature documentation should include:

- 10-minute quickstart;
- installation matrix for CPU and supported CUDA setups;
- semantic segmentation glossary;
- custom-dataset guide;
- model and dataset adapter specifications;
- ontology and cross-domain protocol;
- reproducibility guide;
- benchmark results with uncertainty and hardware context;
- architecture/API reference;
- contributing and governance guide;
- FAQ and troubleshooting;
- known limitations and responsible-use notes.

## Success measures

Avoid judging success mainly by stars or model count. Better indicators are:

- clean-clone quickstart success rate;
- time for a learner to train and interpret a baseline;
- percentage of reported runs with complete manifests;
- independent reproductions of a baseline within declared tolerance;
- external dataset/model adapters merged without core-engine edits;
- ontology/protocol changes caught by tests before publication;
- citations to a version DOI;
- sustained contributors other than the original author.

## Suggested project identity

The current repository title accurately describes the thesis but is too long for a package and CLI. Choose a short name only after checking package and repository availability. A useful naming pattern is:

> **Short name** — Reproducible Aerial Semantic Segmentation Lab

The thesis title can remain in the history, citation, and project description. Renaming is lower priority than scientific correctness and the first reproducible release.
