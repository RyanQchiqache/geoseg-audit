# Legacy research surface

This directory contains the preserved dataset, preprocessing, utility, model,
configuration, and environment code from the original research workflows.
It remains available for reproducibility and compatibility, but is not part of
the installable `aerial-seg-lab` package. Prefer the public `src/aerial_seg_lab`
API for new work.

The former root-level compatibility packages were removed in this breaking
structure release. Import preserved code through `legacy.datasets`,
`legacy.preprocessing`, `legacy.utilities`, and `legacy.models`.
