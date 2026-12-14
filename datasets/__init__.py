"""Compatibility shim for the legacy ``datasets`` package.

The real implementation now lives at ``legacy/datasets/`` (import it as
``legacy.datasets``). This package is a thin shim so that every pre-existing
import path keeps working unchanged:

    import datasets
    import datasets.satellite_data
    import datasets.flair_dataset
    from datasets.satellite_data import SatelliteDataset
    from datasets.flair_dataset import FlairDataset

Each ``datasets.*`` name is mapped to the corresponding ``legacy.datasets.*``
module object and registered in ``sys.modules`` so both spellings resolve to the
*same* module — preventing duplicate-class (``isinstance``) issues for code that
mixes the two paths.

Import order matters: ``satellite_data`` is loaded and registered *before*
``flair_dataset`` is imported, because ``flair_dataset`` does
``from datasets.satellite_data import ...`` internally. Registering the name
first makes that statement resolve against the already-imported module instead of
re-entering this shim (which would be a circular import).
"""
import sys as _sys


def _load(name):
    return __import__(name, fromlist=["*"])


try:
    _legacy = _load("legacy.datasets.satellite_data")
except Exception as _exc:  # pragma: no cover - defensive
    raise ImportError(
        "The 'datasets' package has moved to 'legacy.datasets'. "
        "Ensure the repository root is on sys.path so 'legacy' is importable."
    ) from _exc

# 1) satellite_data has no intra-package imports; load + register it first.
_satellite_data = _legacy
_sys.modules.setdefault("datasets.satellite_data", _satellite_data)

# 2) flair_dataset imports datasets.satellite_data internally; the name is now
#    registered above, so its body completes without re-entering this shim.
_flair_dataset = _load("legacy.datasets.flair_dataset")
_sys.modules.setdefault("datasets.flair_dataset", _flair_dataset)

# 3) Expose the submodules and public API as attributes of the `datasets`
#    package so both `datasets.satellite_data.X` attribute access and
#    `from datasets import SatelliteDataset` work.
satellite_data = _satellite_data
flair_dataset = _flair_dataset
SatelliteDataset = _satellite_data.SatelliteDataset
FlairDataset = _flair_dataset.FlairDataset

__all__ = ["SatelliteDataset", "FlairDataset", "satellite_data", "flair_dataset"]
