"""Compatibility shim for the legacy ``preprocessing`` package.

The real implementation now lives at ``legacy/preprocessing/`` (import it as
``legacy.preprocessing``). This package is a thin shim so that every
pre-existing import path keeps working unchanged:

    from preprocessing import flair_preprocessing, dlr_preprocessing
    from preprocessing.flair_preprocessing import prepare_datasets_from_csvs
    from preprocessing.dlr_preprocessing import load_data_dlr
    import preprocessing.flair_preprocessing as fp
    import preprocessing.dlr_preprocessing as dp

Uses ``__path__`` delegation (lazy): the standard import machinery resolves
submodules via the filesystem (``legacy/preprocessing/``) on first access.
This avoids force-importing both modules (which execute config-loading and
augmentation-build logic at import time) when only one is needed.

No ``sys.modules`` registration is required because no code in this repository
imports both ``preprocessing.*`` and ``legacy.preprocessing.*`` — there is no
dual-identity risk.
"""
from legacy.preprocessing import __path__ as _path  # noqa: F401

__path__ = _path
