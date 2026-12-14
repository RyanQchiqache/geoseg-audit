"""Compatibility shim for the legacy ``utilities`` package.

The real implementation now lives at ``legacy/utilities/`` (import it as
``legacy.utilities``). This package is a thin shim so that every pre-existing
import path keeps working unchanged:

    from utilities import utils
    from utilities.utils import COLOR_MAP_dense
    from utilities.config_loader import load_config
    from utilities.augmentation import build_aug_from_cfg
    from utilities.logger_config import ...

Uses ``__path__`` delegation (lazy): the standard import machinery resolves
submodules via the filesystem (``legacy/utilities/``) on first access.

No ``sys.modules`` registration is required because no code in this repository
imports both ``utilities.*`` and ``legacy.utilities.*`` — there is no
dual-identity risk.

Note: the real ``load_config`` (legacy/utilities/config_loader.py) resolves the
repository root via ``Path(__file__).resolve().parents[2]`` (legacy → utilities
→ root), so it still loads ``<root>/configs/<name>`` after the move.
"""
from legacy.utilities import __path__ as _path  # noqa: F401

__path__ = _path
