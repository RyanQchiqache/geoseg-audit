"""Compatibility shim for the legacy ``models`` package.

The legacy implementation lives under :mod:`legacy.models`; exposing its
package path here preserves imports such as ``models.evaluation`` without
duplicating or eagerly importing the heavy model modules.
"""

from legacy.models import __path__ as _legacy_path

__path__ = _legacy_path
