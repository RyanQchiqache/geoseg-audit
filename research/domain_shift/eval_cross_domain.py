"""Thin research alias for the canonical cross-domain evaluation driver.

Canonical implementation: :mod:`legacy.models.eval_cross_domain`.

This is a no-logic re-export shim. The :mod:`research.domain_shift` package
``__init__`` registers the canonical module object under this dotted name in
``sys.modules`` so that both spellings resolve to the *same* module; this file
simply re-exports the public names for discoverability and standalone imports.
"""
from legacy.models.eval_cross_domain import *  # noqa: F401,F403
