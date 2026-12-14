"""Thin research alias for the canonical domain-shift / CKA analysis driver.

Canonical implementation: :mod:`legacy.models.run_domain_shift_cka`.

This is a no-logic re-export shim. The :mod:`research.domain_shift` package
``__init__`` registers the canonical module object under this dotted name in
``sys.modules`` so that both spellings resolve to the *same* module; this file
simply re-exports the public names for discoverability and standalone imports.
"""
from legacy.models.run_domain_shift_cka import *  # noqa: F401,F403
