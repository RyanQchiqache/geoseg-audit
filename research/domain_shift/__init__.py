"""Compatibility aliases for the domain-shift research drivers.

The canonical implementations live at :mod:`legacy.models.eval_cross_domain`
and :mod:`legacy.models.run_domain_shift_cka`.  This package exposes them under
a discoverable ``research.domain_shift.*`` path so that scientific drivers have
a natural home in the repository while the canonical code stays in
``legacy/models/``.

Both ``research.domain_shift.<name>`` and ``legacy.models.<name>`` resolve to
the *same* module object (registered in ``sys.modules``), so:

* ``isinstance`` / identity checks work across both spellings;
* ``monkeypatch`` / ``setattr`` on either path affects the same object;
* no logic is duplicated.

Usage::

    from research.domain_shift import eval_cross_domain
    from research.domain_shift import run_domain_shift_cka
    # equivalent to:
    from legacy.models import eval_cross_domain, run_domain_shift_cka
"""
import sys as _sys


def _load(name):
    return __import__(name, fromlist=["*"])


_eval = _load("legacy.models.eval_cross_domain")
_sys.modules.setdefault("research.domain_shift.eval_cross_domain", _eval)

_cka = _load("legacy.models.run_domain_shift_cka")
_sys.modules.setdefault("research.domain_shift.run_domain_shift_cka", _cka)

# Expose the canonical module objects as attributes of this package.
eval_cross_domain = _eval
run_domain_shift_cka = _cka

__all__ = ["eval_cross_domain", "run_domain_shift_cka"]
