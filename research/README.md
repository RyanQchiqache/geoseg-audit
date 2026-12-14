# Research surface

The domain-shift research drivers live canonically in `legacy/models/`. This
package exposes them under a discoverable `research.domain_shift.*` path
without duplicating any logic.

- `research.domain_shift.eval_cross_domain` — cross-domain evaluation driver
  (canonical: `legacy.models.eval_cross_domain`).
- `research.domain_shift.run_domain_shift_cka` — CKA / shared-ontology driver
  (canonical: `legacy.models.run_domain_shift_cka`).

Both spellings resolve to the *same* module object (registered in
`sys.modules`), so `isinstance`/identity checks and `monkeypatch` on either
path affect the same object. The canonical code stays in `legacy/models/` and
is not merged into the framework.

Run these drivers from the repository root with `src` importable, e.g.:

```bash
PYTHONPATH=src bench_venv/bin/python -c \
  "import research.domain_shift as ds; print(ds.run_domain_shift_cka)"
```

They depend on the legacy model, dataset, preprocessing, and visualisation
compatibility packages; install the legacy/runtime dependencies before use.
