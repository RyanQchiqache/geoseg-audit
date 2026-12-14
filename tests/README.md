# Test layout

- `unit/` contains framework-level tests for pure `aerial_seg_lab` components.
- `integration/` contains CLI, manifest, and end-to-end workflow tests.
- `legacy/` contains regression tests for the preserved legacy research stack.

Run the complete suite from the repository root with:

```bash
bench_venv/bin/python -m pytest -q
```
