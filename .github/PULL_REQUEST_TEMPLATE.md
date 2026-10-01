## Summary

What does this change, in one or two sentences?

## Layer

- [ ] Kernel reading (`fusepoint/kernel.py` — the only module that calls `sigma_c`)
- [ ] Statistical layer (`fusepoint/engine.py`)
- [ ] Card / sheet / tables / exports (`card.py`, `report.py`)
- [ ] Web UI / CLI (`web.py`, `cli.py`)
- [ ] Docs / tests / packaging

## Checklist

- [ ] `pytest tests/` passes
- [ ] `python examples/demo.py` runs and the PNGs look right (fixed layouts, nothing clipped)
- [ ] no kernel value is re-derived in FUSE; every kernel number comes from `KernelReading`
- [ ] a new convention (if any) is recorded in `result.settings`, on the sheet and in the sweep
- [ ] `CHANGELOG.md` updated
- [ ] no attribution noise in commits or files

## Kernel contract

Compatible with `sigma-c-framework` `>=6.0.1,<7`. If this PR reads a kernel field that
FUSE did not surface before, name it and the `THEOREM_MAP.md` entry it rests on.
