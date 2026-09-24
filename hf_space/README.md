---
title: FUSE
emoji: 🧨
colorFrom: gray
colorTo: blue
sdk: streamlit
sdk_version: 1.46.0
app_file: app.py
pinned: false
license: agpl-3.0
short_description: Verdict-first tipping-point cards over the sigma_c v6 kernel.
---

# FUSE

**Find where your system breaks — and get told whether the reading can be trusted.**

Upload a table with a dial column and one or more observables. Every card leads
with the 4-code verdict of the `sigma_c` v6 disciplined-reader kernel
(OK / NOT_RESOLVABLE / NOT_APPLICABLE / NOT_IDENTIFIED), a resolution band that
is not a fabricated error bar, and a blindness map; the statistical stability
score follows. The report sheet carries the tables: reading, statistics,
convention sweep, blindness map, theorem backing with proof status.

This Space runs the bundled UI of the [`fusepoint`](https://pypi.org/project/fusepoint/)
PyPI package on top of [`sigma-c-framework`](https://pypi.org/project/sigma-c-framework/).

## Links

- **Source code**: <https://github.com/forgottenforge/fusepoint>
- **Kernel**: <https://github.com/forgottenforge/sigma-c-framework>
- **Paper**: *The Parrot's Theorems*, <https://doi.org/10.5281/zenodo.22066713>
- **Issue tracker**: <https://github.com/forgottenforge/fusepoint/issues>

## License

AGPL-3.0-or-later; a commercial licence is available from the upstream repository.
