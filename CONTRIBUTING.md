# Contributing to FUSE

Thanks for considering a contribution. FUSE is small on purpose; the rules
below keep it that way.

## What FUSE is

FUSE (`fusepoint`) is the graphical layer over the `sigma_c` v6
disciplined-reader kernel (`sigma-c-framework`). It has two layers:

- the **kernel reading** — the 4-code verdict, regime, resolution band,
  gamma_O, blindness map and theorem backing, all computed by the kernel
  (`fusepoint/kernel.py` is the only place that calls it);
- the **statistical layer** — bootstrap CI, permutation test, sharpness and
  the 0–100 stability score (`fusepoint/engine.py`).

Everything else is presentation: `card.py` (card, sheet, tables),
`report.py` (Markdown), `web.py` (Streamlit), `cli.py`.

## Ground rules

1. **Never re-derive a kernel value.** Every number on a card that belongs to
   the kernel layer is the kernel's number, mapped back to the user's units
   where it is a location. If a value seems wrong, it is a kernel finding —
   open it upstream at <https://github.com/forgottenforge/sigma-c-framework>.
2. **A number without its verdict is not a reading.** No code path may show
   sigma_c without the verdict next to it; no "shallow" mode.
3. **Conventions are declared, recorded and swept.** A new knob that changes
   the reading must appear in `result.settings`, on the sheet and in the
   convention sweep, or it does not ship.
4. **Layouts are fixed.** Cards never use `bbox_inches="tight"`; long text
   wraps or truncates. Run `examples/demo.py` and look at the PNGs before you
   open a pull request.
5. **Keep the dependency pin.** `sigma-c-framework>=6.0.0,<7`. A kernel major
   bump is a FUSE major bump.
6. **No attribution noise.** Commit messages and files carry no tool or
   assistant credits.

## Development

```bash
git clone https://github.com/forgottenforge/fusepoint
cd fusepoint
pip install -e ".[dev,ui]"
pytest tests/ -v
python examples/demo.py          # writes the example cards
fuse-ui                          # the web app
```

The test suite runs in about ten seconds; it covers clean, noisy, degenerate
and non-positive dials, the declared-profile tau, the replicate CI, the
certified tau route, the two-probe test, every renderer and the exports. A
change to the engine must keep the two golden readings in `tests/`
(server load: `OK`, sigma_c 7230 ± 50; two steps: `OK`, regime II at 0.25 and
0.70) unchanged.

## Pull requests

- One topic per pull request.
- Add or extend a test for behaviour changes.
- Update `CHANGELOG.md` under an "Unreleased" heading.
- If the change touches what the kernel layer shows, say which kernel field it
  reads and link the kernel's `THEOREM_MAP.md` entry where applicable.

## Licence of contributions

By contributing you agree that your contribution is licensed under the same
terms as FUSE (AGPL-3.0-or-later, with the commercial licence option held by
Forgotten Forge). See `LICENSE`.
