# Changelog

All notable changes to FUSE (`fusepoint`) are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/).

## [2.0.1] - 2026-10-02

Kernel floor raised to `sigma-c-framework>=6.0.1,<7`. No API change.

### Changed

- Readings follow the 6.0.1 kernel, which counts a peak by **topographic
  prominence** (height above the higher flanking saddle) instead of a bare
  height threshold. On noisy curves the kernel now reports fewer spurious
  peaks. In the bundled web demos, server-load `error_rate` moves from
  `NOT_RESOLVABLE` to `OK`, learning-rate `gradient_norm` and the reaction
  rate move from regime II to regime I, and cell survival drops from 9 to 2
  peaks. Scores and grades of the demos are unchanged.
- Cards and sheets show the kernel's new regime-I shape note when a single
  peak does not match a one-mode template: `OK` means one resolved peak under
  the convention, not one physical mode.
- The 6.0.1 kernel rejects a non-positive dial on every entry path. FUSE
  already shifted such dials before the kernel call, so FUSE input handling is
  unchanged.

### Fixed

- `test_adaptive_default_smoothing_scales_with_n` asserted on the kernel's
  peak count, which pinned the old height-threshold behaviour. It now counts
  the noise wiggles on FUSE's own chi curve, which is what the adaptive
  smoothing controls.
- README example images regenerated with the 6.0.1 kernel.

## [2.0.0] - 2026-09-24

FUSE becomes the graphical layer over the **sigma_c v6** disciplined-reader
kernel (`sigma-c-framework>=6.0.0,<7`). One release replaces the 1.1.1 hotfix
and the 1.2.0 port that were planned in between.

### Breaking

- `sigma-c-framework` 6.0 removed the `sigma_c_v4` module that 1.x imported
  for `deep=True`; 1.1.0 fails on every fresh install. 2.0.0 binds to the
  `sigma_c` kernel and pins `<7`.
- The kernel layer **always runs**. `deep=` is accepted, ignored, and raises a
  `DeprecationWarning`. A number without its verdict is not a reading.
- `analyze()` returns a `FuseResult` (`StabilityResult` is kept as an alias).
  The old kernel fields (`regime`, `citations`, `gamma_O`, `paper_doi`,
  `framework`) still exist; `regime_detail` is gone (use `result.kernel`).
- `scan()` sorts by verdict (OK first), then score.
- Paper anchor moved from the foundation preprint (20548818) to
  *The Parrot's Theorems* (`10.5281/zenodo.22066713`), read from
  `sigma_c.__paper_doi__` instead of being hard-coded.
- The diagnosis string now leads with the verdict; the "paper Thm 8.5" wording
  is gone (those labels are ARCHIVED in the kernel's register).

### Added — the verdict layer

- `result.verdict` / `verdict_reason` / `verdict_remediation` / `trusted`: the
  kernel's 4-code applicability verdict on sigma_c.
- `result.sigma_c`, `sigma_c_display`, `resolution_band` (half the local grid
  cell, coupled significant digits, prominence range — **not** a CI),
  `peak_count`, `gamma_O`, `rho_star`, `window`, `falsifiable`, `tau_bridge`
  (withheld on a shifted dial), `blindness`, `notes`, `kernel.citations`
  (rendered short with the register's proof status).
- `result.kernel` — the full `KernelReading`, with the untouched
  `sigma_c.Result` as `result.kernel.result`.
- **Dial handling.** Dials with zero or negative values (temperature in C, a
  parameter from 0) are shifted before the kernel call by the kernel's own rule,
  the shift is recorded, every location is mapped back to the user's units.
  Without this the kernel's log-domain refinement returned silent NaNs.
- **Dial convention** `dial="auto"|"linear"|"log"`: chi = |dy/dx| (linear) or
  |x dy/dx| (kernel-native, geometric grids). Auto-detected and recorded.
- **Convention sweep** `result.sweep()` / `sweep_table()`: verdict, regime,
  peak count and sigma_c across prominence × smoothing. The verdict as a
  function, not a scalar.
- **Stability range** `result.stability()`: derived from the sweep, the largest
  set of OK cells whose sigma_c agree within one grid cell, the smoothing and
  prominence range they cover, whether the declared setting lies inside, and a
  tier (ROBUST: at least two thirds of the cells agree; CONDITIONAL: a cluster of
  three or more; FRAGILE: fewer). Shown on the card, the sheet, the summary, the
  Markdown, the JSON and the web app, always with the caveat that it is a
  coverage count over a fixed grid of declared conventions, not a probability.
- Default smoothing is **adaptive**: `kernel_sigma=None` resolves to 0.6 at 100
  samples scaling with sqrt(n/100); the resolved value is recorded in
  `settings["kernel_sigma"]`, the declaration in `settings["kernel_sigma_declared"]`.
  Ten thousand points are no longer read with a 0.6-sample kernel.
- Peaks within three grid cells of a neighbour (a broad top counted more than
  once by the kernel's strict-maximum count) are flagged in the recommendation
  and the diagnosis as one scale, never merged numerically.
- Web app: `dial = log` on a dial with values <= 0 is refused with a clear
  message; the sidebar shows the adaptive smoothing default for the loaded table.
- `profile=` — the kernel's declared-profile conditional tau (`tau_from_profile`),
  `replicates=` — the kernel's approximate replicate bootstrap CI,
  `operator=`/`spectrum=`/`T_star`/`sigma_axis`/`T_obs`/`gamma_A` — the certified
  tau route, `fusepoint.kernel.two_probe()` — the two-probe test.

### Added — glossary and full explanations

- `fusepoint.glossary`: every symbol, value and colour on the card and the
  sheet explained; shown in the web app's sidebar and under the card.
- The sheet wraps every cell: verdict reason, remediation, kernel notes, register
  notes and the null-cone note are printed in full. The card carries the full
  verdict reason and a taller notes strip.
- The web app shows the active conventions above the scan table and the card,
  the hero card follows the sidebar, and a "Full explanations" expander lists
  reason, remediation, kernel notes, theorem backing and the blindness map.

### Added — cards, sheet, tables

- **Card** redesigned: verdict badge, regime line, gauge (greyed when the verdict
  is not OK), observable with the kernel's sigma_c and resolution band (bootstrap
  CI only for a scalar reading), sensitivity with every resolved peak and the
  prominence threshold, a kernel column and a statistics column, recommendation,
  theorem backing with proof status, brand footer "powered by SIGMA C v6".
- **Report sheet** `result.sheet()` / `save_sheet()`: tables for the reading,
  the statistical layer, the convention sweep, the blindness map and the theorem
  backing, plus the kernel notes. Page height follows the content.
- **Scan table** `scan_table(results)` (DataFrame) and `render_scan_table()`.
- Exports: `to_dict()` (schema 2, JSON-safe), `to_json()`, `to_markdown()`.
- `fuse` command-line tool (scan a file, or card + sheet + JSON + Markdown for
  one column). `fuse-ui` unchanged.
- `CITATION.cff`.

### Changed — engine

- Savitzky–Golay derivative is now divided by the local grid step (correct
  |dy/dx| on non-uniform grids; unchanged on uniform ones).
- `kernel_sigma` now also scales the Savitzky–Golay window (relative to the 0.6
  default, so default results are unchanged); previously the smoothing knob had
  no effect under `method="auto"` on clean data.
- Diagnosis text is ASCII (`k` instead of the Greek kappa).

### Changed — web UI

- Sidebar with the declared conventions (prominence, smoothing, max peaks,
  window, dial, derivative), the statistical quality and an optional declared
  profile; every change re-reads live.
- Scan table with verdict column; card, sheet, JSON and Markdown downloads;
  sweep table; advanced section for the two-probe test, the replicate CI and
  the certified tau route (operator upload).
- Layout follows the pattern proven inside the Hugging Face iframe (no nested
  columns, no spinner, cards as PNG). `hf_space/app.py` is a thin wrapper that
  calls `fusepoint.web.main()`.

## [1.1.0] - 2026-06-27

- `deep=True` layer aligned to `sigma-c-framework` v5 (Branch-(ii) caveat,
  operational-floor flag, spectral-type axis); forced dark theme; explanation
  block visible on landing. **Broken by sigma-c-framework 6.0** (see 2.0.0).

## [1.0.x] and earlier

- 1.0.6 restored the original fuse-ui look; 1.0.1–1.0.5 Hugging Face Space
  rendering fixes; 1.0.0 polished release with the theorem-anchored layer and
  the Streamlit UI; 0.1.0 initial PyPI release (renamed from `fusekit`).
