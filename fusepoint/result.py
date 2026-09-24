"""
FuseResult — the object returned by analyze().

Two layers, one object:

* the **kernel reading** (sigma_c v6): the 4-code verdict, the regime, sigma_c
  with its resolution band, gamma_O, the blindness map, the theorem backing —
  reachable as ``result.kernel`` (a KernelReading) and flattened onto the
  result for convenience (``result.verdict``, ``result.regime``, ...);
* the **statistical layer** (FUSE): the tipping point with a bootstrap CI, the
  permutation p-value, kappa, the safety margin and the 0-100 Stability Score.

Read the verdict before the score. ``result.trusted`` is True only when the
kernel says OK.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

from fusepoint.kernel import KernelReading, VERDICT_PLAIN


def _jsonable(obj):
    """Recursively convert numpy scalars/arrays and tuples for json.dumps."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


class FuseResult:
    """Result of a FUSE analysis. See the module docstring.

    Attributes (statistical layer)
    ------------------------------
    score, grade, diagnosis, critical_x, ci, kappa, p_value, safety_margin,
    components, x, y, chi, current_x, label, x_name, y_name

    Attributes (kernel layer, flattened from ``kernel``)
    ---------------------------------------------------
    verdict, verdict_reason, verdict_remediation, trusted, regime, regime_label,
    sigma_c, sigma_c_display, resolution_band, peak_count, gamma_O, rho_star,
    rho_star_source, window, falsifiable, tau_bridge, framework, citations,
    notes, blindness, paper_doi, kernel_version
    """

    def __init__(self, *, score, grade, icon, diagnosis, recommendation,
                 critical_x, ci_low, ci_high, kappa, p_value, safety_margin,
                 components, x, y, chi, kernel: KernelReading,
                 current_x=None, label=None, x_name=None, y_name=None,
                 settings: Optional[dict] = None,
                 tau_profile: Optional[dict] = None,
                 replicate_ci: Optional[dict] = None):
        # --- statistical layer ---
        self.score = int(score)
        self.grade = grade
        self.icon = icon
        self.diagnosis = diagnosis
        self.recommendation = recommendation
        self.critical_x = float(critical_x)
        self.ci = (float(ci_low), float(ci_high))
        self.kappa = float(kappa)
        self.p_value = float(p_value)
        self.safety_margin = float(safety_margin)
        self.components = components
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.chi = np.asarray(chi)
        self.current_x = current_x
        self.label = label or "System"
        self.x_name = x_name or "Parameter"
        self.y_name = y_name or "Observable"
        self.settings = settings or {}
        # --- kernel layer ---
        self.kernel = kernel
        self.tau_profile = tau_profile
        self.replicate_ci = replicate_ci
        self._sweep_cache: Optional[List[dict]] = None
        self._stability_cache: Optional[dict] = None

    # ------------------------------------------------------------------
    # Flattened kernel fields
    # ------------------------------------------------------------------
    @property
    def verdict(self) -> str:
        return self.kernel.verdict

    @property
    def verdict_reason(self) -> str:
        return self.kernel.reason

    @property
    def verdict_remediation(self) -> str:
        return self.kernel.remediation

    @property
    def verdict_plain(self) -> str:
        return VERDICT_PLAIN.get(self.verdict, "")

    @property
    def trusted(self) -> bool:
        return self.kernel.ok

    @property
    def regime(self) -> str:
        return self.kernel.regime

    @property
    def regime_label(self) -> str:
        return self.kernel.regime_label

    @property
    def sigma_c(self):
        return self.kernel.sigma_c

    @property
    def sigma_c_display(self) -> str:
        return self.kernel.sigma_c_display

    @property
    def resolution_band(self) -> Optional[dict]:
        return self.kernel.band

    @property
    def peak_count(self) -> int:
        return self.kernel.peak_count

    @property
    def gamma_O(self) -> Optional[float]:
        return self.kernel.gamma_O

    @property
    def rho_star(self) -> Optional[float]:
        return self.kernel.rho_star

    @property
    def rho_star_source(self) -> str:
        return self.kernel.rho_star_source

    @property
    def window(self) -> str:
        return self.kernel.window

    @property
    def falsifiable(self) -> bool:
        return self.kernel.falsifiable

    @property
    def tau_bridge(self) -> Optional[float]:
        return self.kernel.tau_bridge

    @property
    def framework(self) -> Optional[str]:
        return self.kernel.framework

    @property
    def citations(self) -> List[str]:
        """The theorem labels backing this result (raw labels, as the kernel
        emits them). ``kernel.citations`` has the rendered form + status."""
        return [c["label"] for c in self.kernel.citations]

    @property
    def notes(self) -> List[str]:
        return self.kernel.notes

    @property
    def blindness(self) -> dict:
        return self.kernel.blindness

    @property
    def paper_doi(self) -> str:
        return self.kernel.paper_doi

    @property
    def kernel_version(self) -> str:
        return self.kernel.kernel_version

    # ------------------------------------------------------------------
    # Convention sweep (lazy, cached)
    # ------------------------------------------------------------------
    def sweep(self, force: bool = False) -> List[dict]:
        """The verdict/regime/sigma_c across a grid of declared conventions
        (prominence x smoothing). Cached after the first call."""
        if self._sweep_cache is None or force:
            from fusepoint.kernel import convention_sweep
            s = self.settings
            self._sweep_cache = convention_sweep(
                self.x, self.y,
                method=s.get("method_used", s.get("method", "auto")),
                kernel_sigma=s.get("kernel_sigma", 0.6),
                dial=s.get("dial", "auto"),
                window=s.get("window", "bare"),
                max_resolved_peaks=s.get("max_resolved_peaks", 5),
            )
        return self._sweep_cache

    def stability(self, force: bool = False) -> dict:
        """The stability range derived from the convention sweep: in which part of
        the neighbourhood of declared conventions the reading is OK and sigma_c
        agrees within one grid cell. A coverage count over a fixed grid, with a
        tier (robust / conditional / fragile) and a caveat. Cached."""
        if getattr(self, "_stability_cache", None) is None or force:
            from fusepoint.kernel import stability_range
            self._stability_cache = stability_range(
                self.sweep(force), self.x,
                current={"verdict": self.verdict, "sigma_c": self.sigma_c})
        return self._stability_cache

    def sweep_table(self):
        """The convention sweep as a pandas DataFrame: rows = prominence r,
        columns = smoothing multiple, cells = 'verdict · regime/peaks · sigma_c'."""
        import pandas as pd
        rows = self.sweep()
        ks = self.settings.get("kernel_sigma", 0.6)
        df = pd.DataFrame(rows)
        df["cell"] = [
            f"{r['verdict']} · {r['regime']}/{r['peaks']}"
            + (f" · {r['sigma_c_display']}" if r["regime"] == "I" and r["sigma_c"] is not None else "")
            for r in rows
        ]
        df["smoothing"] = [f"smooth ×{m:g} (kernel_sigma={ks * m:g})" for m in df["smoothing_multiplier"]]
        piv = df.pivot(index="min_prominence_ratio", columns="smoothing", values="cell")
        piv.index.name = "prominence r"
        piv.columns.name = None
        return piv

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def __repr__(self):
        return (
            f"FuseResult(verdict='{self.verdict}', regime='{self.kernel.regime_roman}', "
            f"sigma_c={self.sigma_c_display}, score={self.score}, grade='{self.grade}', "
            f"critical_x={self.critical_x:.4g}, p={self.p_value:.4f})"
        )

    def headline(self) -> str:
        """One line: the verdict and the reading."""
        k = self.kernel
        if k.sigma_c is None:
            what = "no interior scale"
        elif isinstance(k.sigma_c, list):
            what = f"{k.peak_count} resolved peaks (regime II)"
        else:
            b = k.band
            what = (f"{self.x_name} = {k.sigma_c_display}"
                    + (f" +/- {b['band_abs']:.2g}" if b else ""))
        return f"{k.verdict} -- {what}"

    def summary(self) -> str:
        """Multi-line text summary (ASCII-safe). Verdict first."""
        k = self.kernel
        xn = self.x_name
        lines = [
            f"  VERDICT (sigma_c v{k.kernel_version}):  {k.verdict} -- {self.verdict_plain}",
            f"    {k.reason[:110]}" + ("..." if len(k.reason) > 110 else ""),
        ]
        if k.remediation:
            lines.append(f"    to identify, supply: {k.remediation[:100]}")
        lines.append("")
        lines.append(f"  Regime:           {k.regime_roman} ({k.regime_label}), "
                     f"{k.peak_count} peak(s) at prominence r={k.min_prominence_ratio:g}")
        if k.sigma_c is None:
            lines.append(f"  sigma_c:          _|_ (no interior maximum)")
        elif isinstance(k.sigma_c, list):
            vals = ", ".join(f"{v:.4g}" for v in k.sigma_c[:6])
            more = f" ... (+{len(k.sigma_c)-6})" if len(k.sigma_c) > 6 else ""
            lines.append(f"  sigma_c:          [{vals}{more}]  (vector-valued)")
        else:
            b = k.band
            if b:
                lo, hi = b["prominence_stable_range"]
                lines.append(f"  sigma_c:          {xn} = {b['sigma_c_display']} +/- {b['band_abs']:.2g}"
                             f"  (resolution band, NOT a CI; {b['significant_digits']} sig. digits)")
                lines.append(f"                    regime holds for prominence r in [{lo:.2g}, {hi:.2g}]; "
                             f"stable across the declared octave: {k.convention_stable}")
            else:
                lines.append(f"  sigma_c:          {xn} = {k.sigma_c:.4g}")
        if k.gamma_O is not None:
            lines.append(f"  gamma_O (SOC):    {k.gamma_O:.4g}" + ("  (LOW -- transition zone)" if k.gamma_O_low else ""))
        lines.append(f"  window / rho*:    {k.window} / {k.rho_star if k.rho_star is not None else '--'}"
                     f"  [{k.rho_star_source}{', falsifiable' if k.falsifiable else ''}]")
        if k.tau_abscissa is not None and k.tau_abscissa_verdict:
            lines.append(f"  tau_abscissa:     {k.tau_abscissa:.4g}  [{k.tau_abscissa_verdict['code']}]"
                         f"  window read: {k.window_readability['code'] if k.window_readability else '--'}")
        if self.tau_profile:
            tp = self.tau_profile
            t = tp.get("tau")
            lines.append(f"  tau (declared '{tp.get('declared_profile')}' profile): "
                         f"{t:.4g}" if t is not None else
                         f"  tau (declared '{tp.get('declared_profile')}' profile): refused [{tp.get('code')}]")
        stb = self.stability()
        lines.append(f"  Stability range:  {stb['text']}")
        lines.append(f"                    ({stb['meaning']})")
        lines.append("")
        lines.append(f"  Stability Score:  {self.score} / 100  [{self.grade}]"
                     + ("" if self.trusted else "   (statistical layer only -- verdict is not OK)"))
        lines.append(f"  Tipping point:    {xn} = {self.critical_x:.4g}  "
                     f"(bootstrap 95% CI: {self.ci[0]:.4g} - {self.ci[1]:.4g}, approximate)")
        lines.append(f"  Peak sharpness:   k = {self.kappa:.2f}")
        lines.append(f"  Significance:     p = {self.p_value:.4f}  "
                     f"({'significant' if self.p_value < 0.05 else 'not significant'})")
        lines.append(f"  Safety margin:    {self.safety_margin * 100:.0f}%")
        lines.append("")
        lines.append(f"  {self.diagnosis}")
        if k.citations:
            lines.append("")
            lines.append("  Backed by: " + "; ".join(c["rendered"] for c in k.citations[:4])
                         + (f" (+{len(k.citations)-4} more)" if len(k.citations) > 4 else ""))
        lines.append(f"  Paper: doi:{k.paper_doi}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def to_dict(self, include_data: bool = False, include_sweep: bool = False) -> dict:
        d = {
            "schema_version": 2,
            "fusepoint_version": _version(),
            "label": self.label,
            "x_name": self.x_name,
            "y_name": self.y_name,
            "settings": self.settings,
            "headline": self.headline(),
            "kernel": self.kernel.to_dict(),
            "statistical": {
                "score": self.score,
                "grade": self.grade,
                "trusted": self.trusted,
                "critical_x": self.critical_x,
                "ci_low": self.ci[0],
                "ci_high": self.ci[1],
                "ci_note": "bootstrap percentile CI over resampled (x, y) pairs; approximate",
                "kappa": self.kappa,
                "p_value": self.p_value,
                "safety_margin": self.safety_margin,
                "current_x": self.current_x,
                "components": self.components,
                "diagnosis": self.diagnosis,
                "recommendation": self.recommendation,
            },
            "tau_profile": self.tau_profile,
            "replicate_ci": self.replicate_ci,
        }
        d["stability_range"] = self.stability()
        if include_sweep:
            d["convention_sweep"] = self.sweep()
        if include_data:
            d["data"] = {"x": self.x.tolist(), "y": self.y.tolist(), "chi": self.chi.tolist()}
        return _jsonable(d)

    def to_json(self, path: Optional[str] = None, **kw) -> str:
        s = json.dumps(self.to_dict(**kw), indent=2)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(s)
        return s

    def to_markdown(self) -> str:
        """The report sheet as Markdown (tables), for notebooks / issues / docs."""
        from fusepoint.report import markdown_report
        return markdown_report(self)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    def show(self, **kwargs):
        """Display the FUSE card interactively."""
        from fusepoint.card import render_card
        fig = render_card(self, **kwargs)
        import matplotlib.pyplot as plt
        plt.show()
        return fig

    def save(self, path: str = "fuse_card.png", dpi: int = 200, **kwargs) -> str:
        """Save the FUSE card as PNG."""
        from fusepoint.card import render_card
        import matplotlib.pyplot as plt
        fig = render_card(self, **kwargs)
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return path

    def sheet(self, **kwargs):
        """The report sheet (tables: reading, statistics, convention sweep,
        blindness map, theorem backing) as a matplotlib Figure."""
        from fusepoint.card import render_sheet
        return render_sheet(self, **kwargs)

    def save_sheet(self, path: str = "fuse_sheet.png", dpi: int = 200, **kwargs) -> str:
        from fusepoint.card import render_sheet
        import matplotlib.pyplot as plt
        fig = render_sheet(self, **kwargs)
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return path


def _version() -> str:
    try:
        from fusepoint import __version__
        return __version__
    except Exception:  # pragma: no cover
        return "unknown"


# Backwards-compatible name from the 1.x line.
StabilityResult = FuseResult

__all__ = ["FuseResult", "StabilityResult"]
