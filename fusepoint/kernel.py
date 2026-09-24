"""
Kernel bridge — FUSE's binding to the sigma_c v6 disciplined-reader kernel.

FUSE computes its own susceptibility on the user's (usually linear) dial and
hands that profile to the kernel as a precomputed ``chi`` (the kernel's documented
"domain-specific normalisation" path). The kernel then does what FUSE does not:
it counts the resolved peaks under a DECLARED prominence convention, checks that
the count is stable across an octave of that convention, computes the resolution
band (the ruler step, not a CI), the gamma_O stability indicator, the blindness
map, and returns a 4-code verdict on whether the reading may be trusted.

Two things this module handles that a naive call would get wrong:

1. **The dial must be strictly positive** for the kernel's log-domain operations
   (sub-grid refinement in log sigma, the numerical-noise floor). FUSE data often
   start at 0 or run negative (temperature in C, a centred parameter). The kernel's
   own advice is to shift the axis; we do exactly that, with the shift chosen so
   the shifted grid spans at most one octave (sigma in [range, 2*range]) — this
   keeps the log-refinement close to linear and gamma_O's sigma^2 normalisation
   stable. The shift is recorded on the reading and every location is mapped
   back into the user's units before it is reported. A shifted dial has no
   meaningful tau_bridge (sigma_c / rho_star depends on the origin), so that
   field is withheld and a note says why.

2. **Citations are rendered short** (``Def 2.2 (def:sigmac) [GAP-KNOWN]``) with
   the proof status carried, never dropped: the register's status is the honesty
   layer of the kernel and must survive into a card.

Nothing here re-derives a kernel value. Every number on a KernelReading is the
kernel's number, mapped back to the user's dial units where it is a location.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import sigma_c
from sigma_c import __paper_doi__ as PAPER_DOI, __version__ as KERNEL_VERSION

# The kernel's (declared, non-theorem) low-gamma_O convention, mirrored here so
# the card can colour the flag the same way summary() does.
GAMMA_O_LOW: float = 0.1

VERDICT_CODES = ("OK", "NOT_RESOLVABLE", "NOT_APPLICABLE", "NOT_IDENTIFIED")

REGIME_LABEL = {
    "I_geom": "single mode",
    "II_geom": "multi-mode",
    "III_geom": "no interior scale",
}

VERDICT_PLAIN = {
    "OK": "the reading stands under the declared conventions",
    "NOT_RESOLVABLE": "the data cannot resolve a scale under these conventions",
    "NOT_APPLICABLE": "a precondition of the method is violated for this input",
    "NOT_IDENTIFIED": "an input is missing; the verdict names what to bring",
}


# ---------------------------------------------------------------------------
# Dial handling
# ---------------------------------------------------------------------------

def dial_shift_for(x: np.ndarray) -> float:
    """The constant added to the user's dial before it goes to the kernel.

    0.0 when the dial is already strictly positive. Otherwise the shift puts the
    smallest value at ``range(x)``, so the kernel sees sigma in [range, 2*range]:
    strictly positive and spanning one octave, the mildest log-geometry a linear
    grid can be given.
    """
    x = np.asarray(x, dtype=float)
    xmin = float(np.min(x))
    if xmin > 0:
        return 0.0
    rng = float(np.max(x) - xmin)
    if rng <= 0:
        raise ValueError("The dial has no range (all x equal); nothing to read.")
    return -xmin + rng


def _unshift(v: Any, shift: float) -> Any:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [None if s is None or not np.isfinite(s) else float(s) - shift for s in v]
    return float(v) - shift


# ---------------------------------------------------------------------------
# Short citation rendering (label -> "Def 2.2 (def:sigmac) [status]")
# ---------------------------------------------------------------------------

_KIND = {"thm": "Thm", "prop": "Prop", "def": "Def", "lem": "Lem", "cor": "Cor",
         "rem": "Rem", "obs": "Obs", "sec": "Sec.", "app": "App"}


def cite_short(label: str) -> Tuple[str, str, str]:
    """(rendered, status, short_reason) for a THEOREM_MAP label.

    The status is the register's proof status; ``PROVED`` renders nothing extra,
    every other status (including the default NO-REGISTER-ENTRY) is carried so a
    card never quietly anchors on an unexamined or archived label.
    """
    try:
        from sigma_c.theorem_map import _parse_proof_status, _parse_theorem_map
        number = _parse_theorem_map().get(label)
        entry = _parse_proof_status().get(label)
    except Exception:  # pragma: no cover - defensive: the kernel's private helpers moved
        number, entry = None, None
    kind = _KIND.get(label.split(":")[0], "")
    base = f"{kind} {number} ({label})".strip() if number else label
    if entry is None:
        status, reason = "NO-REGISTER-ENTRY", "not in the proof-status register"
    else:
        status, reason = entry[0], entry[1]
    rendered = base if status == "PROVED" else f"{base} [{status}]"
    return rendered, status, reason


# ---------------------------------------------------------------------------
# The reading
# ---------------------------------------------------------------------------

@dataclass
class KernelReading:
    """Everything FUSE surfaces from one kernel call, in the user's dial units.

    ``result`` is the untouched ``sigma_c.Result`` for anyone who wants the full
    object (``result.summary()``, ``result.to_dict()``, ``result.card()``).
    """
    result: Any                                  # sigma_c.Result
    dial_shift: float

    # 4-code verdict on sigma_c
    verdict: str
    reason: str
    remediation: str

    # regime (peak-count operation under the declared prominence convention)
    regime: str                                  # I_geom / II_geom / III_geom
    peak_count: int
    max_resolved_peaks: int
    min_prominence_ratio: float
    operational_floor: bool
    degenerate_observable: bool
    at_grid_boundary: bool

    # the reading (user units)
    sigma_c: Union[float, List[float], None]
    band: Optional[dict]                         # resolution band, user units
    convention_stable: Optional[bool]

    # diagnostics
    gamma_O: Optional[float]
    rho_star: Optional[float]
    rho_star_source: str
    window: str
    falsifiable: bool
    tau_bridge: Optional[float]                  # withheld (None) on a shifted dial
    framework: Optional[str]

    # certified tau route (only when an operator / spectrum was supplied)
    tau_abscissa: Optional[float] = None
    tau_abscissa_verdict: Optional[dict] = None
    window_readability: Optional[dict] = None
    rate_error_bound: Optional[float] = None
    selfadjoint: Optional[str] = None
    spectral_gap: Optional[float] = None

    citations: List[dict] = field(default_factory=list)   # {label, rendered, status, reason}
    notes: List[str] = field(default_factory=list)
    blindness: dict = field(default_factory=dict)
    blindness_text: str = ""

    kernel_version: str = KERNEL_VERSION
    paper_doi: str = PAPER_DOI

    # ------------------------------------------------------------------
    @property
    def ok(self) -> bool:
        return self.verdict == "OK"

    @property
    def regime_label(self) -> str:
        if self.operational_floor:
            return "operational floor"
        return REGIME_LABEL.get(self.regime, self.regime)

    @property
    def regime_roman(self) -> str:
        return {"I_geom": "I", "II_geom": "II", "III_geom": "III"}.get(self.regime, "?")

    @property
    def gamma_O_low(self) -> bool:
        return self.gamma_O is not None and self.gamma_O < GAMMA_O_LOW

    @property
    def sigma_c_display(self) -> str:
        """The location with only the digits the resolution band supports."""
        if self.sigma_c is None:
            return "⊥"
        if isinstance(self.sigma_c, list):
            return f"{len(self.sigma_c)} peaks"
        if self.band is not None:
            return self.band["sigma_c_display"]
        return f"{self.sigma_c:.4g}"

    def to_dict(self) -> dict:
        return {
            "kernel_version": self.kernel_version,
            "paper_doi": self.paper_doi,
            "dial_shift": self.dial_shift,
            "verdict": self.verdict,
            "reason": self.reason,
            "remediation": self.remediation,
            "regime": self.regime,
            "regime_label": self.regime_label,
            "peak_count": self.peak_count,
            "max_resolved_peaks": self.max_resolved_peaks,
            "min_prominence_ratio": self.min_prominence_ratio,
            "operational_floor": self.operational_floor,
            "degenerate_observable": self.degenerate_observable,
            "at_grid_boundary": self.at_grid_boundary,
            "sigma_c": self.sigma_c,
            "sigma_c_display": self.sigma_c_display,
            "resolution_band": self.band,
            "convention_stable": self.convention_stable,
            "gamma_O": self.gamma_O,
            "gamma_O_low": self.gamma_O_low,
            "rho_star": self.rho_star,
            "rho_star_source": self.rho_star_source,
            "window": self.window,
            "falsifiable": self.falsifiable,
            "tau_bridge": self.tau_bridge,
            "framework": self.framework,
            "tau_abscissa": self.tau_abscissa,
            "tau_abscissa_verdict": self.tau_abscissa_verdict,
            "window_readability": self.window_readability,
            "rate_error_bound": self.rate_error_bound,
            "selfadjoint": self.selfadjoint,
            "spectral_gap": self.spectral_gap,
            "citations": list(self.citations),
            "notes": list(self.notes),
            "blindness": self.blindness,
        }


# ---------------------------------------------------------------------------
# The one call
# ---------------------------------------------------------------------------

def read_kernel(
    x: np.ndarray,
    y: np.ndarray,
    chi: np.ndarray,
    *,
    window: Union[str, Any] = "bare",
    min_prominence_ratio: float = 0.10,
    max_resolved_peaks: int = 5,
    eta_O: float = 0.0,
    framework: Optional[Any] = None,
    preprocessing_scale_equivariant: Optional[bool] = True,
    label: str = "",
    x_name: str = "x",
    y_name: str = "y",
    # certified tau route (advanced; passed through untouched)
    operator=None,
    spectrum=None,
    T_star: Optional[float] = None,
    sigma_axis: Optional[str] = None,
    T_obs: Optional[float] = None,
    inner_product="euclidean",
    gamma_A: Optional[float] = None,
    spectrum_provenance: str = "exact",
) -> KernelReading:
    """Run the sigma_c kernel on FUSE's susceptibility profile and read it back.

    ``x`` must be sorted ascending and deduplicated (FUSE's analyze() guarantees
    this). ``chi`` is FUSE's |dO/dx| on that grid. The dial is shifted if needed
    (see ``dial_shift_for``), and every location is mapped back to ``x`` units.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    chi = np.asarray(chi, dtype=float)
    shift = dial_shift_for(x)
    sigma = x + shift

    fw = framework
    if isinstance(fw, str):
        fw = sigma_c.Framework(fw)

    res = sigma_c.analyze(
        sigma, y, chi=chi,
        window=window,
        framework=fw,
        min_prominence_ratio=min_prominence_ratio,
        max_resolved_peaks=max_resolved_peaks,
        eta_O=eta_O,
        preprocessing_scale_equivariant=preprocessing_scale_equivariant,
        label=label,
        operator=operator, spectrum=spectrum, T_star=T_star,
        sigma_axis=sigma_axis, T_obs=T_obs, inner_product=inner_product,
        gamma_A=gamma_A, spectrum_provenance=spectrum_provenance,
    )
    # The kernel's own card should carry the user's names too.
    res.x_name = x_name
    res.y_name = f"|d{y_name}/d{x_name}|"

    v = res.sigma_c_status
    rg = res.regime

    # --- locations back into user units ------------------------------------
    sc = _unshift(res.sigma_c, shift)
    if isinstance(sc, list):
        sc = [s for s in sc if s is not None]
    band = res.resolution_band()
    if band is not None:
        band = dict(band)
        band["sigma_c"] = band["sigma_c"] - shift
        band["band_lo"] = band["band_lo"] - shift
        band["band_hi"] = band["band_hi"] - shift
        from sigma_c.core.resolution import digits_for_band
        sig, disp, rounded = digits_for_band(band["sigma_c"], band["band_abs"])
        band["significant_digits"] = sig
        band["sigma_c_display"] = disp
        band["sigma_c_rounded"] = rounded
        band["dial_shift"] = shift

    notes = list(res.notes)
    tau_bridge = res.tau_bridge
    if shift != 0.0:
        notes.append(
            f"The dial was shifted by {shift:+.6g} before the kernel call (the dial "
            f"contains non-positive values; the kernel's log-domain operations need "
            f"sigma > 0). All locations above are reported in the original units. "
            f"tau_bridge = sigma_c/rho_star is withheld: on a shifted dial it depends "
            f"on the origin and means nothing."
        )
        tau_bridge = None

    # --- certified tau route (present only when a spectrum/operator went in) --
    tau_abs = res.tau_abscissa
    tau_abs_v = res.tau_abscissa_status.as_dict() if res.spectrum_supplied else None
    win_v = res.window_readability_status.as_dict() if res.spectrum_supplied else None

    cites = []
    for lab in res.citations:
        rendered, status, reason = cite_short(lab)
        cites.append({"label": lab, "rendered": rendered, "status": status, "reason": reason})

    bm = res.blindness()

    return KernelReading(
        result=res,
        dial_shift=shift,
        verdict=v.code.value,
        reason=v.reason,
        remediation=v.remediation or "",
        regime=rg.geometric,
        peak_count=int(rg.resolved_peak_count),
        max_resolved_peaks=int(rg.max_resolved_peaks),
        min_prominence_ratio=float(rg.min_prominence_ratio),
        operational_floor=bool(rg.operational_floor_triggered),
        degenerate_observable=bool(rg.degenerate_O),
        at_grid_boundary=bool(res.sigma_c_at_grid_boundary),
        sigma_c=sc,
        band=band,
        convention_stable=res.convention_window_stable(),
        gamma_O=res.gamma_O,
        rho_star=res.rho_star,
        rho_star_source=res.rho_star_source,
        window=res.window or "bare",
        falsifiable=bool(res.falsifiable),
        tau_bridge=tau_bridge,
        framework=(res.framework.value if res.framework is not None else None),
        tau_abscissa=tau_abs,
        tau_abscissa_verdict=tau_abs_v,
        window_readability=win_v,
        rate_error_bound=res.rate_error_bound,
        selfadjoint=res.selfadjoint,
        spectral_gap=res.spectral_gap,
        citations=cites,
        notes=notes,
        blindness=bm.as_dict(),
        blindness_text=bm.summary(ascii_only=True),
    )


# ---------------------------------------------------------------------------
# Convention sweep — the verdict as a function, not a scalar
# ---------------------------------------------------------------------------

DEFAULT_SWEEP_PROMINENCE: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)
DEFAULT_SWEEP_SMOOTHING: Tuple[float, ...] = (1.0, 2.0, 4.0)


def convention_sweep(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "auto",
    kernel_sigma: float = 0.6,
    dial: str = "auto",
    window: Union[str, Any] = "bare",
    max_resolved_peaks: int = 5,
    prominence: Sequence[float] = DEFAULT_SWEEP_PROMINENCE,
    smoothing: Sequence[float] = DEFAULT_SWEEP_SMOOTHING,
) -> List[dict]:
    """Re-read the same curve under a grid of declared conventions.

    Rows: one per (min_prominence_ratio, smoothing multiplier). Each row carries
    the regime, the resolved peak count, the verdict and sigma_c. This is the
    honest answer to "would a slightly different convention change the story?"
    — the kernel checks one octave of prominence for the OK gate; the sweep shows
    the whole neighbourhood, including FUSE's own smoothing decision.
    """
    from fusepoint.engine import compute_susceptibility, detect_dial, resolve_method
    dial_used = detect_dial(x) if dial == "auto" else dial
    method_used = resolve_method(x, y, method)
    rows: List[dict] = []
    for m in smoothing:
        ks = float(kernel_sigma) * float(m)
        chi = compute_susceptibility(x, y, method=method_used, kernel_sigma=ks, dial=dial_used)
        for r in prominence:
            try:
                kr = read_kernel(x, y, chi, window=window,
                                 min_prominence_ratio=float(r),
                                 max_resolved_peaks=max_resolved_peaks)
                rows.append({
                    "min_prominence_ratio": float(r),
                    "smoothing_multiplier": float(m),
                    "kernel_sigma": ks,
                    "regime": kr.regime_roman,
                    "peaks": kr.peak_count,
                    "verdict": kr.verdict,
                    "sigma_c": kr.sigma_c,
                    "sigma_c_display": kr.sigma_c_display,
                })
            except Exception as exc:  # a refused input is a row, not a crash
                rows.append({
                    "min_prominence_ratio": float(r),
                    "smoothing_multiplier": float(m),
                    "kernel_sigma": ks,
                    "regime": "?", "peaks": None, "verdict": "ERROR",
                    "sigma_c": None, "sigma_c_display": str(exc)[:40],
                })
    return rows


# ---------------------------------------------------------------------------
# Close peaks — a broad top counted twice
# ---------------------------------------------------------------------------

CLOSE_PEAK_CELLS: int = 3   # declared convention: peaks within this many grid cells are "one top"


def close_peak_groups(sigma_c, x, cells: int = CLOSE_PEAK_CELLS) -> List[List[float]]:
    """Groups of resolved peaks that lie within `cells` local grid cells of each
    other. The kernel counts strict local maxima; on a noisy broad top two maxima a
    couple of samples apart are counted as two scales. FUSE does not merge them
    (the kernel's list stands) but says so, because "treat each as its own
    threshold" would be the wrong advice for one broad top."""
    if not isinstance(sigma_c, list) or len(sigma_c) < 2:
        return []
    x = np.asarray(x, dtype=float)
    dx = np.diff(x) if x.size >= 2 else np.array([0.0])
    vals = sorted(float(v) for v in sigma_c)
    groups: List[List[float]] = [[vals[0]]]
    for v in vals[1:]:
        prev = groups[-1][-1]
        i = int(np.argmin(np.abs(x - prev)))
        cell = float(dx[min(max(i - 1, 0), dx.size - 1)]) if dx.size else 0.0
        if cell > 0 and (v - prev) <= cells * cell:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [g for g in groups if len(g) > 1]


# ---------------------------------------------------------------------------
# Stability range — where in the neighbourhood of declared conventions does the
# reading hold? A COVERAGE COUNT over a fixed grid, not a probability.
# ---------------------------------------------------------------------------

STABILITY_TIERS = {
    "robust": "the reading holds across most of the neighbourhood of declared conventions",
    "conditional": "the reading holds only inside a part of the neighbourhood; report the range with the number",
    "fragile": "no reading holds across the neighbourhood; do not quote a scale from this sweep",
}

STABILITY_CAVEAT = (
    "How to read this: the sweep re-reads the same curve on a fixed grid of declared conventions "
    "(prominence x smoothing). 'n of N cells' is a coverage count over that grid, not a probability "
    "and not a confidence interval; it says nothing about sampling noise (that is the bootstrap "
    "CI) and nothing about conventions outside the grid. A conventions setting chosen because it "
    "produced OK must be reported together with the range in which the story holds."
)


def _agree(a, b, tol):
    if a is None or b is None:
        return False
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False
        return all(abs(float(u) - float(v)) <= tol for u, v in zip(sorted(a), sorted(b)))
    return abs(float(a) - float(b)) <= tol


def stability_range(rows: Sequence[dict], x: np.ndarray, current: Optional[dict] = None) -> dict:
    """Derive the stability range from convention_sweep() rows.

    Agreement tolerance: one local grid cell of the dial (twice the resolution
    band). Cells are clustered by agreement of their sigma_c (scalar or vector);
    the largest OK cluster is the candidate reading. Tiers:
      robust      - >= 2/3 of all cells are OK and agree
      conditional - a cluster of >= 3 agreeing OK cells, but less than 2/3
      fragile     - fewer than 3 agreeing OK cells
    """
    x = np.asarray(x, dtype=float)
    n_total = len(rows)
    ok = [r for r in rows if r.get("verdict") == "OK" and r.get("sigma_c") is not None]
    dx = np.diff(x) if x.size >= 2 else np.array([0.0])

    def tol_at(v):
        ref = float(np.median(v)) if isinstance(v, list) else float(v)
        i = int(np.argmin(np.abs(x - ref)))
        return float(dx[min(max(i - 1, 0), dx.size - 1)]) if dx.size else 0.0

    clusters: List[List[dict]] = []
    for r in ok:
        placed = False
        for c in clusters:
            if _agree(c[0]["sigma_c"], r["sigma_c"], tol_at(c[0]["sigma_c"])):
                c.append(r)
                placed = True
                break
        if not placed:
            clusters.append([r])
    best = max(clusters, key=len) if clusters else []
    n_agree = len(best)
    if n_total and n_agree >= max(3, int(np.ceil(2 * n_total / 3))):
        tier = "robust"
    elif n_agree >= 3:
        tier = "conditional"
    else:
        tier = "fragile"

    out = {
        "tier": tier,
        "meaning": STABILITY_TIERS[tier],
        "n_total": n_total,
        "n_ok": len(ok),
        "n_agree": n_agree,
        "sigma_c": None,
        "spread": None,
        "kernel_sigma_range": None,
        "prominence_range": None,
        "current_in_range": None,
        "caveat": STABILITY_CAVEAT,
    }
    if best:
        vals = [r["sigma_c"] for r in best]
        if isinstance(vals[0], list):
            arr = np.array([sorted(v) for v in vals], dtype=float)
            out["sigma_c"] = [float(v) for v in np.median(arr, axis=0)]
            out["spread"] = float(np.max(np.ptp(arr, axis=0)))
        else:
            arr = np.array(vals, dtype=float)
            out["sigma_c"] = float(np.median(arr))
            out["spread"] = float(np.ptp(arr))
        ks = sorted({r["kernel_sigma"] for r in best})
        pr = sorted({r["min_prominence_ratio"] for r in best})
        out["kernel_sigma_range"] = (float(ks[0]), float(ks[-1]))
        out["prominence_range"] = (float(pr[0]), float(pr[-1]))
        if current is not None:
            cur_ok = current.get("verdict") == "OK" and _agree(
                best[0]["sigma_c"], current.get("sigma_c"), tol_at(best[0]["sigma_c"]))
            out["current_in_range"] = bool(cur_ok)
    out["text"] = stability_text(out)
    return out


def stability_text(st: dict) -> str:
    """One sentence for the card."""
    n, N = st["n_agree"], st["n_total"]
    if st["sigma_c"] is None:
        if st["n_ok"] == 0:
            return f"{st['tier'].upper()}: no OK reading in {N} sweep cells"
        return f"{st['tier'].upper()}: {st['n_ok']} OK cell(s) of {N}, but they do not agree on sigma_c"
    sc = st["sigma_c"]
    loc = "[" + ", ".join(f"{v:.4g}" for v in sc) + "]" if isinstance(sc, list) else f"{sc:.4g}"
    ks = st["kernel_sigma_range"]
    pr = st["prominence_range"]
    if ks[0] != ks[1] or pr[0] != pr[1]:
        where = f"kernel_sigma {ks[0]:g} to {ks[1]:g}, prominence r {pr[0]:g} to {pr[1]:g}"
    else:
        where = f"only at kernel_sigma {ks[0]:g}, r {pr[0]:g}"
    cur = ""
    if st["current_in_range"] is True:
        cur = "; the declared setting lies inside this range"
    elif st["current_in_range"] is False:
        cur = "; the declared setting lies OUTSIDE this range"
    return (f"{st['tier'].upper()}: OK with sigma_c {loc} (spread {st['spread']:.2g}) in {n} of {N} cells "
            f"-- {where}{cur}")


# ---------------------------------------------------------------------------
# Optional kernel routes FUSE exposes as-is
# ---------------------------------------------------------------------------

def profile_tau(x: np.ndarray, y: np.ndarray, *, profile: str = "exponential",
                window: Union[str, Any] = "bare", max_residual: float = 0.10,
                min_prominence_ratio: float = 0.10) -> dict:
    """tau conditional on a DECLARED single-mode profile (kernel tau_from_profile).

    The kernel computes its own chi_O = |sigma dO/dsigma| here (the template is
    defined on a positive log dial), so the dial must be strictly positive; a
    shifted dial would change the template fit and is refused with a clear
    message rather than silently shifted.
    """
    x = np.asarray(x, dtype=float)
    if np.min(x) <= 0:
        return {
            "quantity": "tau_profile_conditional",
            "code": "NOT_APPLICABLE",
            "tau": None, "sigma_c": None, "declared_profile": profile,
            "relative_residual": None, "max_residual": max_residual,
            "certified": False,
            "reason": ("the declared-profile tau needs a strictly positive dial "
                       "(the single-mode template lives on a log dial); this dial "
                       "contains values <= 0."),
        }
    pr = sigma_c.tau_from_profile(x, y, profile=profile, window=window,
                                  max_residual=max_residual,
                                  min_prominence_ratio=min_prominence_ratio)
    return pr.to_dict()


def replicate_ci(x: np.ndarray, replicates: np.ndarray, *, window="bare",
                 n_boot: int = 1000, ci: float = 0.95,
                 min_prominence_ratio: float = 0.10, seed: Optional[int] = 0) -> dict:
    """A statistical CI on sigma_c from REPLICATE curves (kernel bootstrap_sigma_c).

    Runs on the kernel's own chi_O (positive dial required, as for profile_tau).
    """
    x = np.asarray(x, dtype=float)
    reps = np.asarray(replicates, dtype=float)
    if np.min(x) <= 0:
        return {"quantity": "sigma_c", "sigma_c": None, "ci_lo": None, "ci_hi": None,
                "is_confidence_interval": True, "approximate": True,
                "n_replicates": int(reps.shape[0]) if reps.ndim == 2 else 0,
                "note": ("the replicate bootstrap runs on the kernel's log-dial "
                         "chi_O and needs a strictly positive dial; this dial "
                         "contains values <= 0.")}
    return sigma_c.bootstrap_sigma_c(x, reps, window=window, n_boot=n_boot, ci=ci,
                                     min_prominence_ratio=min_prominence_ratio,
                                     seed=seed)


def two_probe(reading_a: KernelReading, reading_b: KernelReading, *,
              delta_threshold: float = 0.20) -> dict:
    """The kernel's non-circular two-probe test on two readings of the SAME
    system through two observables. Returns the TwoProbeResult as a dict with its
    own 4-code verdict."""
    tp = sigma_c.two_probe_test(reading_a.result, reading_b.result,
                                delta_threshold=delta_threshold)
    v = tp.tau_status
    return {
        "passed": bool(tp.passed),
        "delta": float(tp.delta),
        "delta_threshold": float(tp.delta_threshold),
        "cause": tp.cause,
        "tau_1": tp.tau_1,
        "tau_2": tp.tau_2,
        "both_analytic": bool(tp.both_analytic),
        "verdict": v.code.value,
        "reason": v.reason,
        "remediation": v.remediation or "",
        "summary": tp.summary(),
    }


__all__ = [
    "KernelReading", "read_kernel", "convention_sweep", "stability_range", "stability_text",
    "close_peak_groups", "CLOSE_PEAK_CELLS",
    "STABILITY_TIERS", "STABILITY_CAVEAT", "profile_tau",
    "replicate_ci", "two_probe", "cite_short", "dial_shift_for",
    "KERNEL_VERSION", "PAPER_DOI", "VERDICT_CODES", "VERDICT_PLAIN", "REGIME_LABEL",
]
