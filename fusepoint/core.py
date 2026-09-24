"""
Core API — the functions most users need.

    from fusepoint import analyze, scan, compare, sweep
    r = analyze(x, y)                         # arrays
    r = analyze(df, x="load", y="latency")    # DataFrame
    results = scan("data.csv")                # every numeric column
    delta = compare(x, y_before, x, y_after)

Every analyze() call runs the sigma_c v6 kernel on FUSE's susceptibility
profile: the result carries the kernel's 4-code verdict, regime, resolution
band and blindness map next to FUSE's statistical layer. There is no
"shallow" mode any more — a number without its verdict is not a reading.
"""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np

from fusepoint.engine import (
    _deduplicate,
    bootstrap_critical_point,
    compute_kappa,
    compute_safety_margin,
    compute_stability_score,
    compute_susceptibility,
    detect_dial,
    find_critical_point,
    generate_diagnosis,
    permutation_test,
    resolve_method,
)
from fusepoint.kernel import read_kernel
from fusepoint.parsers import detect_x_column, parse_json
from fusepoint.result import FuseResult


def _col_to_label(col_name):
    """Turn a column name like 'response_time_ms' into 'Response Time Ms'."""
    return str(col_name).replace("_", " ").replace("-", " ").title()


def _load_table(data):
    """String (JSON text or file path) / dict / list -> DataFrame; passthrough otherwise."""
    if isinstance(data, str):
        import json as _json
        try:
            parsed = _json.loads(data)
        except (_json.JSONDecodeError, ValueError):
            import os
            if os.path.isfile(data):
                ext = os.path.splitext(data)[1].lower()
                import pandas as pd
                if ext == ".json":
                    with open(data, encoding="utf-8") as f:
                        raw = _json.load(f)
                    return parse_json(raw)
                if ext in (".csv", ".tsv", ".txt"):
                    sep = "\t" if ext == ".tsv" else ","
                    return pd.read_csv(data, sep=sep)
                if ext in (".xls", ".xlsx"):
                    return pd.read_excel(data)
                if ext == ".parquet":
                    return pd.read_parquet(data)
                raise ValueError(f"Unsupported file type: {ext}")
            raise ValueError(
                "String input must be valid JSON or a path to a "
                "CSV/TSV/JSON/Excel/Parquet file"
            )
        return parse_json(parsed)
    if isinstance(data, (dict, list)):
        return parse_json(data)
    return data


def _resolve_xy(data, y, x, x_name, y_name):
    """Return (x_arr, y_arr, x_name, y_name) from array or DataFrame input."""
    data = _load_table(data)
    is_df = hasattr(data, "columns") and hasattr(data, "__getitem__")
    if is_df:
        df = data
        if isinstance(y, str) and isinstance(x, str):
            x_col, y_col = x, y
        elif isinstance(y, str) and x is None:
            y_col = y
            x_col = [c for c in df.columns if c != y_col][0]
        elif y is None and x is None:
            cols = list(df.columns)
            if len(cols) < 2:
                raise ValueError("DataFrame must have at least 2 columns")
            x_col, y_col = cols[0], cols[1]
        else:
            raise ValueError(
                "For DataFrame input, use: analyze(df, x='col', y='col') "
                "or analyze(df) to use the first two columns"
            )
        x_arr = np.asarray(df[x_col], dtype=np.float64).ravel()
        y_arr = np.asarray(df[y_col], dtype=np.float64).ravel()
        x_name = x_name or _col_to_label(x_col)
        y_name = y_name or _col_to_label(y_col)
    else:
        x_arr = np.asarray(data, dtype=np.float64).ravel()
        if y is None:
            raise ValueError("y is required when x is an array")
        y_arr = np.asarray(y, dtype=np.float64).ravel()

    if len(x_arr) != len(y_arr):
        raise ValueError(f"x and y must have the same length, got {len(x_arr)} and {len(y_arr)}")
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.sum() < len(x_arr):
        x_arr, y_arr = x_arr[mask], y_arr[mask]
    if len(x_arr) < 5:
        raise ValueError(f"Need at least 5 finite data points, got {len(x_arr)}")
    order = np.argsort(x_arr)
    x_arr, y_arr = _deduplicate(x_arr[order], y_arr[order])
    if len(x_arr) < 5:
        raise ValueError(f"Need at least 5 unique x-values, got {len(x_arr)}")
    return x_arr, y_arr, x_name, y_name


def analyze(data, y=None, *, x=None, current_x=None, label=None,
            x_name=None, y_name=None,
            n_boot=1000, n_perm=2000, kernel_sigma=None, method="auto", dial="auto",
            window="bare", min_prominence_ratio=0.10, max_resolved_peaks=5,
            eta_O=0.0, framework=None, preprocessing_scale_equivariant=True,
            profile=None, replicates=None,
            operator=None, spectrum=None, T_star=None, sigma_axis=None,
            T_obs=None, inner_product="euclidean", gamma_A=None,
            spectrum_provenance="exact",
            deep=None) -> FuseResult:
    """Analyze a (dial, observable) curve. Returns a FuseResult.

    Parameters
    ----------
    data : array-like, DataFrame, dict, JSON string or file path
        The x-values (with ``y`` given), or a table.
    y : array-like or str
        The observable, or a column name when ``data`` is a table.
    x : str, optional
        Column name for the dial when ``data`` is a table.
    current_x : float, optional
        Your current operating point (for the safety margin).
    label, x_name, y_name : str, optional
        Names for the card. Auto-detected from column names.

    Statistical layer
    -----------------
    n_boot : int
        Bootstrap resamples for the tipping-point CI (default 1000).
    n_perm : int
        Permutations for the significance test (default 2000).
    kernel_sigma : float or None
        Smoothing width in samples for the susceptibility. None (default) is
        adaptive: 0.6 at 100 samples, scaling with sqrt(n / 100), so ten thousand
        points are not read with a 0.6-sample kernel. The resolved value is
        recorded in ``result.settings["kernel_sigma"]`` and swept in
        ``result.sweep()``. Pass a number to declare it yourself.
    method : {"auto", "gaussian", "savgol"}
        Derivative method ("auto" picks by size and noise; the choice is recorded).
    dial : {"auto", "linear", "log"}
        The susceptibility convention. "linear": chi = |dy/dx| (FUSE's reading of
        a linear parameter). "log": chi = |x dy/dx|, the kernel's native definition
        (positive dial). "auto" picks "log" when the grid is geometric, else
        "linear"; the choice is recorded in ``result.settings``.

    Kernel layer (sigma_c v6)
    -------------------------
    window : str or sigma_c.Window
        The probe window that fixes the analytic profile constant rho_star
        ("bare", "gamma2", "gamma3", "exponential", "log_gaussian"). Default "bare".
    min_prominence_ratio : float
        A bump counts as a peak only if it rises to this fraction of the tallest
        one (default 0.10). A declared convention; the resolution band reports the
        range over which the regime is unchanged.
    max_resolved_peaks : int
        Ceiling on the resolved peak count; above it the peak field is read as
        noise (NOT_RESOLVABLE), the peaks are still listed. Default 5.
    eta_O : float
        Signal/noise floor for the operational diagnostic. Default 0.
    framework : sigma_c.Framework or str, optional
        The transfer-operator setting, if you can declare one.
    preprocessing_scale_equivariant : bool or None
        FUSE's own preprocessing (dedup + smoothing in sample units) is scale
        equivariant, so the default is True. Set False if YOUR pipeline applied
        a filter with an absolute scale before calling; the result is then
        exploratory (NOT_APPLICABLE).
    profile : {"exponential", "debye"}, optional
        Declare a single-mode profile to also get a CONDITIONAL tau with its
        fit residual (kernel ``tau_from_profile``). Positive dial required.
    replicates : (R, N) array, optional
        Independent repeat measurements of the observable on the same dial;
        gives an APPROXIMATE statistical CI on sigma_c (kernel
        ``bootstrap_sigma_c``). Positive dial required.
    operator, spectrum, T_star, sigma_axis, T_obs, inner_product, gamma_A,
    spectrum_provenance :
        The certified tau route, passed to the kernel untouched. See the
        sigma_c README ("Advanced — the relaxation time tau").

    Returns
    -------
    FuseResult
        ``.verdict``, ``.regime``, ``.sigma_c``, ``.resolution_band`` (kernel);
        ``.score``, ``.grade``, ``.critical_x``, ``.ci`` (statistics);
        ``.summary()``, ``.save()``, ``.save_sheet()``, ``.to_json()``.
    """
    if deep is not None:
        warnings.warn(
            "analyze(deep=...) is ignored since fusepoint 2.0: the sigma_c kernel "
            "always runs and every result carries its verdict.",
            DeprecationWarning, stacklevel=2,
        )

    x_arr, y_arr, x_name, y_name = _resolve_xy(data, y, x, x_name, y_name)
    xn = x_name or "Parameter"
    yn = y_name or "Observable"

    # 1. Susceptibility (declared smoothing + declared dial convention)
    dial_used = detect_dial(x_arr) if dial == "auto" else dial
    method_used = resolve_method(x_arr, y_arr, method)
    kernel_sigma_declared = kernel_sigma
    if kernel_sigma is None:
        from fusepoint.engine import _adaptive_sigma
        kernel_sigma = round(float(_adaptive_sigma(len(x_arr))), 3)
    chi = compute_susceptibility(x_arr, y_arr, method=method_used, kernel_sigma=kernel_sigma,
                                 dial=dial_used)

    # 2. Kernel reading — verdict first
    reading = read_kernel(
        x_arr, y_arr, chi,
        window=window, min_prominence_ratio=min_prominence_ratio,
        max_resolved_peaks=max_resolved_peaks, eta_O=eta_O, framework=framework,
        preprocessing_scale_equivariant=preprocessing_scale_equivariant,
        label=label or "", x_name=xn, y_name=yn,
        operator=operator, spectrum=spectrum, T_star=T_star, sigma_axis=sigma_axis,
        T_obs=T_obs, inner_product=inner_product, gamma_A=gamma_A,
        spectrum_provenance=spectrum_provenance,
    )

    # 3. Statistical layer
    kappa = compute_kappa(chi)
    critical_x, _ = find_critical_point(x_arr, chi)
    _, ci_low, ci_high, _ = bootstrap_critical_point(
        x_arr, y_arr, n_boot=n_boot, kernel_sigma=kernel_sigma, dial=dial_used
    )
    perm = permutation_test(x_arr, y_arr, n_perm=n_perm, kernel_sigma=kernel_sigma, dial=dial_used)
    p_value = perm["p_value"]
    safety = compute_safety_margin(x_arr, y_arr, critical_x, current_x=current_x)
    score_info = compute_stability_score(
        kappa=kappa, p_value=p_value, ci_width=ci_high - ci_low,
        param_range=float(np.ptp(x_arr)), safety_margin=safety,
        current_x=current_x, critical_x=critical_x,
    )
    diag = generate_diagnosis(
        score=score_info["score"], kappa=kappa, p_value=p_value,
        critical_x=critical_x, ci_low=ci_low, ci_high=ci_high,
        safety_margin=safety, current_x=current_x,
    )

    # 4. Diagnosis text: the verdict leads, the statistics follow
    diagnosis = _compose_diagnosis(reading, diag["detail"], xn, x_all=x_arr)
    from fusepoint.card import generate_recommendation
    settings = {
        "method": method, "method_used": method_used, "dial": dial_used,
        "kernel_sigma": kernel_sigma,
        "kernel_sigma_declared": kernel_sigma_declared,   # None = adaptive default
        "n_boot": n_boot,
        "n_perm": n_perm, "window": window if isinstance(window, str) else getattr(window, "name", str(window)),
        "min_prominence_ratio": min_prominence_ratio,
        "max_resolved_peaks": max_resolved_peaks, "eta_O": eta_O,
        "framework": reading.framework,
        "preprocessing_scale_equivariant": preprocessing_scale_equivariant,
        "dial_shift": reading.dial_shift,
    }

    tau_profile = None
    if profile is not None:
        from fusepoint.kernel import profile_tau
        tau_profile = profile_tau(x_arr, y_arr, profile=profile, window=window,
                                  min_prominence_ratio=min_prominence_ratio)
    rep_ci = None
    if replicates is not None:
        from fusepoint.kernel import replicate_ci
        rep_ci = replicate_ci(x_arr, replicates, window=window,
                              min_prominence_ratio=min_prominence_ratio)

    result = FuseResult(
        score=score_info["score"], grade=diag["grade"], icon=diag["icon"],
        diagnosis=diagnosis, recommendation="",
        critical_x=critical_x, ci_low=ci_low, ci_high=ci_high, kappa=kappa,
        p_value=p_value, safety_margin=safety, components=score_info["components"],
        x=x_arr, y=y_arr, chi=chi, kernel=reading, current_x=current_x,
        label=label, x_name=xn, y_name=yn, settings=settings,
        tau_profile=tau_profile, replicate_ci=rep_ci,
    )
    result.recommendation = generate_recommendation(result)
    return result


def _compose_diagnosis(reading, stat_detail: str, xn: str, x_all=None) -> str:
    k = reading
    if k.verdict == "OK":
        head = (f"Verdict OK: regime {k.regime_roman} ({k.regime_label}), "
                f"{k.peak_count} resolved peak(s); the reading stands under the declared "
                f"conventions (prominence r={k.min_prominence_ratio:g}, window={k.window}).")
        if k.at_grid_boundary:
            head += " The peak sits at the scan-grid edge; widen the range before relying on it."
        if k.operational_floor:
            head += " Candidate peak is below the operational signal/noise floor."
        if k.regime == "I_geom":
            head += (" Single-probe regime I: a second probe with different modal coupling "
                     "could surface a suppressed slower mode (two-probe check recommended).")
        elif k.regime == "II_geom":
            from fusepoint.kernel import close_peak_groups, CLOSE_PEAK_CELLS
            groups = close_peak_groups(k.sigma_c, x_all)
            if groups:
                head += (f" {sum(len(g) for g in groups)} of the {k.peak_count} peaks lie within "
                         f"{CLOSE_PEAK_CELLS} grid cells of a neighbour: a broad top counted more than "
                         f"once, one scale each, not separate thresholds.")
    else:
        short = k.reason.split(":")[0] if ":" in k.reason else k.reason
        head = f"Verdict {k.verdict}: {short.strip()}."
        if k.verdict == "NOT_RESOLVABLE" and k.peak_count > k.max_resolved_peaks:
            head += (f" {k.peak_count} peaks were resolved at prominence r={k.min_prominence_ratio:g}; "
                     f"smooth the observable (kernel_sigma) or raise min_prominence_ratio, and "
                     f"record that decision -- see the convention sweep.")
        elif k.verdict == "NOT_RESOLVABLE" and k.convention_stable is False:
            head += (" The peak count changes within an octave of the prominence convention; "
                     "see the convention sweep before reading a scale.")
        if k.remediation:
            head += f" To identify, supply: {k.remediation.split(' (')[0]}."
    return f"{head} Statistical layer: {stat_detail}"


# ---------------------------------------------------------------------------
# compare() — before / after
# ---------------------------------------------------------------------------

def compare(data1, y1=None, data2=None, y2=None, *,
            x1=None, x2=None,
            label_before="Before", label_after="After",
            current_x=None, **kwargs):
    """Analyze two datasets and produce a side-by-side comparison.

        compare(x1, y1, x2, y2, ...)
        compare(df1, x="col", y="col_b", data2=df2, ...)
    """
    r1 = analyze(data1, y1, x=x1, current_x=current_x, label=label_before, **kwargs)
    r2 = analyze(data2, y2, x=x2, current_x=current_x, label=label_after, **kwargs)
    return ComparisonResult(before=r1, after=r2)


class ComparisonResult:
    """Side-by-side comparison of two FuseResults."""

    def __init__(self, before: FuseResult, after: FuseResult):
        self.before = before
        self.after = after
        self.delta_score = after.score - before.score

    def __repr__(self):
        sign = "+" if self.delta_score >= 0 else ""
        return (
            f"ComparisonResult(before={self.before.score} [{self.before.verdict}], "
            f"after={self.after.score} [{self.after.verdict}], delta={sign}{self.delta_score})"
        )

    def summary(self) -> str:
        sign = "+" if self.delta_score >= 0 else ""
        b, a = self.before, self.after
        return (
            f"  BEFORE: {b.verdict:15s} sigma_c={b.sigma_c_display:>10s}  score {b.score}/100 [{b.grade}]\n"
            f"  AFTER:  {a.verdict:15s} sigma_c={a.sigma_c_display:>10s}  score {a.score}/100 [{a.grade}]\n"
            f"  DELTA:  {sign}{self.delta_score} points\n"
        )

    def show(self, **kwargs):
        from fusepoint.card import render_comparison_card
        fig = render_comparison_card(self, **kwargs)
        import matplotlib.pyplot as plt
        plt.show()
        return fig

    def save(self, path: str = "comparison_card.png", dpi: int = 200, **kwargs):
        from fusepoint.card import render_comparison_card
        import matplotlib.pyplot as plt
        fig = render_comparison_card(self, **kwargs)
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return path


# ---------------------------------------------------------------------------
# scan() — auto-detect x, analyze every numeric column
# ---------------------------------------------------------------------------

def scan(data, *, x=None, current_x=None, n_boot=1000, n_perm=2000,
         kernel_sigma=None, method="auto", dial="auto", top_n=None, deep=None, **kernel_kwargs):
    """Scan all numeric columns in a dataset.

    Returns a list of FuseResult, sorted by verdict (OK first) then score
    descending. ``scan_table(results)`` turns it into a DataFrame.
    """
    import pandas as pd

    data = _load_table(data)
    if not isinstance(data, pd.DataFrame):
        raise TypeError("scan() requires tabular data (DataFrame, dict, JSON, or file path)")
    df = data
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        raise ValueError(f"Need at least 2 numeric columns for scan(), got {len(numeric_cols)}")
    x_col = x if x is not None else detect_x_column(df, numeric_cols)
    y_cols = [c for c in numeric_cols if c != x_col]
    if not y_cols:
        raise ValueError("No y columns remaining after x detection")

    results = []
    for y_col in y_cols:
        try:
            r = analyze(df, x=x_col, y=y_col, current_x=current_x,
                        label=_col_to_label(y_col), n_boot=n_boot, n_perm=n_perm,
                        kernel_sigma=kernel_sigma, method=method, dial=dial, deep=deep,
                        **kernel_kwargs)
            results.append(r)
        except (ValueError, RuntimeError):
            continue

    order = {"OK": 0, "NOT_RESOLVABLE": 1, "NOT_IDENTIFIED": 2, "NOT_APPLICABLE": 3}
    results.sort(key=lambda r: (order.get(r.verdict, 9), -r.score))
    if top_n is not None:
        results = results[:top_n]
    return results


def scan_table(results):
    """A DataFrame summarising a list of FuseResults (one row per column)."""
    import pandas as pd
    rows = []
    for r in results:
        k = r.kernel
        b = k.band
        rows.append({
            "column": r.y_name,
            "verdict": k.verdict,
            "regime": k.regime_roman,
            "peaks": k.peak_count,
            "sigma_c": k.sigma_c_display,
            "band": (f"+/-{b['band_abs']:.2g}" if b else ""),
            "gamma_O": (round(k.gamma_O, 3) if k.gamma_O is not None else None),
            "score": r.score,
            "grade": r.grade,
            "tipping_point": round(r.critical_x, 6),
            "p_value": round(r.p_value, 4),
            "kappa": round(r.kappa, 2),
        })
    return pd.DataFrame(rows)


def sweep(data, y=None, *, x=None, x_name=None, y_name=None, **kwargs):
    """Convention sweep for one curve without the statistical layer: a list of
    rows (prominence x smoothing -> regime / peaks / verdict / sigma_c)."""
    from fusepoint.kernel import convention_sweep
    x_arr, y_arr, _, _ = _resolve_xy(data, y, x, x_name, y_name)
    return convention_sweep(x_arr, y_arr, **kwargs)


__all__ = ["analyze", "compare", "scan", "scan_table", "sweep", "ComparisonResult"]
