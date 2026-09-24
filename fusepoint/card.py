"""
FUSE cards — the graphical layer over the sigma_c v6 kernel.

Renderers:

* ``render_card(result)``        — the one-page card: verdict badge, gauge,
                                   observable with tipping point + bands,
                                   sensitivity with resolved peaks, two metric
                                   columns (kernel / statistics), recommendation,
                                   theorem backing, brand footer.
* ``render_sheet(result)``       — the report sheet: tables (reading, statistics,
                                   convention sweep, blindness map, theorem
                                   backing) plus the kernel's notes. Page height
                                   follows the content.
* ``render_comparison_card(c)``  — before / after.
* ``render_scan_table(results)`` — one table over every scanned column.

Layouts are fixed (never ``bbox_inches="tight"``): a long note must wrap, not
stretch the figure. Light theme, publication-ready.
"""
from __future__ import annotations

import math
import os
import textwrap
from typing import List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

from fusepoint.kernel import VERDICT_PLAIN

# ---------------------------------------------------------------------------
# Palette — light theme (shared vocabulary with the sigma_c v6 card)
# ---------------------------------------------------------------------------
C_BG = "#ffffff"
C_CARD = "#f8f9fb"
C_TEXT = "#1a1a2e"
C_DIM = "#6b7280"
C_LIGHT = "#d1d5db"
C_GRID = "#e5e7eb"
C_ROW = "#f3f4f6"
C_BRAND = "#17171c"

C_GREEN = "#059669"
C_YELLOW = "#d97706"
C_ORANGE = "#ea580c"
C_RED = "#dc2626"
C_BLUE = "#2563eb"
C_PURPLE = "#7c3aed"
C_GREY = "#6b7280"

VERDICT_COLOR = {
    "OK": C_GREEN,
    "NOT_RESOLVABLE": C_YELLOW,
    "NOT_IDENTIFIED": C_BLUE,
    "NOT_APPLICABLE": C_RED,
}
REGIME_COLOR = {"I_geom": C_BLUE, "II_geom": C_YELLOW, "III_geom": C_GREY}
GRADE_COLORS = {"STABLE": C_GREEN, "MODERATE": C_YELLOW, "WARNING": C_ORANGE, "CRITICAL": C_RED}
ZONE_CMAP = LinearSegmentedColormap.from_list("stability", [C_GREEN, C_YELLOW, C_ORANGE, C_RED], N=256)

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

ROW_IN = 0.2            # table row height in inches
FOOTER_IN = 0.55        # footer bar height in inches
HEADER_IN = 0.95        # title block height in inches (sheet)

SIGMA = "σ"
GAMMA = "γ"
RHO = "ρ"
TAU = "τ"
STAR = "★"
BOT = "⊥"
PM = "±"
DOT = "·"
DASH = "—"
BULLET = "•"
CHECK = "✓"
WARN = "⚠"
ELL = "…"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _score_color(score):
    if score >= 85:
        return C_GREEN
    if score >= 60:
        return C_YELLOW
    if score >= 35:
        return C_ORANGE
    return C_RED


def _clean_label(label):
    label = str(label)
    if "." in label:
        label = label.rsplit(".", 1)[-1]
    label = label.replace("_", " ").replace("-", " ").strip()
    if label == label.lower() or label == label.upper():
        label = label.title()
    return label


def _truncate(text, max_len):
    text = str(text)
    if len(text) <= max_len:
        return text
    return text[: max(1, max_len - 1)] + ELL


def _smart_round(value, sig_figs=2):
    if value == 0 or not np.isfinite(value):
        return value
    d = math.ceil(math.log10(abs(value)))
    factor = 10 ** (sig_figs - d)
    return round(value * factor) / factor


def _fmt(value, sig_figs=2):
    if value is None or not np.isfinite(value):
        return DASH
    rounded = _smart_round(value, sig_figs)
    if rounded == 0:
        return "0"
    if abs(rounded) >= 1:
        return f"{rounded:g}"
    decimals = max(0, sig_figs - math.floor(math.log10(abs(rounded))) - 1)
    return f"{rounded:.{decimals}f}"


def _regime_color(reading):
    if reading.operational_floor:
        return C_PURPLE
    return REGIME_COLOR.get(reading.regime, C_GREY)


def _logo_rgba(name, height_px=26):
    try:
        from PIL import Image
        path = os.path.join(_ASSETS_DIR, name)
        if not os.path.exists(path):
            return None
        arr = np.array(Image.open(path).convert("RGBA"))
        bright = arr[:, :, :3].max(axis=2)
        arr[bright < 64, 3] = 0
        alpha = arr[:, :, 3]
        rows, cols = np.any(alpha > 0, axis=1), np.any(alpha > 0, axis=0)
        if not rows.any():
            return None
        r0, r1 = np.where(rows)[0][[0, -1]]
        c0, c1 = np.where(cols)[0][[0, -1]]
        crop = Image.fromarray(arr[r0:r1 + 1, c0:c1 + 1])
        w = max(1, int(height_px * crop.width / crop.height))
        return np.array(crop.resize((w, height_px), Image.LANCZOS))
    except Exception:
        return None


def _draw_footer(fig, height=0.058):
    bar = fig.add_axes([0, 0, 1, height])
    bar.set_xlim(0, 1)
    bar.set_ylim(0, 1)
    bar.axis("off")
    bar.add_patch(plt.Rectangle((0, 0), 1, 1, color=C_BRAND, zorder=0))
    fuse_logo = _logo_rgba("fuse_logo.png", height_px=26)
    if fuse_logo is not None:
        bar.add_artist(AnnotationBbox(OffsetImage(fuse_logo, zoom=0.5), (0.035, 0.5),
                                      xycoords="axes fraction", frameon=False,
                                      box_alignment=(0, 0.5), zorder=4))
    else:
        bar.text(0.035, 0.5, "FUSE", ha="left", va="center", fontsize=13,
                 fontweight="bold", color="#ffffff", zorder=3)
    bar.text(0.115, 0.5, f"{DOT}  powered by SIGMA C v6", ha="left", va="center",
             fontsize=8, color="#9aa0aa", zorder=3)
    bar.text(0.5, 0.5, f"© 2026 Forgotten Forge  {BULLET}  AGPL-3.0 or Commercial  {BULLET}  forgottenforge.xyz",
             ha="center", va="center", fontsize=7.5, color="#9aa0aa",
             fontfamily="monospace", zorder=3)
    bar.text(0.965, 0.5, "FORGOTTEN FORGE", ha="right", va="center", fontsize=10,
             fontweight="bold", color="#ffffff", zorder=3)
    ff_logo = _logo_rgba("ff.png", height_px=24)
    if ff_logo is not None:
        bar.add_artist(AnnotationBbox(OffsetImage(ff_logo, zoom=0.5), (0.82, 0.5),
                                      xycoords="axes fraction", frameon=False,
                                      box_alignment=(1, 0.5), zorder=4))


def _panel_style(ax):
    ax.set_facecolor(C_CARD)
    ax.tick_params(colors=C_DIM, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(C_GRID)
    ax.grid(True, alpha=0.35, color=C_GRID, linewidth=0.5)


def _verdict_badge(fig, result, x=0.965, y=0.955, fontsize=11, dy=0.052):
    k = result.kernel
    col = VERDICT_COLOR.get(k.verdict, C_GREY)
    fig.text(x, y, f"VERDICT  {k.verdict}", ha="right", va="top", fontsize=fontsize,
             fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.45", facecolor=col, edgecolor=col))
    fig.text(x, y - dy, VERDICT_PLAIN.get(k.verdict, ""), ha="right", va="top",
             fontsize=7.5, color=col, style="italic")


# ---------------------------------------------------------------------------
# Recommendation — in the user's language, verdict-aware
# ---------------------------------------------------------------------------

def generate_recommendation(result) -> str:
    k = result.kernel
    xn = _clean_label(result.x_name)
    yn = _clean_label(result.y_name)
    p = result.p_value
    kappa = result.kappa
    score = result.score
    margin = result.safety_margin
    cur = _fmt(result.current_x) if result.current_x is not None else None

    if k.verdict != "OK":
        if k.verdict == "NOT_RESOLVABLE" and k.peak_count > k.max_resolved_peaks:
            fix = (f"{k.peak_count} bumps were counted at prominence {k.min_prominence_ratio:g}. "
                   f"Smooth {yn} (raise kernel_sigma) or raise the prominence threshold, "
                   f"then re-read; the convention sweep on the sheet shows where the story stabilises.")
        elif k.verdict == "NOT_RESOLVABLE" and k.convention_stable is False:
            fix = ("The peak count moves within an octave of the prominence convention, so no "
                   "single scale is resolved. Check the convention sweep before quoting a value.")
        elif k.verdict == "NOT_RESOLVABLE":
            fix = (f"{yn} has no interior sensitivity peak on this range: a monotone response, "
                   f"or the scale lies outside the scanned {xn} range. Widen the sweep.")
        elif k.verdict == "NOT_IDENTIFIED":
            fix = f"Supply what the verdict names: {k.remediation.split(' (')[0]}."
        else:
            fix = "A precondition of the method is violated for this input; see the verdict reason."
        stat = ""
        if p < 0.05:
            stat = (f" The statistical layer alone still finds a significant sharpness peak near "
                    f"{xn} = {_fmt(result.critical_x)} (p = {p:.3f}); do not quote it as a resolved scale.")
        return f"No certified scale ({k.verdict}). {fix}{stat}"

    loc = k.sigma_c_display
    band = k.band
    band_str = f" {PM} {_fmt(band['band_abs'])}" if band else ""
    if isinstance(k.sigma_c, list):
        from fusepoint.kernel import close_peak_groups, CLOSE_PEAK_CELLS
        locs = ", ".join(_fmt(v, 3) for v in k.sigma_c)
        groups = close_peak_groups(k.sigma_c, result.x)
        if groups and sum(len(g) for g in groups) == len(k.sigma_c) and len(groups) == 1:
            g = groups[0]
            return (f"{yn} shows one broad top on {xn} around {_fmt(float(np.median(g)), 3)}: the kernel "
                    f"counted {len(g)} maxima within {CLOSE_PEAK_CELLS} grid cells of each other "
                    f"({locs}). Read this as ONE scale whose top is flat at this resolution, not as "
                    f"{len(g)} thresholds; smooth a little more or raise the prominence and re-read.")
        note = ""
        if groups:
            note = (f" Note: {sum(len(g) for g in groups)} of these peaks lie within {CLOSE_PEAK_CELLS} grid "
                    f"cells of a neighbour (a broad top counted more than once); treat each such group as "
                    f"one scale.")
        return (f"{yn} has {k.peak_count} resolved scales on {xn}: {locs} (regime II). "
                f"There is no single tipping point to steer by; treat each as its own threshold "
                f"and do not average them.{note}")
    if p >= 0.05:
        return (f"The kernel resolves one scale at {xn} = {loc}{band_str}, but the permutation test "
                f"cannot separate its sharpness from noise (p = {p:.2f}, k = {kappa:.1f}). "
                f"A real but weak feature: collect more points or reduce noise before acting on it.")
    alert_val = _fmt(k.sigma_c * 0.9)
    margin_pct = f"{margin * 100:.0f}%"
    if score >= 85:
        if cur:
            return (f"System is stable. {yn} tips at {xn} = {loc}{band_str}. Currently at {cur} "
                    f"{DASH} {margin_pct} safety margin. Recommendation: set an alert at {alert_val}.")
        return (f"Clear tipping point at {xn} = {loc}{band_str}, high confidence. Safety margin "
                f"{margin_pct}. Recommendation: stay below {alert_val}.")
    if score >= 60:
        keep_below = _fmt(k.sigma_c * 0.8)
        if cur:
            return (f"{yn} changes sharply at {xn} = {loc}{band_str}. Currently at {cur} {DASH} "
                    f"{margin_pct} from the edge. Recommendation: keep {xn} below {keep_below}.")
        return (f"Tipping point at {xn} = {loc}{band_str} with moderate confidence. Safety margin "
                f"{margin_pct}. Consider adding headroom.")
    reduce_to = _fmt(k.sigma_c * 0.7)
    if cur:
        return (f"Warning: operating close to the tipping point at {xn} = {loc}{band_str}. "
                f"Current {xn} ({cur}) is only {margin_pct} away. Reduce to {reduce_to} or below.")
    return (f"Tipping point at {xn} = {loc}{band_str}. Low safety margin ({margin_pct}). "
            f"Reduce {xn} or increase system resilience.")


# ---------------------------------------------------------------------------
# Gauge
# ---------------------------------------------------------------------------

def _draw_gauge(ax, score, grade, trusted=True, compact=False):
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.05, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    n_pts = 300
    r_outer, r_inner = 1.0, 0.72
    frac = np.clip(score / 100, 0, 1)
    needle_color = _score_color(score) if trusted else C_GREY

    theta_bg = np.linspace(np.pi, 0, n_pts)
    for i in range(len(theta_bg) - 1):
        t0, t1 = theta_bg[i], theta_bg[i + 1]
        color = ZONE_CMAP(1.0 - t0 / np.pi) if trusted else C_LIGHT
        xs = [r_inner * np.cos(t0), r_inner * np.cos(t1), r_outer * np.cos(t1), r_outer * np.cos(t0)]
        ys = [r_inner * np.sin(t0), r_inner * np.sin(t1), r_outer * np.sin(t1), r_outer * np.sin(t0)]
        ax.fill(xs, ys, color=color, alpha=0.12 if trusted else 0.5, linewidth=0)
    theta_fill = np.linspace(np.pi, np.pi * (1 - frac), n_pts)
    for i in range(len(theta_fill) - 1):
        t0, t1 = theta_fill[i], theta_fill[i + 1]
        color = ZONE_CMAP(1.0 - t0 / np.pi) if trusted else C_GREY
        xs = [r_inner * np.cos(t0), r_inner * np.cos(t1), r_outer * np.cos(t1), r_outer * np.cos(t0)]
        ys = [r_inner * np.sin(t0), r_inner * np.sin(t1), r_outer * np.sin(t1), r_outer * np.sin(t0)]
        ax.fill(xs, ys, color=color, alpha=0.9 if trusted else 0.45, linewidth=0)
    for tick_val in (0, 50, 100):
        t = np.pi * (1 - tick_val / 100)
        ax.plot([r_outer * np.cos(t), (r_outer + 0.08) * np.cos(t)],
                [r_outer * np.sin(t), (r_outer + 0.08) * np.sin(t)], color=C_LIGHT, linewidth=1.2)
        ax.text((r_outer + 0.2) * np.cos(t), (r_outer + 0.2) * np.sin(t), str(tick_val),
                ha="center", va="center", fontsize=7, color=C_DIM)
    nt = np.pi * (1 - frac)
    perp = nt + np.pi / 2
    ax.fill([(r_outer + 0.04) * np.cos(nt), 0.05 * np.cos(perp), -0.05 * np.cos(perp)],
            [(r_outer + 0.04) * np.sin(nt), 0.05 * np.sin(perp), -0.05 * np.sin(perp)],
            color=needle_color, linewidth=0, zorder=8, alpha=0.9)
    ax.plot(0, 0, "o", color=needle_color, markersize=6, markeredgecolor="white",
            markeredgewidth=1.0, zorder=9)
    ax.text(0, -0.2, str(score), ha="center", va="top", fontsize=30 if compact else 36,
            fontweight="bold", color=needle_color)
    ax.text(0, -0.78, grade, ha="center", va="top", fontsize=9.5, fontweight="bold",
            color=GRADE_COLORS.get(grade, C_TEXT) if trusted else C_GREY)
    ax.text(0, 1.32, "stability score" + ("" if trusted else " (statistical only)"),
            ha="center", va="bottom", fontsize=7, color=C_DIM, style="italic")


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def _peak_lines(ax, reading, color, lw=1.5):
    sc = reading.sigma_c
    if sc is None:
        return
    if isinstance(sc, list):
        for s in sc[:40]:
            ax.axvline(s, color=color, ls="--", lw=0.9, alpha=0.55, zorder=4)
        return
    ax.axvline(sc, color=color, ls="--", lw=lw, alpha=0.9, zorder=4, label=f"{SIGMA}_c (kernel)")
    if reading.band is not None:
        ax.axvspan(reading.band["band_lo"], reading.band["band_hi"], color=color, alpha=0.22,
                   linewidth=0, zorder=2, label="resolution band")


def _draw_observable(ax, result, compact=False):
    x, y = result.x, result.y
    k = result.kernel
    rc = _regime_color(k) if k.ok else C_GREY
    if result.p_value < 0.05 and not isinstance(k.sigma_c, list):
        ax.axvspan(result.ci[0], result.ci[1], alpha=0.08, color=C_RED, linewidth=0,
                   label="bootstrap CI (approx.)", zorder=1)
    ax.plot(x, y, color=C_BLUE, linewidth=2.0, zorder=3, label=_truncate(_clean_label(result.y_name), 22))
    _peak_lines(ax, k, rc)
    if result.current_x is not None:
        y_interp = np.interp(result.current_x, x, y)
        ax.plot(result.current_x, y_interp, "o", color=C_GREEN, markersize=8,
                markeredgecolor="white", markeredgewidth=1.8, zorder=6, label="current")
    ax.set_xlabel(_truncate(_clean_label(result.x_name), 28), fontsize=9.5, color=C_DIM)
    if not compact:
        ax.set_ylabel(_truncate(_clean_label(result.y_name), 28), fontsize=9.5, color=C_DIM)
    _panel_style(ax)
    ax.legend(fontsize=7, loc="best", framealpha=0.85, facecolor=C_BG, edgecolor=C_GRID,
              labelcolor=C_TEXT)


def _draw_sensitivity(ax, result):
    x, chi = result.x, result.chi
    k = result.kernel
    rc = _regime_color(k) if k.ok else C_GREY
    ax.fill_between(x, 0, chi, alpha=0.15, color=C_PURPLE)
    ax.plot(x, chi, color=C_PURPLE, linewidth=1.7)
    chi_max = float(np.max(chi)) if len(chi) else 0.0
    if chi_max > 0:
        thr = k.min_prominence_ratio * chi_max
        ax.axhline(thr, color=C_DIM, ls=":", lw=1.0, alpha=0.8)
        ax.text(x[0] + 0.01 * np.ptp(x), thr, f" prominence r = {k.min_prominence_ratio:g}",
                fontsize=7, color=C_DIM, va="bottom", ha="left")
    _peak_lines(ax, k, rc)
    sc = k.sigma_c
    if isinstance(sc, list) and len(sc) > 0:
        ax.text(0.98, 0.95, f"{k.peak_count} resolved peaks", transform=ax.transAxes,
                fontsize=8, color=rc, ha="right", va="top", fontweight="bold")
    elif sc is not None:
        idx = int(np.argmin(np.abs(x - sc)))
        ax.annotate(f"k = {result.kappa:.1f}", xy=(sc, chi[idx]),
                    xytext=(sc + np.ptp(x) * 0.08, chi[idx] * 0.85), fontsize=8.5, color=C_TEXT,
                    arrowprops=dict(arrowstyle="->", color=C_DIM, lw=0.8))
    else:
        ax.text(0.5, 0.5, "no interior peak", transform=ax.transAxes, fontsize=13,
                color=C_DIM, ha="center", va="center", fontweight="bold", alpha=0.6)
    ax.set_xlabel(_truncate(_clean_label(result.x_name), 28), fontsize=9.5, color=C_DIM)
    yn = _truncate(_clean_label(result.y_name), 14)
    lab = f"|x{DOT}d{yn}/dx|" if result.settings.get("dial") == "log" else f"|d{yn}/dx|"
    ax.set_ylabel(lab + "  (sensitivity)", fontsize=9.5, color=C_DIM)
    _panel_style(ax)


class _Rows:
    """Label-left / value-right rows on an axes-off panel. ``n_rows`` (an
    estimate of the rows about to be drawn) shrinks the step so a long column
    never runs into the panel below."""

    def __init__(self, ax, top=0.98, step=0.085, fs=8.5, n_rows=None):
        self.ax = ax
        self.y = top
        if n_rows:
            step = min(step, 0.96 / (n_rows + 1.6))
        self.step = step
        self.fs = fs if step >= 0.07 else max(7.2, fs - 0.8)
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    def title(self, text, color=C_TEXT):
        self.ax.text(0.0, self.y, text, fontsize=9.5, fontweight="bold", color=color, va="top",
                     transform=self.ax.transAxes)
        self.y -= self.step * 1.05

    def row(self, label, value, vcolor=C_TEXT, sub=None, mono=True):
        self.ax.text(0.0, self.y, label, fontsize=self.fs, color=C_DIM, va="top",
                     transform=self.ax.transAxes)
        self.ax.text(1.0, self.y, _truncate(value, 30), fontsize=self.fs, color=vcolor, va="top",
                     ha="right", fontweight="bold", transform=self.ax.transAxes,
                     fontfamily="monospace" if mono else None)
        self.y -= self.step
        if sub:
            self.ax.text(1.0, self.y + self.step * 0.55, sub, fontsize=6.5, color=vcolor,
                         ha="right", va="top", style="italic", transform=self.ax.transAxes)
            self.y -= self.step * 0.55

    def badge(self, text, color):
        self.y -= self.step * 0.2
        self.ax.text(0.5, self.y, text, transform=self.ax.transAxes, color=color, fontsize=8,
                     fontweight="bold", ha="center", va="top",
                     bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=color, lw=1.0))
        self.y -= self.step * 1.4

    def para(self, text, width=46, fs=8, color=C_TEXT, max_lines=8):
        lines = textwrap.wrap(text, width=width)[:max_lines]
        self.ax.text(0.0, self.y, "\n".join(lines), fontsize=fs, color=color, va="top",
                     linespacing=1.4, transform=self.ax.transAxes)
        self.y -= self.step * 0.78 * len(lines) + self.step * 0.3


def _kernel_row_count(result):
    k = result.kernel
    n = 4  # verdict, regime, peaks, sigma_c
    if k.band:
        n += 1.5
    if k.convention_stable is not None:
        n += 1
    if k.gamma_O is not None:
        n += 1.3
    n += 1  # rho / window
    if k.tau_bridge is not None:
        n += 1.5
    if k.tau_abscissa is not None and k.tau_abscissa_verdict:
        n += 2.5
    if result.tau_profile:
        n += 1.5
    if k.framework:
        n += 1
    n += 1.5  # stability range
    if k.sigma_c is not None:
        n += 1.6  # badge
    return n


def _kernel_column(ax, result):
    k = result.kernel
    rc = _regime_color(k)
    vc = VERDICT_COLOR.get(k.verdict, C_GREY)
    R = _Rows(ax, n_rows=_kernel_row_count(result))
    R.title("Kernel reading  (sigma_c v6)")
    R.row("verdict", k.verdict, vc)
    R.row("regime", f"{k.regime_roman} {DOT} {k.regime_label}", rc, mono=False)
    R.row("resolved peaks", f"{k.peak_count}  (r = {k.min_prominence_ratio:g})", C_TEXT)
    if k.sigma_c is None:
        R.row(f"{SIGMA}_c", BOT, C_GREY)
    elif isinstance(k.sigma_c, list):
        R.row(f"{SIGMA}_c", f"{len(k.sigma_c)}-vec", rc)
    else:
        b = k.band
        if b:
            R.row(f"{SIGMA}_c", f"{b['sigma_c_display']} {PM} {b['band_abs']:.2g}", rc,
                  sub=f"resolution band, not a CI {DOT} {b['significant_digits']} sig. digits")
            lo, hi = b["prominence_stable_range"]
            R.row("regime holds for r in", f"[{lo:.2g}, {hi:.2g}]", C_TEXT)
        else:
            R.row(f"{SIGMA}_c", f"{k.sigma_c:.4g}", rc)
    if k.convention_stable is not None:
        R.row("stable over octave", "yes" if k.convention_stable else "NO",
              C_GREEN if k.convention_stable else C_RED)
    if k.gamma_O is not None:
        R.row(f"{GAMMA}_O (SOC)", f"{k.gamma_O:.4g}", C_RED if k.gamma_O_low else C_GREEN,
              sub="low: transition zone" if k.gamma_O_low else None)
    R.row(f"{RHO}{STAR} / window", f"{k.rho_star if k.rho_star is not None else DASH} / {k.window}",
          C_GREEN if k.falsifiable else C_RED)
    if k.tau_bridge is not None:
        R.row(f"{TAU}_bridge", f"{k.tau_bridge:.4g}", C_RED, sub="load-dominant, not certified")
    if k.tau_abscissa is not None and k.tau_abscissa_verdict:
        ok_a = k.tau_abscissa_verdict["code"] == "OK"
        R.row(f"{TAU}_abscissa", f"{k.tau_abscissa:.4g}", C_TEXT if ok_a else C_RED,
              sub=f"certified spectral {DOT} {k.tau_abscissa_verdict['code']}")
        if k.window_readability:
            wr = k.window_readability["code"]
            R.row("window read?", wr, C_GREEN if wr == "OK" else C_DIM)
    if result.tau_profile:
        tp = result.tau_profile
        t = tp.get("tau")
        res = tp.get("relative_residual")
        sub = "conditional on declared profile"
        if res is not None and np.isfinite(res):
            sub += f" {DOT} residual {res:.2g}"
        R.row(f"{TAU} ({tp.get('declared_profile')})",
              f"{t:.4g}" if t is not None else tp.get("code", "refused"),
              C_TEXT if t is not None else C_RED, sub=sub)
    if k.framework:
        R.row("framework", k.framework, C_TEXT)
    stb = result.stability()
    tier_col = {"robust": C_GREEN, "conditional": C_YELLOW, "fragile": C_RED}.get(stb["tier"], C_GREY)
    R.row("stability range", f"{stb['tier'].upper()}  {stb['n_agree']}/{stb['n_total']} cells", tier_col,
          sub="where the reading holds across the sweep (see sheet)", mono=False)
    if k.sigma_c is not None:
        if k.falsifiable:
            R.badge(f"{CHECK} FALSIFIABLE (analytic {RHO}{STAR})", C_GREEN)
        else:
            R.badge(f"{WARN} exploratory {DASH} not falsifiable", C_RED)


def _stats_column(ax, result):
    R = _Rows(ax, step=0.064, fs=8.0)
    R.title("Statistical layer  (FUSE)")
    R.row("stability score", f"{result.score} / 100  {result.grade}",
          _score_color(result.score) if result.trusted else C_GREY, mono=False)
    R.row("tipping point", f"{_fmt(result.critical_x, 3)}", C_TEXT)
    R.row("bootstrap CI (approx.)", f"{_fmt(result.ci[0], 3)} – {_fmt(result.ci[1], 3)}", C_TEXT)
    R.row("sharpness k", f"{result.kappa:.2f}", C_TEXT)
    sig = "sig." if result.p_value < 0.05 else "n.s."
    R.row("permutation p", f"{result.p_value:.4f}  {sig}", C_GREEN if result.p_value < 0.05 else C_DIM)
    R.row("safety margin", f"{result.safety_margin * 100:.0f}%", C_TEXT)
    R.y -= R.step * 0.2
    R.title("Recommendation")
    R.para(result.recommendation, width=50, fs=7.6, max_lines=11)


def _notes_strip(ax, result, width=150):
    k = result.kernel
    ax.axis("off")
    lines: List[str] = []
    reason = k.reason.strip()
    wrapped = textwrap.wrap(f"verdict: {reason}", width=width)
    if len(wrapped) <= 4:
        lines.extend(wrapped)
    else:
        lines.extend(wrapped[:3] + [wrapped[3][: width - 12] + f"{ELL} (full text on the sheet)"])
    if k.remediation:
        lines.extend(textwrap.wrap(f"to identify, supply: {k.remediation}", width=width)[:2])
    stb = result.stability()
    lines.extend(textwrap.wrap(f"stability range: {stb['text']}", width=width)[:2])
    for note in k.notes:
        head = note[:40]
        if (note.startswith("result.tau_bridge") or note.startswith("preprocessing_scale_equivariant")
                or head in reason or note.startswith("Multi-mode (regime II)")):
            continue
        lines.extend(textwrap.wrap(f"{BULLET} {note}", width=width)[:2])
        break
    if k.citations:
        cites = f"  {DOT}  ".join(c["rendered"] for c in k.citations)
        lines.extend(textwrap.wrap(f"backed by:  {cites}", width=width)[:2])
    st = result.settings
    lines.append(f"paper: The Parrot's Theorems, doi:{k.paper_doi}  {DOT}  kernel sigma-c-framework {k.kernel_version}"
                 f"  {DOT}  dial: {st.get('dial', 'linear')}, {st.get('method_used', '')} derivative, "
                 f"kernel_sigma {st.get('kernel_sigma')}")
    ax.text(0.0, 1.0, "\n".join(lines[:9]), transform=ax.transAxes, color=C_DIM, fontsize=7.0,
            va="top", linespacing=1.35)


# ---------------------------------------------------------------------------
# The card
# ---------------------------------------------------------------------------

def render_card(result, figsize=(14, 9.4), verbose=None):
    """Render the FUSE card and return the Figure."""
    fig = plt.figure(figsize=figsize, facecolor=C_BG)
    k = result.kernel
    rc = _regime_color(k)

    fig.text(0.045, 0.962, "FUSE report", fontsize=17, fontweight="bold", color=C_TEXT, va="top")
    fig.text(0.045, 0.918, _truncate(result.label, 60), fontsize=11, color=C_DIM, va="top")
    fig.text(0.045, 0.885, f"REGIME {k.regime_roman}  {DOT}  {k.regime_label}", fontsize=10,
             fontweight="bold", color=rc, va="top")
    _verdict_badge(fig, result)

    ax_gauge = fig.add_axes([0.035, 0.535, 0.185, 0.325])
    _draw_gauge(ax_gauge, result.score, result.grade, trusted=result.trusted)

    ax_obs = fig.add_axes([0.285, 0.565, 0.395, 0.295])
    _draw_observable(ax_obs, result)

    ax_kernel = fig.add_axes([0.715, 0.53, 0.25, 0.335])
    _kernel_column(ax_kernel, result)

    ax_chi = fig.add_axes([0.085, 0.245, 0.595, 0.245])
    _draw_sensitivity(ax_chi, result)

    ax_stats = fig.add_axes([0.715, 0.20, 0.25, 0.30])
    _stats_column(ax_stats, result)

    ax_notes = fig.add_axes([0.045, 0.07, 0.92, 0.125])
    _notes_strip(ax_notes, result)

    _draw_footer(fig)
    return fig


# ---------------------------------------------------------------------------
# Table renderer (shared by the sheet and the scan table)
# ---------------------------------------------------------------------------

CHARS_PER_INCH = {7.0: 15.5, 7.2: 15.0, 7.6: 14.2, 8.0: 13.5}


def _chars(ax, frac, fs):
    """How many characters of size fs fit into `frac` of this axes' width."""
    bbox = ax.get_position()
    width_in = bbox.width * ax.figure.get_size_inches()[0]
    keys = sorted(CHARS_PER_INCH)
    per_in = np.interp(fs, keys, [CHARS_PER_INCH[k] for k in keys])
    return max(4, int(frac * width_in * per_in) - 1)


def _table(ax, x0, x1, y, title, columns, rows, widths, fs=7.6, row_h=0.021,
           title_fs=9, max_chars=None):
    """Draw a table on an axis-off axes in axes-fraction coordinates.

    ``rows`` is a list of lists; a cell may be a string or (string, color).
    Returns the y below the table.
    """
    W = x1 - x0
    widths = np.asarray(widths, dtype=float)
    widths = widths / widths.sum() * W
    xs = np.concatenate([[x0], x0 + np.cumsum(widths)])
    if max_chars is None:
        max_chars = [_chars(ax, w, fs) for w in widths]
    if title:
        ax.text(x0, y, title, fontsize=title_fs, fontweight="bold", color=C_TEXT, va="top",
                transform=ax.transAxes)
        y -= row_h * 1.25
    if columns:
        ax.add_patch(plt.Rectangle((x0, y - row_h), W, row_h, transform=ax.transAxes,
                                   facecolor=C_GRID, edgecolor="none", zorder=0))
        for j, c in enumerate(columns):
            ax.text(xs[j] + 0.004, y - row_h * 0.5, _truncate(c, max_chars[j]), fontsize=fs,
                    fontweight="bold", color=C_TEXT, va="center", transform=ax.transAxes)
        y -= row_h
    for i, r in enumerate(rows):
        cells = []
        for j, cell in enumerate(r):
            text, color = cell if isinstance(cell, tuple) else (cell, C_TEXT)
            lines = textwrap.wrap(str(text), width=max_chars[j]) or [""]
            cells.append((lines, color))
        n_lines = max(len(c[0]) for c in cells)
        h = row_h * (1 + 0.85 * (n_lines - 1))
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((x0, y - h), W, h, transform=ax.transAxes,
                                       facecolor=C_ROW, edgecolor="none", zorder=0))
        for j, (lines, color) in enumerate(cells):
            key_col = j == 0 and len(r) == 2
            if n_lines > 1:
                ax.text(xs[j] + 0.004, y - row_h * 0.15, "\n".join(lines), fontsize=fs,
                        color=C_DIM if key_col else color, va="top", linespacing=1.25,
                        transform=ax.transAxes)
            else:
                ax.text(xs[j] + 0.004, y - row_h * 0.5, lines[0], fontsize=fs,
                        color=C_DIM if key_col else color, va="center", transform=ax.transAxes)
        y -= h
    ax.plot([x0, x1], [y, y], color=C_LIGHT, lw=0.6, transform=ax.transAxes)
    return y - row_h * 0.6


def _para(ax, x0, x1, y, text, fs=7.4, width=None, max_lines=6, color=C_DIM, row_h=0.019):
    if width is None:
        width = _chars(ax, x1 - x0, fs)
    lines = textwrap.wrap(text, width=width)[:max_lines]
    ax.text(x0, y, "\n".join(lines), fontsize=fs, color=color, va="top", linespacing=1.4,
            transform=ax.transAxes)
    return y - row_h * len(lines) * 1.05 - row_h * 0.4


def _reading_rows(result, wrap=70):
    k = result.kernel
    vc = VERDICT_COLOR.get(k.verdict, C_GREY)
    rc = _regime_color(k)
    rows: List[list] = [["verdict", (f"{k.verdict}  {DASH}  {VERDICT_PLAIN.get(k.verdict, '')}", vc)]]
    for line in textwrap.wrap(k.reason, width=wrap):
        rows.append(["", (line, C_DIM)])
    if k.remediation:
        for line in textwrap.wrap("to identify, supply: " + k.remediation, width=wrap):
            rows.append(["", (line, C_BLUE)])
    rows.append(["regime", (f"{k.regime_roman} {DOT} {k.regime_label}  ({k.peak_count} resolved peak(s))", rc)])
    if k.sigma_c is None:
        rows.append([f"{SIGMA}_c", (f"{BOT}  (no interior maximum)", C_GREY)])
    elif isinstance(k.sigma_c, list):
        vals = ", ".join(f"{v:.4g}" for v in k.sigma_c[:8]) + (f" {ELL}" if len(k.sigma_c) > 8 else "")
        rows.append([f"{SIGMA}_c", (f"[{vals}]  (vector-valued)", rc)])
    else:
        b = k.band
        if b:
            rows.append([f"{SIGMA}_c", (f"{result.x_name} = {b['sigma_c_display']}  {PM} {b['band_abs']:.3g}", rc)])
            rows.append(["resolution band", f"[{b['band_lo']:.4g}, {b['band_hi']:.4g}]  {DASH} half the local grid cell; "
                                            f"{b['significant_digits']} significant digits; NOT a confidence interval"])
            lo, hi = b["prominence_stable_range"]
            rows.append(["regime stable for", f"prominence r in [{lo:.3g}, {hi:.3g}]  (declared r = {k.min_prominence_ratio:g}; "
                                             f"octave window {b['convention_window'][0]:.3g}–{b['convention_window'][1]:.3g})"])
        else:
            rows.append([f"{SIGMA}_c", (f"{result.x_name} = {k.sigma_c:.4g}", rc)])
    if k.convention_stable is not None:
        rows.append(["stable over octave",
                     ("yes", C_GREEN) if k.convention_stable else
                     (f"NO {DASH} a reading that runs away under the convention screw is not a resolved scale", C_RED)])
    if k.gamma_O is not None:
        rows.append([f"{GAMMA}_O (SOC stability)",
                     (f"{k.gamma_O:.4g}" + (f"   LOW {DASH} flat peak, transition zone" if k.gamma_O_low else "   (healthy peak)"),
                      C_RED if k.gamma_O_low else C_GREEN)])
    rows.append([f"window / {RHO}{STAR}",
                 (f"{k.window} / {k.rho_star if k.rho_star is not None else DASH}   [{k.rho_star_source}]"
                  + (f"   {CHECK} falsifiable (analytic)" if k.falsifiable else f"   {WARN} exploratory"),
                  C_GREEN if k.falsifiable else C_RED)])
    if k.tau_bridge is not None:
        rows.append([f"{TAU}_bridge", (f"{k.tau_bridge:.4g}  = {SIGMA}_c/{RHO}{STAR}  {DASH} load-dominant read-out, NOT the relaxation time", C_RED)])
    if k.tau_abscissa is not None and k.tau_abscissa_verdict:
        rows.append([f"{TAU}_abscissa (certified)", (f"{k.tau_abscissa:.4g}  [{k.tau_abscissa_verdict['code']}]  selfadjoint={k.selfadjoint}", C_TEXT)])
        if k.window_readability:
            reb = f"; rel. rate-error bound {k.rate_error_bound:.3g}" if k.rate_error_bound is not None else ""
            rows.append(["window readability", (f"{k.window_readability['code']}{reb}", C_TEXT)])
    if result.tau_profile:
        tp = result.tau_profile
        t = tp.get("tau")
        res = tp.get("relative_residual")
        res_s = f"{res:.3g}" if res is not None and np.isfinite(res) else DASH
        if t is not None:
            txt = f"{t:.4g}  conditional on the declared profile; residual {res_s} <= {tp.get('max_residual')}; NOT certified"
        else:
            txt = f"refused [{tp.get('code')}]: residual {res_s}"
        rows.append([f"{TAU} (declared '{tp.get('declared_profile')}')", (txt, C_TEXT if t is not None else C_RED)])
    if result.replicate_ci:
        rci = result.replicate_ci
        if rci.get("ci_lo") is not None:
            rows.append(["replicate bootstrap CI",
                         f"[{rci['ci_lo']:.4g}, {rci['ci_hi']:.4g}] at nominal {rci.get('ci_level_nominal', 0.95):.0%}; "
                         f"{rci.get('n_replicates')} replicates; APPROXIMATE (validated ~90% coverage)"])
        else:
            rows.append(["replicate bootstrap CI", ("not resolved: " + str(rci.get("note", ""))[:80], C_RED)])
    if k.framework:
        rows.append(["framework", k.framework])
    if k.dial_shift:
        rows.append(["dial shift", f"{k.dial_shift:+.6g} (kernel needs {SIGMA} > 0; locations reported in original units)"])
    st = result.settings
    rows.append(["preprocessing", f"FUSE: {st.get('method_used', st.get('method'))} derivative, kernel_sigma = {st.get('kernel_sigma')} samples, "
                                  f"dial = {st.get('dial')}; declared scale-equivariant = {st.get('preprocessing_scale_equivariant')}"])
    return rows


def _stats_rows(result):
    c = result.components or {}
    return [
        ["stability score", (f"{result.score} / 100   {result.grade}"
                             + ("" if result.trusted else f"   (statistical layer only {DASH} verdict not OK)"),
                             _score_color(result.score) if result.trusted else C_GREY)],
        ["tipping point", f"{result.x_name} = {result.critical_x:.4g}"],
        ["bootstrap 95% CI", f"[{result.ci[0]:.4g}, {result.ci[1]:.4g}]  {DASH} percentile bootstrap over resampled (x, y) pairs; approximate"],
        ["sharpness k", f"{result.kappa:.2f}  (peak / mean of the sensitivity)"],
        ["permutation p", f"{result.p_value:.4f}  ({'significant' if result.p_value < 0.05 else 'not significant'} at 0.05; H0: no characteristic scale)"],
        ["safety margin", f"{result.safety_margin * 100:.0f}% of the parameter range"
                          + (f"  (current {result.x_name} = {result.current_x:.4g})" if result.current_x is not None else "")],
        ["score components", f"detection {c.get('detection')}  {DOT}  clarity {c.get('clarity')}  {DOT}  precision {c.get('precision')}  {DOT}  safety {c.get('safety')}"],
    ]


def _sweep_table(result):
    rows = result.sweep()
    proms = sorted({r["min_prominence_ratio"] for r in rows})
    mults = sorted({r["smoothing_multiplier"] for r in rows})
    ks = result.settings.get("kernel_sigma", 0.6)
    columns = ["prominence r"] + [f"smooth ×{m:g} ({SIGMA}={ks * m:g})" for m in mults]
    table = []
    for p in proms:
        row = [f"{p:g}"]
        for m in mults:
            hit = [r for r in rows if r["min_prominence_ratio"] == p and r["smoothing_multiplier"] == m]
            if not hit:
                row.append("")
                continue
            r = hit[0]
            v = r["verdict"]
            txt = f"{VERDICT_ABBR.get(v, v)} {DOT} {r['regime']}/{r['peaks']}"
            if r["regime"] == "I" and r["sigma_c"] is not None:
                txt += f" {DOT} {r['sigma_c_display']}"
            row.append((txt, VERDICT_COLOR.get(v, C_GREY)))
        table.append(row)
    return columns, table


VERDICT_ABBR = {"OK": "OK", "NOT_RESOLVABLE": "NOT_RES", "NOT_IDENTIFIED": "NOT_IDENT",
                "NOT_APPLICABLE": "NOT_APPL", "ERROR": "ERR"}


def _blindness_rows(result):
    bm = result.kernel.blindness or {}
    rows = []
    for L in bm.get("layers", []):
        rows.append([L.get("quantity", ""), str(L.get("layer_formula", "")), str(L.get("layer_reading", "")),
                     L.get("invariant_under", ""), L.get("trust", ""), ", ".join(L.get("convention_deps", ()) or ())])
    return rows


def _cite_rows(result, wrap=60):
    rows = []
    for c in result.kernel.citations:
        st = c["status"]
        col = C_GREEN if st == "PROVED" else (C_RED if st in ("GAP-KNOWN", "SUPERSEDED", "ARCHIVED", "UNDER-REPAIR") else C_YELLOW)
        lines = textwrap.wrap(c["reason"], width=wrap) or [""]
        rows.append([c["label"], c["rendered"].split(" (")[0], (st, col), lines[0]])
        for extra in lines[1:]:
            rows.append(["", "", "", (extra, C_DIM)])
    return rows


def _draw_sheet(fig, result):
    """Draw the sheet on `fig`; return (lowest y reached in axes fraction, axes height fraction)."""
    k = result.kernel
    W, H = fig.get_size_inches()
    fig.text(0.045, 1 - 0.30 / H, "FUSE report sheet", fontsize=16, fontweight="bold",
             color=C_TEXT, va="top")
    fig.text(0.045, 1 - 0.62 / H, _truncate(result.label, 70) + f"   {DASH}   {result.headline()}",
             fontsize=10, color=C_DIM, va="top")
    _verdict_badge(fig, result, y=1 - 0.30 / H, fontsize=10, dy=0.42 / H)

    ax_h_frac = 1 - (HEADER_IN + FOOTER_IN + 0.15) / H
    ax = fig.add_axes([0.045, (FOOTER_IN + 0.1) / H, 0.92, ax_h_frac])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rh = ROW_IN / (H * ax_h_frac)

    y = 1.0
    left_val_chars = _chars(ax, 0.50 * 0.74, 7.6)
    yl = _table(ax, 0.0, 0.50, y, "Reading  (sigma_c v6 kernel)", None,
                _reading_rows(result, wrap=left_val_chars), [0.26, 0.74], row_h=rh)
    yr = _table(ax, 0.52, 1.0, y, "Statistical layer  (FUSE)", None, _stats_rows(result),
                [0.26, 0.74], row_h=rh)
    cols, tab = _sweep_table(result)
    yr = _table(ax, 0.52, 1.0, yr, f"Convention sweep  {DASH}  verdict {DOT} regime/peaks {DOT} {SIGMA}_c",
                cols, tab, [0.16] + [0.84 / max(1, len(cols) - 1)] * (len(cols) - 1), row_h=rh, fs=7.0)
    stb = result.stability()
    tier_col = {"robust": C_GREEN, "conditional": C_YELLOW, "fragile": C_RED}.get(stb["tier"], C_GREY)
    ax.text(0.52, yr, "Stability range", fontsize=9, fontweight="bold", color=C_TEXT, va="top",
            transform=ax.transAxes)
    yr -= rh * 1.2
    yr = _para(ax, 0.52, 1.0, yr, stb["text"], max_lines=4, fs=7.6, color=tier_col, row_h=rh * 0.9)
    yr = _para(ax, 0.52, 1.0, yr, "What it says: " + stb["meaning"] + ". " + stb["caveat"],
               max_lines=10, row_h=rh * 0.9)
    yr -= rh * 0.3
    yr = _para(ax, 0.52, 1.0, yr, "Rows: the declared prominence convention. Columns: FUSE's smoothing "
                                  "decision (multiples of kernel_sigma). Cell: verdict (NOT_RES = "
                                  "NOT_RESOLVABLE, NOT_IDENT = NOT_IDENTIFIED, NOT_APPL = NOT_APPLICABLE) "
                                  f"{DOT} regime/peak count {DOT} {SIGMA}_c when scalar. A story that holds "
                                  "across the neighbourhood is a reading; one that holds in a single cell "
                                  "is a convention artefact.", max_lines=4, row_h=rh * 0.9)
    y = min(yl, yr) - rh * 0.3
    y = _table(ax, 0.0, 1.0, y, "Blindness map  (what this single-observable scan cannot see)",
               ["quantity", "formula layer", "reading layer", "invariant under", "trust", "depends on"],
               _blindness_rows(result), [0.11, 0.075, 0.075, 0.30, 0.28, 0.16], row_h=rh, fs=6.8)
    bm = k.blindness or {}
    y = _para(ax, 0.0, 1.0, y, "null cone: " + bm.get("null_cone_note", ""), max_lines=12, row_h=rh * 0.9)
    y -= rh * 0.3
    note_chars = _chars(ax, 0.56 * 0.47, 7.0)
    yl = _table(ax, 0.0, 0.56, y, "Theorem backing  (THEOREM_MAP labels with proof status)",
                ["label", "paper", "status", "register note"], _cite_rows(result, wrap=note_chars),
                [0.24, 0.12, 0.17, 0.47], row_h=rh, fs=7.0)
    ax.text(0.58, y, "Kernel notes", fontsize=9, fontweight="bold", color=C_TEXT, va="top",
            transform=ax.transAxes)
    yn = y - rh * 1.25
    for note in k.notes:
        yn = _para(ax, 0.58, 1.0, yn, f"{BULLET} " + note, max_lines=30, fs=7.0, row_h=rh * 0.85)
    y = min(yl, yn) - rh * 0.3
    y = _para(ax, 0.0, 1.0, y,
              f"The Parrot's Theorems, doi:{k.paper_doi}  {DOT}  sigma-c-framework {k.kernel_version}  {DOT}  "
              f"fusepoint {_fusepoint_version()}  {DOT}  settings: {result.settings}", max_lines=3, row_h=rh * 0.9)
    return y, ax_h_frac


def render_sheet(result, figsize=None):
    """The report sheet: tables for the reading, the statistics, the convention
    sweep, the blindness map and the theorem backing, plus the notes. The page
    height follows the content (two-pass layout) unless ``figsize`` is given."""
    if figsize is not None:
        fig = plt.figure(figsize=figsize, facecolor=C_BG)
        _draw_sheet(fig, result)
        _draw_footer(fig, height=FOOTER_IN / figsize[1])
        return fig
    probe = plt.figure(figsize=(14, 20), facecolor=C_BG)
    y_end, ax_h_frac = _draw_sheet(probe, result)
    used_in = (1.0 - y_end) * ax_h_frac * 20
    plt.close(probe)
    H = HEADER_IN + FOOTER_IN + 0.15 + used_in + 0.3
    H = float(np.clip(H, 5.0, 40.0))
    fig = plt.figure(figsize=(14, H), facecolor=C_BG)
    _draw_sheet(fig, result)
    _draw_footer(fig, height=FOOTER_IN / H)
    return fig


def _fusepoint_version():
    try:
        from fusepoint import __version__
        return __version__
    except Exception:  # pragma: no cover
        return "?"


# ---------------------------------------------------------------------------
# Comparison card (before / after)
# ---------------------------------------------------------------------------

def render_comparison_card(comp, figsize=(15, 9)):
    fig = plt.figure(figsize=figsize, facecolor=C_BG)
    b, a = comp.before, comp.after
    delta = comp.delta_score
    sign = "+" if delta >= 0 else ""
    dcol = C_GREEN if delta > 0 else (C_RED if delta < 0 else C_DIM)
    fig.text(0.5, 0.97, "FUSE comparison", ha="center", va="top", fontsize=18, fontweight="bold", color=C_TEXT)
    fig.text(0.5, 0.925, f"{b.score}  →  {a.score}   ({sign}{delta})", ha="center", va="top",
             fontsize=22, fontweight="bold", color=dcol)

    for r, x0 in ((b, 0.045), (a, 0.525)):
        k = r.kernel
        vc = VERDICT_COLOR.get(k.verdict, C_GREY)
        fig.text(x0, 0.865, _truncate(r.label, 40), fontsize=11, fontweight="bold", color=C_TEXT, va="top")
        fig.text(x0 + 0.43, 0.865, k.verdict, fontsize=9, fontweight="bold", color="white", ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=vc, edgecolor=vc))
        fig.text(x0, 0.835, f"regime {k.regime_roman} {DOT} {k.regime_label}  {DOT}  {SIGMA}_c = {k.sigma_c_display}"
                 + (f" {PM} {k.band['band_abs']:.2g}" if k.band else ""), fontsize=8.5, color=_regime_color(k), va="top")
        axg = fig.add_axes([x0, 0.53, 0.12, 0.27])
        _draw_gauge(axg, r.score, r.grade, trusted=r.trusted, compact=True)
        axo = fig.add_axes([x0 + 0.15, 0.55, 0.28, 0.26])
        _draw_observable(axo, r, compact=True)
        axc = fig.add_axes([x0 + 0.045, 0.24, 0.385, 0.22])
        _draw_sensitivity(axc, r)

    ax_rec = fig.add_axes([0.045, 0.075, 0.91, 0.11])
    ax_rec.axis("off")
    if delta > 0:
        summary = f"Improvement: +{delta} points. After: {a.recommendation}"
    elif delta < 0:
        summary = f"Regression: {delta} points. After: {a.recommendation}"
    else:
        summary = f"No change. {a.recommendation}"
    ax_rec.text(0.0, 1.0, "\n".join(textwrap.wrap(summary, width=175)[:3]), fontsize=8.5, color=C_TEXT,
                va="top", linespacing=1.4, transform=ax_rec.transAxes)
    _draw_footer(fig)
    return fig


# ---------------------------------------------------------------------------
# Scan table
# ---------------------------------------------------------------------------

def render_scan_table(results, title="FUSE scan", figsize=None):
    """One table over every scanned column: verdict, regime, sigma_c, score."""
    n = len(results)
    row_in = 0.26
    H = 0.75 + row_in * (n + 1) + 0.25 + FOOTER_IN if figsize is None else figsize[1]
    W = 14 if figsize is None else figsize[0]
    fig = plt.figure(figsize=(W, H), facecolor=C_BG)
    fig.text(0.045, 1 - 0.22 / H, title, fontsize=15, fontweight="bold", color=C_TEXT, va="top")
    ax_h = 1 - (0.75 + FOOTER_IN + 0.15) / H
    ax = fig.add_axes([0.045, (FOOTER_IN + 0.1) / H, 0.92, ax_h])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rows = []
    for r in results:
        k = r.kernel
        vc = VERDICT_COLOR.get(k.verdict, C_GREY)
        rows.append([
            _truncate(r.y_name, 26), (k.verdict, vc), f"{k.regime_roman} / {k.peak_count}",
            k.sigma_c_display + (f" {PM} {k.band['band_abs']:.2g}" if k.band else ""),
            (f"{k.gamma_O:.3g}" if k.gamma_O is not None else DASH),
            (f"{r.score}  {r.grade}", _score_color(r.score) if r.trusted else C_GREY),
            f"{r.critical_x:.4g}", f"{r.p_value:.3f}", f"{r.kappa:.1f}",
        ])
    rh = row_in / (H * ax_h)
    _table(ax, 0.0, 1.0, 1.0, None,
           ["column", "verdict", "regime / peaks", f"{SIGMA}_c {PM} band", f"{GAMMA}_O", "score", "tipping pt", "p", "k"],
           rows, [0.20, 0.13, 0.10, 0.17, 0.08, 0.13, 0.09, 0.05, 0.05], row_h=rh, fs=8)
    _draw_footer(fig, height=FOOTER_IN / H)
    return fig


__all__ = ["render_card", "render_sheet", "render_comparison_card", "render_scan_table",
           "generate_recommendation", "VERDICT_COLOR", "REGIME_COLOR"]
