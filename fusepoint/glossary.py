"""
Glossary — every symbol, value and colour that appears on a FUSE card or sheet,
explained in plain words. Used by the web UI (sidebar + expander) and available
as ``fusepoint.glossary.markdown()`` for docs.
"""
from __future__ import annotations

SECTIONS = [
    ("The verdict (top right; read it before any number)", [
        ("OK", "the reading stands under the declared conventions. Quote sigma_c with its resolution band."),
        ("NOT_RESOLVABLE", "the data cannot resolve a scale under these conventions: too many bumps (more than "
                           "max_resolved_peaks), a monotone response with no interior peak, or a peak count that "
                           "flips within an octave of the prominence convention. Smooth (a recorded decision), "
                           "raise the prominence, widen the sweep; read the convention sweep."),
        ("NOT_APPLICABLE", "a precondition of the method is violated for this input, e.g. preprocessing that "
                           "carries an absolute scale. The reading is exploratory only."),
        ("NOT_IDENTIFIED", "something from you is missing and the verdict names it: an observable that actually "
                           "varies with the dial, or (for tau) an operator, a verified spectrum or a second probe."),
        ("verdict reason / remediation", "the kernel's own sentence for the verdict, and, for NOT_IDENTIFIED, "
                                         "the exact input that would lift it."),
    ]),
    ("Regime line (under the title)", [
        ("REGIME I - single mode (blue)", "one resolved sensitivity peak: one scale. sigma_c is a number."),
        ("REGIME II - multi-mode (amber)", "two or more resolved peaks: several scales. sigma_c is a list; nothing is averaged."),
        ("REGIME III - no interior scale (grey)", "no interior peak: a monotone or flat response. sigma_c is the "
                                                  "bottom symbol (an upside-down T), a positive answer, not a failure."),
        ("operational floor (purple)", "the candidate peak is below the declared signal/noise floor eta_O; "
                                       "operationally treated as regime III."),
        ("resolved peaks (r = ...)", "how many bumps counted as peaks under the declared prominence r: a bump "
                                     "counts only if it rises to at least r times the tallest one."),
        ("peaks within 3 grid cells", "the kernel counts strict local maxima; on a noisy broad top two maxima a "
                                      "few samples apart are counted as two scales. FUSE keeps the kernel's "
                                      "list but says so in the recommendation: read such a group as one "
                                      "scale with a flat top, smooth a little more or raise the prominence."),
    ]),
    ("Kernel reading column", [
        ("sigma_c", "the dial value where the observable reacts most sharply: the peak of the sensitivity. "
                    "A location read under a declared convention, not a fitted parameter and not the optimum."),
        ("+/- (resolution band)", "half the local grid cell around the peak: the finest step the ruler can tell "
                                  "apart here. It is NOT a confidence interval and NOT a sampling error bar."),
        ("sig. digits", "the number of digits it is honest to print, coupled to the band. More digits would be false precision."),
        ("regime holds for r in [a, b]", "the range of the prominence convention over which the regime (I/II/III) "
                                         "does not change, computed from this observable."),
        ("stable over octave", "is the peak count unchanged across r in [r/2, 2r]? This is the kernel's gate for OK. "
                               "NO means the reading runs away under the convention screw and is refused."),
        ("gamma_O (SOC)", "a stability indicator of the peak (strict second-order condition): higher is a cleaner, "
                          "sharper peak. Below 0.1 (a declared convention) the peak is flat and the reading sits "
                          "in a transition zone. Its magnitude depends on the dial parametrisation; only the flag matters."),
        ("rho-star / window", "the probe window you chose (bare, gamma2, gamma3, exponential, log_gaussian) and its "
                              "analytic profile constant rho-star. Two windows read different sigma_c on the same "
                              "system; dividing by rho-star removes that convention factor."),
        ("FALSIFIABLE (analytic rho-star)", "green badge: rho-star is analytic, so the reading can be checked and "
                                            "refuted. The red 'exploratory' badge means a constant was fitted or "
                                            "the preprocessing was declared non-equivariant."),
        ("tau_bridge (red)", "sigma_c / rho-star, the load-dominant read-out. It reads the most susceptible mode, "
                             "which is the slowest one only under a special condition. NOT a certified relaxation "
                             "time; withheld on a shifted dial."),
        ("tau_abscissa + window read?", "only on the certified route (an operator or spectrum was supplied): the "
                                        "certified relaxation time -T*/log(lambda_2) with two verdicts, 'is tau a "
                                        "property of the operator' and 'is the rate readable in this window'."),
        ("tau (exponential / debye)", "a CONDITIONAL tau from a profile you declared; the residual says how well the "
                                      "declared single-mode shape fits. Not certified."),
        ("framework", "the transfer-operator setting you declared (e.g. reversible_markov), if any."),
    ]),
    ("Observable panel (top middle)", [
        ("blue curve", "your observable against the dial, after deduplication of repeated dial values."),
        ("dashed vertical line(s)", "the kernel's sigma_c (one per resolved peak). Grey when the verdict is not OK."),
        ("shaded band around the line", "the resolution band (see above)."),
        ("light red band", "the bootstrap CI of the statistical layer (approximate; shown only for a single scale)."),
        ("green dot", "your current operating point, if you gave one."),
    ]),
    ("Sensitivity panel (bottom middle)", [
        ("purple curve", "the sensitivity chi: |dy/dx| on a linear dial or |x dy/dx| on a log dial, after your "
                         "declared smoothing (kernel_sigma). Where it peaks is where 'something happens'."),
        ("dotted line 'prominence r'", "the counting threshold r times the tallest peak; bumps below it are not peaks."),
        ("k = ...", "sharpness: peak of the sensitivity divided by its mean."),
    ]),
    ("Statistical layer column (FUSE)", [
        ("stability score / grade", "0-100 from four parts: detection (permutation p-value, 40%), clarity (sharpness "
                                    "k, 20%), precision (bootstrap CI width, 15%), safety (distance of the operating "
                                    "point from the tipping point, 25%). Grades: STABLE 85+, MODERATE 60-84, "
                                    "WARNING 35-59, CRITICAL below 35. Greyed out when the verdict is not OK."),
        ("tipping point", "the grid point where the sensitivity is largest (the statistical layer's location)."),
        ("bootstrap CI (approx.)", "a percentile bootstrap over resampled (x, y) pairs. A statistical statement, "
                                   "approximate; a peak-location bootstrap tends to under-cover."),
        ("sharpness k", "peak / mean of the sensitivity: a cliff scores high, a gentle slope low."),
        ("permutation p", "probability that shuffling the observable produces a sharpness at least this large. "
                          "Below 0.05 the sharpness is unlikely to be noise. A broad but real scale can have a high p."),
        ("safety margin", "distance between your operating point (or the first dial value) and the tipping point, "
                          "as a fraction of the dial range."),
    ]),
    ("Report sheet tables", [
        ("convention sweep", "the same curve re-read under a grid of conventions: rows are the prominence r, "
                             "columns are multiples of your smoothing. Each cell: verdict (NOT_RES, NOT_IDENT, "
                             "NOT_APPL abbreviate the codes), regime/peak count, and sigma_c when it is a single "
                             "number. A story that holds across the neighbourhood is a reading."),
        ("blindness map", "what a single-observable scan cannot see. 'formula layer' is how a quantity is built "
                          "(1 counts, 2 rates, 3 locations); 'reading layer' is what it is worth once conventions "
                          "enter; 'invariant under' says which re-labelings of the dial leave it unchanged; "
                          "'trust' ranks it; 'depends on' lists the conventions it rides on."),
        ("null cone", "the hard edge: a degree of freedom that neither turns with the dial nor shows up in this "
                      "observable is invisible to this pairing, and no reprocessing recovers it. Only a new "
                      "instrument (a second observable or the dial-free channel) does."),
        ("theorem backing / status", "the paper labels each output rests on, with the kernel register's proof "
                                     "status: PROVED (checked, renders nothing extra), PUBLISHED / PREPRINT (stated "
                                     "elsewhere, not re-derived), REVIEW-CLEAN (cold reads clean, not yet certified), "
                                     "GAP-KNOWN / UNDER-REPAIR (a located gap), SUPERSEDED / ARCHIVED (no longer a "
                                     "live theorem), NO-REGISTER-ENTRY (nobody looked yet; unlisted, not disproven)."),
        ("kernel notes", "the kernel's own diagnostics for this reading, verbatim."),
        ("stability range", "derived from the sweep: the largest set of OK cells whose sigma_c agree within "
                            "one grid cell, with the smoothing and prominence range they cover. ROBUST: at "
                            "least two thirds of the cells agree. CONDITIONAL: a cluster of three or more "
                            "cells agrees, the rest refuses - report the range with the number. FRAGILE: "
                            "fewer than three cells agree - do not quote a scale from this sweep. It is a "
                            "coverage count over a fixed grid of declared conventions: not a probability, "
                            "not a confidence interval, silent about sampling noise and about conventions "
                            "outside the grid. A setting chosen because it produced OK must be reported "
                            "together with this range."),
    ]),
    ("Conventions you declared (sidebar; recorded in every export)", [
        ("min_prominence_ratio", "the counting threshold r (default 0.10)."),
        ("kernel_sigma", "smoothing width in samples. Scales the Gaussian kernel and the Savitzky-Golay window. "
                         "Your decision, recorded and swept; the kernel never smooths silently."),
        ("max_resolved_peaks", "more resolved peaks than this is read as noise (default 5)."),
        ("window", "the probe shape that fixes rho-star; it does not smooth."),
        ("dial convention", "linear: chi = |dy/dx|. log: chi = |x dy/dx| (the kernel's native definition; positive "
                            "dial). auto picks log for a geometric grid."),
        ("derivative", "gaussian or savgol; auto picks by data size and noise and records the choice."),
        ("dial shift", "dials with zero or negative values are shifted before the kernel call (it needs a positive "
                       "dial for its log-domain operations); the shift is recorded and every location is reported "
                       "in your units."),
    ]),
]


def markdown(sections=SECTIONS) -> str:
    out = []
    for title, entries in sections:
        out.append(f"#### {title}")
        out.append("")
        for term, expl in entries:
            out.append(f"- **{term}** — {expl}")
        out.append("")
    return "\n".join(out)


def as_dict() -> dict:
    return {title: dict(entries) for title, entries in SECTIONS}


CSS = """
<style>
.fg { font-size: .84rem; line-height: 1.42; }
.fg h5 { font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: #60a5fa;
         margin: 1.1rem 0 .45rem 0; font-weight: 700; }
.fg h5:first-child { margin-top: .2rem; }
.fg dl { margin: 0; }
.fg dt { font-weight: 700; color: #e5e7eb; margin: .55rem 0 .1rem 0; }
.fg dd { margin: 0 0 .15rem 0; color: #9ca3af; font-size: .8rem; }
.fg.cols { column-count: 2; column-gap: 2.2rem; }
.fg.cols h5 { break-after: avoid; }
.fg.cols dl { break-inside: avoid; }
</style>
"""


def html(sections=SECTIONS, columns=False) -> str:
    """The glossary as a styled definition list (dark-theme colours)."""
    import html as _h
    out = [CSS, f'<div class="fg{" cols" if columns else ""}">']
    for title, entries in sections:
        out.append(f"<h5>{_h.escape(title)}</h5><dl>")
        for term, expl in entries:
            out.append(f"<dt>{_h.escape(term)}</dt><dd>{_h.escape(expl)}</dd>")
        out.append("</dl>")
    out.append("</div>")
    return "".join(out)


__all__ = ["SECTIONS", "markdown", "html", "as_dict"]
