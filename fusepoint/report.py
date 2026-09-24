"""
Markdown report — the sheet as text tables (for notebooks, issues, docs).
"""
from __future__ import annotations

from typing import List

import numpy as np

from fusepoint.kernel import VERDICT_PLAIN


def _md_table(columns: List[str], rows: List[List[str]]) -> str:
    def esc(s):
        return str(s).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(esc(c) for c in columns) + " |",
           "|" + "|".join("---" for _ in columns) + "|"]
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def markdown_report(result) -> str:
    k = result.kernel
    L: List[str] = []
    L.append(f"# FUSE report: {result.label}")
    L.append("")
    L.append(f"**Verdict: {k.verdict}** — {VERDICT_PLAIN.get(k.verdict, '')}.  ")
    L.append(f"{k.reason}")
    if k.remediation:
        L.append(f"  To identify, supply: {k.remediation}")
    L.append("")
    L.append(f"**{result.headline()}**")
    L.append("")

    # Reading
    rows = [["regime", f"{k.regime_roman} · {k.regime_label} ({k.peak_count} resolved peak(s), r = {k.min_prominence_ratio:g})"]]
    if k.sigma_c is None:
        rows.append(["σ_c", "⊥ (no interior maximum)"])
    elif isinstance(k.sigma_c, list):
        rows.append(["σ_c", "[" + ", ".join(f"{v:.4g}" for v in k.sigma_c) + "] (vector-valued)"])
    else:
        b = k.band
        if b:
            lo, hi = b["prominence_stable_range"]
            rows.append(["σ_c", f"{result.x_name} = {b['sigma_c_display']} ± {b['band_abs']:.3g} (resolution band, NOT a CI; {b['significant_digits']} sig. digits)"])
            rows.append(["regime stable for", f"prominence r in [{lo:.3g}, {hi:.3g}]"])
        else:
            rows.append(["σ_c", f"{result.x_name} = {k.sigma_c:.4g}"])
    if k.convention_stable is not None:
        rows.append(["stable over declared octave", "yes" if k.convention_stable else "NO"])
    if k.gamma_O is not None:
        rows.append(["γ_O (SOC)", f"{k.gamma_O:.4g}" + (" (LOW — transition zone)" if k.gamma_O_low else "")])
    rows.append(["window / ρ⋆", f"{k.window} / {k.rho_star} [{k.rho_star_source}]" + (" — falsifiable" if k.falsifiable else " — exploratory")])
    if k.tau_bridge is not None:
        rows.append(["τ_bridge", f"{k.tau_bridge:.4g} (load-dominant read-out, NOT the relaxation time)"])
    if k.tau_abscissa is not None and k.tau_abscissa_verdict:
        rows.append(["τ_abscissa (certified)", f"{k.tau_abscissa:.4g} [{k.tau_abscissa_verdict['code']}]"])
        if k.window_readability:
            rows.append(["window readability", k.window_readability["code"]])
    if result.tau_profile:
        tp = result.tau_profile
        t = tp.get("tau")
        rows.append([f"τ (declared '{tp.get('declared_profile')}')",
                     (f"{t:.4g} conditional; residual {tp.get('relative_residual'):.3g}" if t is not None else f"refused [{tp.get('code')}]")])
    if result.replicate_ci and result.replicate_ci.get("ci_lo") is not None:
        r = result.replicate_ci
        rows.append(["replicate bootstrap CI", f"[{r['ci_lo']:.4g}, {r['ci_hi']:.4g}] (approximate)"])
    if k.dial_shift:
        rows.append(["dial shift", f"{k.dial_shift:+.6g}"])
    L.append("## Reading (sigma_c v6 kernel)")
    L.append("")
    L.append(_md_table(["quantity", "value"], rows))
    L.append("")

    # Statistics
    L.append("## Statistical layer (FUSE)")
    L.append("")
    L.append(_md_table(["quantity", "value"], [
        ["stability score", f"{result.score} / 100 {result.grade}" + ("" if result.trusted else " (verdict not OK)")],
        ["tipping point", f"{result.x_name} = {result.critical_x:.4g}"],
        ["bootstrap 95% CI", f"[{result.ci[0]:.4g}, {result.ci[1]:.4g}] (approximate)"],
        ["sharpness k", f"{result.kappa:.2f}"],
        ["permutation p", f"{result.p_value:.4f}"],
        ["safety margin", f"{result.safety_margin * 100:.0f}%"],
    ]))
    L.append("")

    # Sweep
    sw = result.sweep()
    proms = sorted({r["min_prominence_ratio"] for r in sw})
    mults = sorted({r["smoothing_multiplier"] for r in sw})
    cols = ["prominence r"] + [f"smooth ×{m:g}" for m in mults]
    trows = []
    for p in proms:
        row = [f"{p:g}"]
        for m in mults:
            hit = [r for r in sw if r["min_prominence_ratio"] == p and r["smoothing_multiplier"] == m]
            row.append(f"{hit[0]['verdict']} · {hit[0]['regime']}/{hit[0]['peaks']} · {hit[0]['sigma_c_display']}" if hit else "")
        trows.append(row)
    L.append("## Convention sweep")
    L.append("")
    L.append(_md_table(cols, trows))
    L.append("")
    stb = result.stability()
    L.append(f"**Stability range — {stb['tier'].upper()}.** {stb['text']}  ")
    L.append(f"*{stb['meaning']}.* {stb['caveat']}")
    L.append("")

    # Blindness
    bm = k.blindness or {}
    L.append("## Blindness map")
    L.append("")
    L.append(_md_table(["quantity", "formula layer", "reading layer", "invariant under", "trust", "depends on"],
                       [[x.get("quantity"), x.get("layer_formula"), x.get("layer_reading"), x.get("invariant_under"),
                         x.get("trust"), ", ".join(x.get("convention_deps", ()) or ())] for x in bm.get("layers", [])]))
    L.append("")
    L.append(f"Null cone: {bm.get('null_cone_note', '')}")
    L.append("")

    # Citations
    L.append("## Theorem backing")
    L.append("")
    L.append(_md_table(["label", "paper", "status", "register note"],
                       [[c["label"], c["rendered"].split(" [")[0], c["status"], c["reason"]] for c in k.citations]))
    L.append("")
    if k.notes:
        L.append("## Kernel notes")
        L.append("")
        for n in k.notes:
            L.append(f"- {n}")
        L.append("")
    L.append(f"*The Parrot's Theorems, doi:{k.paper_doi} · sigma-c-framework {k.kernel_version} · settings: {result.settings}*")
    return "\n".join(L)


__all__ = ["markdown_report"]
