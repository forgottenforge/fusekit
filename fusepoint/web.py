"""
FUSE web app — the graphical front end of the sigma_c v6 kernel.

Run locally:
    fuse-ui                        (installed script)
    python -m streamlit run fusepoint/web.py

The Hugging Face Space imports ``main()`` from this module. The layout keeps
to the pattern proven to render inside the HF iframe: no nested st.columns
(rows of columns only at the top level), no st.spinner, number inputs with a
default, cards as PNG bytes via st.image.
"""
from __future__ import annotations

import base64
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

import fusepoint
from fusepoint import analyze, scan, scan_table
from fusepoint.card import render_card, render_scan_table, render_sheet
from fusepoint.kernel import VERDICT_PLAIN, two_probe
from fusepoint.parsers import detect_x_column, parse_json

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
PAPER_DOI = fusepoint.__paper_doi__

VERDICT_EMOJI = {"OK": "\U0001f7e2", "NOT_RESOLVABLE": "\U0001f7e0",
                 "NOT_IDENTIFIED": "\U0001f535", "NOT_APPLICABLE": "\U0001f534"}
GRADE_EMOJI = {"STABLE": "\U0001f7e2", "MODERATE": "\U0001f7e1", "WARNING": "\U0001f7e0",
               "CRITICAL": "\U0001f534"}

WINDOWS = ["bare", "gamma2", "gamma3", "exponential", "log_gaussian"]

DEMO_NAMES = [
    "Server Load Test",
    "ML Training Stability",
    "Quantum Phase Transition",
    "Fusion Reactor Erosion",
    "Chemistry — Reaction Kinetics",
    "Biology — Cytotoxicity",
    "Coffee cooling (log dial, decay)",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _b64(name):
    p = os.path.join(_ASSETS, name)
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _fig_png(fig, dpi=150):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    return buf.getvalue()


def _demo_frame(name):
    rng = np.random.default_rng(42)
    if name == "Server Load Test":
        rq = np.linspace(100, 10000, 100)
        return pd.DataFrame({
            "concurrent_requests": rq,
            "response_time_ms": 10 + 50 / (1 - np.clip(rq / 7500, 0, 0.98)) + rng.normal(0, 5, 100),
            "cpu_percent": 5 + 90 / (1 + np.exp(-0.002 * (rq - 6000))) + rng.normal(0, 2, 100),
            "memory_mb": 20 + 0.005 * rq + rng.normal(0, 3, 100),
            "error_rate": np.clip(0.1 + 50 / (1 + np.exp(-0.003 * (rq - 8000))) + rng.normal(0, 0.5, 100), 0, None),
        })
    if name == "ML Training Stability":
        lr = np.linspace(0.001, 0.1, 100)
        return pd.DataFrame({
            "learning_rate": lr,
            "gradient_norm": 1.0 + 50 / (1 + np.exp(-200 * (lr - 0.052))) + rng.normal(0, 0.3, 100),
            "training_loss": 0.1 + 0.8 / (1 + np.exp(-180 * (lr - 0.055))) + rng.normal(0, 0.015, 100),
            "validation_accuracy": np.clip(0.95 - 0.6 / (1 + np.exp(-180 * (lr - 0.054))) + rng.normal(0, 0.01, 100), 0, 1),
        })
    if name == "Quantum Phase Transition":
        B = np.linspace(0.5, 4.0, 80)
        return pd.DataFrame({
            "magnetic_field_T": B,
            "entanglement_entropy": 0.2 + 3.0 / (1 + np.exp(-8 * (B - 2.3))) + rng.normal(0, 0.1, 80),
            "magnetization": np.clip(1.0 - 0.9 / (1 + np.exp(-10 * (B - 2.3))) + rng.normal(0, 0.05, 80), 0, 1),
            "susceptibility_chi": 0.5 + 8.0 / (1 + np.exp(-6 * (B - 2.35))) + rng.normal(0, 0.2, 80),
        })
    if name == "Fusion Reactor Erosion":
        t = np.linspace(400, 1600, 100)
        return pd.DataFrame({
            "plasma_temperature_C": t,
            "erosion_rate_um_per_pulse": 0.5 + 20.0 / (1 + np.exp(-0.03 * (t - 1180))) + rng.normal(0, 0.3, 100),
            "surface_roughness_nm": 5.0 + 40.0 / (1 + np.exp(-0.025 * (t - 1200))) + rng.normal(0, 1.0, 100),
            "deuterium_retention": 0.1 + 2.0 / (1 + np.exp(-0.02 * (t - 1100))) + rng.normal(0, 0.05, 100),
        })
    if name.startswith("Chemistry"):
        t = np.linspace(20, 200, 100)
        return pd.DataFrame({
            "temperature_C": t,
            "reaction_rate_mol_s": 0.01 + 5.0 / (1 + np.exp(-0.15 * (t - 150))) + rng.normal(0, 0.06, 100),
            "yield_percent": np.clip(95 - 60 / (1 + np.exp(-0.12 * (t - 155))) + rng.normal(0, 1.5, 100), 0, 100),
            "viscosity_mPas": 100 - 80 / (1 + np.exp(-0.1 * (t - 80))) + rng.normal(0, 2, 100),
        })
    if name.startswith("Biology"):
        d = np.linspace(0, 100, 80)
        return pd.DataFrame({
            "dose_mg_L": d,
            "cell_survival_pct": np.clip(100 - 90 / (1 + np.exp(-0.2 * (d - 42))) + rng.normal(0, 2, 80), 0, 100),
            "biomarker_level": 1.0 + 8.0 / (1 + np.exp(-0.15 * (d - 45))) + rng.normal(0, 0.2, 80),
            "inflammation_index": 0.5 + 4.0 / (1 + np.exp(-0.2 * (d - 35))) + rng.normal(0, 0.15, 80),
        })
    s = np.geomspace(0.1, 100, 200)
    return pd.DataFrame({
        "time_min": s,
        "temperature_difference_K": 60 * np.exp(-s / 5.0),
        "two_channel_signal": 0.6 * np.exp(-s / 0.5) + 0.4 * np.exp(-s / 25.0),
    })


def _settings_from_sidebar():
    st.sidebar.markdown("### Reading conventions")
    st.sidebar.caption("Every knob here is a *declared* convention. It is recorded on the card "
                       "and swept on the sheet.")
    prominence = st.sidebar.slider("min_prominence_ratio (a bump counts as a peak above this fraction of the max)",
                                   0.02, 0.60, 0.10, 0.01)
    kernel_sigma = st.sidebar.slider("smoothing kernel_sigma (samples)", 0.3, 6.0, 0.6, 0.1)
    max_peaks = st.sidebar.slider("max_resolved_peaks (more is read as noise)", 1, 12, 5, 1)
    window = st.sidebar.selectbox("window (probe shape, fixes rho★)", WINDOWS, index=0)
    dial = st.sidebar.selectbox("dial convention", ["auto", "linear", "log"], index=0,
                                help="linear: chi = |dy/dx|. log: chi = |x dy/dx| (kernel-native, positive dial). "
                                     "auto picks log for a geometric grid.")
    method = st.sidebar.selectbox("derivative", ["auto", "gaussian", "savgol"], index=0)
    st.sidebar.markdown("### Statistical layer")
    quality = st.sidebar.radio("bootstrap / permutation", ["fast (300 / 500)", "full (1000 / 2000)"], index=0)
    n_boot, n_perm = (300, 500) if quality.startswith("fast") else (1000, 2000)
    st.sidebar.markdown("### Optional declarations")
    profile = st.sidebar.selectbox("declared single-mode profile (conditional tau)",
                                   ["none", "exponential", "debye"], index=0)
    st.sidebar.caption(f"fusepoint {fusepoint.__version__} · sigma-c-framework {fusepoint.__kernel_version__}")
    st.sidebar.markdown("### Glossary")
    st.sidebar.caption("Every symbol, value and colour on the cards, explained. Pick a section; it stays open while you read.")
    from fusepoint import glossary
    titles = ["(hidden)"] + [t for t, _ in glossary.SECTIONS]
    pick = st.sidebar.selectbox("section", titles, index=0, label_visibility="collapsed")
    if pick != "(hidden)":
        sec = [(t, e) for t, e in glossary.SECTIONS if t == pick]
        st.sidebar.markdown(glossary.html(sec), unsafe_allow_html=True)
    return dict(min_prominence_ratio=float(prominence), kernel_sigma=float(kernel_sigma),
                max_resolved_peaks=int(max_peaks), window=window, dial=dial, method=method,
                n_boot=n_boot, n_perm=n_perm, profile=None if profile == "none" else profile)


@st.cache_data(show_spinner=False)
def _scan_cached(df_csv, x_col, settings_json):
    s = json.loads(settings_json)
    df = pd.read_csv(io.StringIO(df_csv))
    results = scan(df, x=x_col, **s)
    table = scan_table(results)
    png = _fig_png(render_scan_table(results, title="FUSE scan"), dpi=130)
    return table, png


@st.cache_data(show_spinner=False)
def _full_cached(df_csv, x_col, y_col, current_x, settings_json):
    """All artifacts for one column at once (result objects are not cached)."""
    s = json.loads(settings_json)
    df = pd.read_csv(io.StringIO(df_csv))
    from fusepoint.core import _col_to_label
    r = analyze(df, x=x_col, y=y_col, current_x=current_x, label=_col_to_label(y_col), **s)
    return {
        "headline": r.headline(),
        "verdict": r.verdict,
        "verdict_plain": r.verdict_plain,
        "reason": r.verdict_reason,
        "remediation": r.verdict_remediation,
        "recommendation": r.recommendation,
        "summary": r.summary(),
        "score": r.score,
        "grade": r.grade,
        "regime": r.kernel.regime_roman,
        "sigma_c_display": r.sigma_c_display,
        "card_png": _fig_png(render_card(r), dpi=150),
        "sheet_png": _fig_png(render_sheet(r), dpi=140),
        "json": r.to_json(include_sweep=True),
        "markdown": r.to_markdown(),
        "sweep": r.sweep_table(),
        "trusted": r.trusted,
        "stability": r.stability(),
        "notes": list(r.kernel.notes),
        "citations": list(r.kernel.citations),
        "blindness_text": r.kernel.blindness_text,
        "settings": dict(r.settings),
    }


@st.cache_data(show_spinner=False)
def _hero_png(current_x, settings_json):
    s = json.loads(settings_json)
    s.update(n_boot=200, n_perm=400)
    rq = np.linspace(100, 10000, 100)
    lat = 10 + 50 / (1 - np.clip(rq / 7500, 0, 0.98)) + np.random.default_rng(7).normal(0, 5, 100)
    r = analyze(rq, lat, current_x=current_x, x_name="Concurrent Requests",
                y_name="Response Time (ms)", label="Server Load Test", **s)
    return _fig_png(render_card(r), dpi=110), r.headline()


def _conventions_line(settings):
    return (f"reading under: prominence r = {settings['min_prominence_ratio']:g} · "
            f"kernel_sigma = {settings['kernel_sigma']:g} · max peaks = {settings['max_resolved_peaks']} · "
            f"window = {settings['window']} · dial = {settings['dial']} · derivative = {settings['method']} · "
            f"bootstrap/permutation = {settings['n_boot']}/{settings['n_perm']}"
            + (f" · declared profile = {settings['profile']}" if settings.get("profile") else "")
            + "  —  change a slider on the left and this re-reads")


@st.cache_data(show_spinner=False)
def _showcase_pngs():
    rng = np.random.default_rng(42)
    out = []
    B = np.linspace(0.5, 4.0, 80)
    ent = 0.2 + 3.0 / (1 + np.exp(-8 * (B - 2.3))) + rng.normal(0, 0.1, 80)
    out.append(analyze(B, ent, current_x=1.9, x_name="Magnetic Field (T)", y_name="Entanglement Entropy",
                       label="Quantum Phase Transition", kernel_sigma=2.0, n_boot=200, n_perm=400))
    x = np.linspace(0, 1, 80)
    out.append(analyze(x, rng.normal(5, 1, 80), x_name="Parameter", y_name="Random signal",
                       label="Pure noise — the kernel refuses", n_boot=200, n_perm=400))
    s = np.geomspace(0.1, 100, 200)
    out.append(analyze(s, 0.6 * np.exp(-s / 0.5) + 0.4 * np.exp(-s / 25.0), x_name="time", y_name="signal",
                       label="Two relaxation channels — regime II", n_boot=200, n_perm=400))
    return [(_fig_png(render_card(r), dpi=90), r.headline()) for r in out]


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="FUSE — verdict first", page_icon="\U0001f4ca", layout="wide")
    st.markdown("""
    <style>
      html { overflow-y: scroll !important; scrollbar-gutter: stable; }
      .block-container { padding-top: 2.4rem; padding-bottom: 1.5rem; }
      [data-testid="stImage"] img { display:block; width:100%; }
      *, *::before, *::after { animation-duration: 0s !important; transition-duration: 0s !important; }
      .vp { border-left: 4px solid var(--c, #3b82f6); padding: .9rem 1.1rem; border-radius: 0 8px 8px 0;
            background: rgba(59,130,246,.05); min-height: 118px; }
      .vp .tag { font-size:.65rem; text-transform:uppercase; letter-spacing:.14em; font-weight:700; color:var(--c,#3b82f6); }
      .vp .head { font-size:1.02rem; font-weight:600; margin:.25rem 0; }
      .vp .body { font-size:.82rem; color:#9ca3af; line-height:1.5; }
      .verdict { display:inline-block; padding:.35rem .8rem; border-radius:8px; color:white; font-weight:700; }
      .rp { border-left: 5px solid var(--c,#6b7280); background: rgba(255,255,255,.03); border-radius: 0 10px 10px 0;
            padding: .9rem 1.1rem .8rem 1.1rem; margin: .4rem 0 .9rem 0; }
      .rp .g { display:grid; grid-template-columns: 15rem 1fr; column-gap: 1.1rem; row-gap: .25rem; align-items:start; }
      .rp .badge { display:inline-block; width:100%; box-sizing:border-box; text-align:center; padding:.42rem .6rem;
                   border-radius:8px; color:white; font-weight:700; letter-spacing:.02em; font-size:.9rem; }
      .rp .lead { font-size:1.08rem; font-weight:700; color:#e5e7eb; line-height:1.35; padding-top:.15rem; }
      .rp .txt { color:#e5e7eb; font-size:.95rem; line-height:1.4; padding-top:.2rem; }
      .rp .sub { color:#9ca3af; font-size:.82rem; line-height:1.45; padding-bottom:.35rem; }
      .rp .gap { height:.35rem; }
      .rp .conv { color:#6b7280; font-size:.78rem; margin-top:.6rem; grid-column: 1 / -1; }
    </style>
    """, unsafe_allow_html=True)

    settings = _settings_from_sidebar()
    settings_json = json.dumps(settings, sort_keys=True)

    # header ---------------------------------------------------------------
    h1, h2 = st.columns([4, 1])
    with h1:
        st.image(os.path.join(_ASSETS, "fuse_logo.png"), width=170)
    with h2:
        ff = _b64("ff.png")
        if ff:
            st.markdown(f'<a href="https://forgottenforge.xyz" target="_blank"><img src="data:image/png;base64,{ff}" '
                        f'width="96" style="border-radius:8px; float:right;" /></a>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:1.35rem; font-weight:700; margin-bottom:.1rem;">'
        'Find where your system breaks — and get told whether the reading can be trusted.</p>'
        '<p style="font-size:.93rem; color:#9ca3af; margin-top:0;">'
        'Every card leads with the 4-code verdict of the <b>sigma_c v6</b> disciplined-reader kernel '
        '(OK / NOT_RESOLVABLE / NOT_APPLICABLE / NOT_IDENTIFIED), a resolution band that is not a fabricated '
        'error bar, and a blindness map. The statistical stability score follows. '
        f'Based on <a href="https://doi.org/{PAPER_DOI}" target="_blank" style="color:#60a5fa;">'
        f'The Parrot\'s Theorems (Zenodo, 2026)</a> and '
        '<a href="https://doi.org/10.1116/5.0312410" target="_blank" style="color:#60a5fa;">'
        'AVS Quantum Sci. 8, 013804 (2026)</a>.</p>',
        unsafe_allow_html=True,
    )

    has_data = "demo_df" in st.session_state or st.session_state.get("_uploader") is not None

    # hero ------------------------------------------------------------------
    if not has_data:
        hl, hr = st.columns([2, 3], gap="large")
        with hl:
            st.markdown("Drag the slider. The **verdict** stays OK while the score moves with your operating point.")
            hx = st.slider("Your operating point (req/s)", 500, 9500, 5000, 100, key="_hero_slider")
            if hx < 5000:
                st.success(f"**{hx} req/s** — safe, plenty of room before the cliff.")
            elif hx < 6500:
                st.info(f"**{hx} req/s** — getting closer. Plan capacity now.")
            elif hx < 7200:
                st.warning(f"**{hx} req/s** — danger zone. Add servers or throttle.")
            else:
                st.error(f"**{hx} req/s** — past the tipping point. The system is degrading.")
            png, head = _hero_png(hx, settings_json)
            st.caption(head)
            st.caption(_conventions_line(settings))
        with hr:
            st.image(png)
        st.divider()

    # upload / demo ---------------------------------------------------------
    if not has_data:
        st.markdown("**Try it with your data** — CSV, TSV or JSON with a dial column and one or more observables.")
    uploaded = st.file_uploader("Upload CSV, TSV, JSON", type=["csv", "tsv", "txt", "json"],
                                key="_uploader", label_visibility="collapsed")
    df = None
    if uploaded is not None:
        try:
            if uploaded.name.endswith(".json"):
                df = parse_json(json.load(uploaded))
            else:
                df = pd.read_csv(uploaded, sep="\t" if uploaded.name.endswith(".tsv") else ",")
        except Exception as e:
            st.error(f"Could not parse file: {e}")
            st.stop()
    else:
        dl, dr = st.columns([3, 1])
        with dl:
            choice = st.selectbox("or load a demo", DEMO_NAMES, key="demo_choice", label_visibility="collapsed")
        with dr:
            if st.button("Load demo"):
                st.session_state["demo_df"] = _demo_frame(choice)
                st.session_state["demo_name"] = choice
                st.rerun()
        if "demo_df" in st.session_state:
            df = st.session_state["demo_df"]
            if st.button("Clear demo"):
                del st.session_state["demo_df"]
                st.rerun()

    # landing page -----------------------------------------------------------
    if df is None:
        v1, v2, v3 = st.columns(3)
        with v1:
            st.markdown('<div class="vp" style="--c:#10b981"><div class="tag">Verdict first</div>'
                        '<div class="head">Four codes, one honest answer</div>'
                        '<div class="body">OK means the reading stands. NOT_RESOLVABLE, NOT_APPLICABLE and '
                        'NOT_IDENTIFIED say why not — and what to bring.</div></div>', unsafe_allow_html=True)
        with v2:
            st.markdown('<div class="vp" style="--c:#3b82f6"><div class="tag">Kernel-anchored</div>'
                        '<div class="head">sigma_c v6 under the hood</div>'
                        '<div class="body">Resolution band (not a CI), gamma_O stability, blindness map, '
                        'theorem backing with proof status.</div></div>', unsafe_allow_html=True)
        with v3:
            st.markdown('<div class="vp" style="--c:#f59e0b"><div class="tag">Transparent statistics</div>'
                        '<div class="head">No black box</div>'
                        '<div class="body">Bootstrap CI, permutation p-value, 0–100 stability score. '
                        'Every convention you set is recorded and swept.</div></div>', unsafe_allow_html=True)
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.markdown('<p style="text-align:center; color:#9ca3af; font-weight:600;">Three readings, three verdicts</p>',
                    unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3, gap="medium")
        shows = _showcase_pngs()
        for col, (png, head) in zip((s1, s2, s3), shows):
            with col:
                st.image(png)
                st.caption(head)
        _reference_block()
        _footer()
        st.stop()

    # data overview ------------------------------------------------------------
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        st.error(f"Need at least 2 numeric columns. Found: {numeric_cols}")
        st.stop()
    if len(df) < 8:
        st.error(f"Only {len(df)} rows — FUSE needs at least 8 points.")
        st.stop()
    if len(df) > 50_000:
        st.warning(f"Large dataset ({len(df):,} rows); analysis may take a while.")
    with st.expander(f"Data preview ({len(df)} rows, {len(numeric_cols)} numeric columns)", expanded=False):
        st.dataframe(df.head(30))
    detected = detect_x_column(df, numeric_cols)
    x_col = st.selectbox("Dial (x-axis, the parameter you varied)", numeric_cols,
                         index=numeric_cols.index(detected), help="Auto-detected. Change if needed.")
    y_cols = [c for c in numeric_cols if c != x_col]
    if not y_cols:
        st.warning("Need at least one other numeric column besides the dial.")
        st.stop()
    from fusepoint.engine import _adaptive_sigma
    n_rows = int(df[x_col].notna().sum())
    adaptive = _adaptive_sigma(n_rows)
    st.sidebar.caption(f"Adaptive default for {n_rows} rows would be kernel_sigma = {adaptive:.2f} "
                       f"(0.6 at 100 rows, scaling with sqrt(n/100)). The slider value above is what is used.")
    if settings["dial"] == "log" and float(np.nanmin(df[x_col])) <= 0:
        st.error(f"dial = log needs a strictly positive dial (chi = |x dy/dx|), but '{x_col}' has values <= 0. "
                 "Choose dial = linear or auto in the sidebar.")
        st.stop()

    st.divider()
    df_csv = df.to_csv(index=False)
    scan_settings = {k: v for k, v in settings.items() if k != "profile"}
    table, scan_png = _scan_cached(df_csv, x_col, json.dumps(scan_settings, sort_keys=True))

    # scan table -------------------------------------------------------------
    st.subheader("Scan — one row per column, verdict first")
    st.caption(_conventions_line(settings))
    if len(table):
        show = table.copy()
        show.insert(0, " ", [VERDICT_EMOJI.get(v, "") for v in show["verdict"]])
        st.dataframe(show, hide_index=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("Download scan table (CSV)", table.to_csv(index=False).encode(),
                               file_name="fuse_scan.csv", mime="text/csv")
        with d2:
            st.download_button("Download scan table (PNG)", scan_png, file_name="fuse_scan.png",
                               mime="image/png")
    else:
        st.warning("No column could be analysed (too few unique values?).")
        st.stop()

    # one column ---------------------------------------------------------------
    st.divider()
    st.subheader("Card and sheet")
    c1, c2 = st.columns([2, 1])
    with c1:
        y_sel = st.selectbox("Observable", list(table["column"]) if "column" in table else y_cols, index=0)
    with c2:
        cur_raw = st.text_input("Current operating point (optional)", value="", key="current_x_text",
                                help="Your current dial value; gives the safety margin.")
    y_col = _column_for_label(y_sel, y_cols)
    current_x = None
    if cur_raw.strip():
        try:
            current_x = float(cur_raw)
        except ValueError:
            st.warning("Current operating point must be a number.")
    art = _full_cached(df_csv, x_col, y_col, current_x, settings_json)

    import html as _html
    col = {"OK": "#059669", "NOT_RESOLVABLE": "#d97706", "NOT_IDENTIFIED": "#2563eb",
           "NOT_APPLICABLE": "#dc2626"}.get(art["verdict"], "#6b7280")
    stb = art["stability"]
    scol = {"robust": "#059669", "conditional": "#d97706", "fragile": "#dc2626"}.get(stb["tier"], "#6b7280")
    e = _html.escape
    st.markdown(
        f'<div class="rp" style="--c:{col}"><div class="g">'
        f'<span class="badge" style="background:{col}">VERDICT {e(art["verdict"])}</span>'
        f'<div class="lead">{e(art["headline"])}</div>'
        f'<div></div><div class="sub">{e(art["verdict_plain"])} &nbsp;·&nbsp; regime {e(art["regime"])} '
        f'&nbsp;·&nbsp; score {art["score"]} {e(art["grade"])}{"" if art["trusted"] else " (statistical layer only)"}</div>'
        f'<span class="badge" style="background:{scol}">STABILITY {e(stb["tier"].upper())}</span>'
        f'<div class="txt">{e(stb["text"])}</div>'
        f'<div></div><div class="sub">{e(stb["meaning"])}. {e(stb["caveat"])}</div>'
        f'<div class="conv">{e(_conventions_line(settings))}</div>'
        f'</div></div>', unsafe_allow_html=True)
    st.markdown(f"**Recommendation.** {art['recommendation']}")
    st.image(art["card_png"])
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.download_button("Card (PNG)", art["card_png"], file_name=f"fuse_card_{y_col}.png",
                           mime="image/png")
    with b2:
        st.download_button("Sheet (PNG)", art["sheet_png"], file_name=f"fuse_sheet_{y_col}.png",
                           mime="image/png")
    with b3:
        st.download_button("Result (JSON)", art["json"].encode(), file_name=f"fuse_{y_col}.json",
                           mime="application/json")
    with b4:
        st.download_button("Report (Markdown)", art["markdown"].encode(), file_name=f"fuse_{y_col}.md",
                           mime="text/markdown")

    with st.expander("Report sheet — reading, statistics, convention sweep, blindness map, theorem backing",
                     expanded=True):
        st.image(art["sheet_png"])
    with st.expander("Full explanations for this reading — verdict reason, remediation, kernel notes, theorem backing",
                     expanded=False):
        st.markdown(f"**Verdict {art['verdict']}** — {art['verdict_plain']}.")
        st.markdown(art["reason"])
        if art["remediation"]:
            st.markdown(f"**To identify, supply:** {art['remediation']}")
        if art["notes"]:
            st.markdown("**Kernel notes**")
            for n in art["notes"]:
                st.markdown(f"- {n}")
        if art["citations"]:
            st.markdown("**Theorem backing** (label · paper · proof status · register note)")
            for c in art["citations"]:
                st.markdown(f"- `{c['label']}` · {c['rendered'].split(' (')[0]} · **{c['status']}** · {c['reason']}")
        st.markdown("**Blindness map**")
        st.code(art["blindness_text"])
    with st.expander("Glossary — every symbol, value and colour on the card and the sheet", expanded=False):
        from fusepoint import glossary
        st.markdown(glossary.html(columns=True), unsafe_allow_html=True)

    with st.expander("Convention sweep as a table (rows: prominence, columns: smoothing multiplier)"):
        st.dataframe(art["sweep"])
        st.caption("A story that holds across the neighbourhood is a reading; one that holds in a single "
                   "cell is a convention artefact.")
    with st.expander("Full text summary"):
        st.code(art["summary"])

    if st.button("Download ALL cards (ZIP)"):
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
            prog = st.progress(0, text="Rendering cards...")
            for i, lab in enumerate(table["column"]):
                prog.progress((i + 1) / len(table), text=f"Rendering {lab}...")
                try:
                    a = _full_cached(df_csv, x_col, _column_for_label(lab, y_cols), None, settings_json)
                    safe = str(lab).replace("/", "_").replace("\\", "_")
                    zf.writestr(f"fuse_card_{safe}.png", a["card_png"])
                    zf.writestr(f"fuse_sheet_{safe}.png", a["sheet_png"])
                    zf.writestr(f"fuse_{safe}.json", a["json"])
                except Exception:
                    pass
            prog.empty()
        zbuf.seek(0)
        st.download_button("Save ZIP", zbuf, file_name="fuse_cards.zip", mime="application/zip")

    # advanced -----------------------------------------------------------------
    st.divider()
    with st.expander("Advanced — two-probe test, replicate CI, certified tau route", expanded=False):
        _advanced(df, x_col, y_col, y_cols, settings)

    _reference_block()
    _footer()


def _column_for_label(label, y_cols):
    """scan_table shows title-cased names; map back to the raw column."""
    from fusepoint.core import _col_to_label
    for c in y_cols:
        if c == label or _col_to_label(c) == label:
            return c
    return y_cols[0]


def _advanced(df, x_col, y_col, y_cols, settings):
    st.markdown("**Two-probe test** — two observables of the *same* system, compared on "
                "sigma_c / rho★. One-sided: a deviation is the firm signal; agreement does not certify.")
    others = [c for c in y_cols if c != y_col]
    if others:
        y2 = st.selectbox("Second probe (another column)", others, key="_probe2")
        if st.button("Run two-probe test"):
            ra = analyze(df, x=x_col, y=y_col, n_boot=50, n_perm=50,
                         **{k: v for k, v in settings.items() if k not in ("n_boot", "n_perm", "profile")})
            rb = analyze(df, x=x_col, y=y2, n_boot=50, n_perm=50,
                         **{k: v for k, v in settings.items() if k not in ("n_boot", "n_perm", "profile")})
            tp = two_probe(ra.kernel, rb.kernel)
            st.code(tp["summary"])
            st.markdown(f"**{tp['verdict']}** — {tp['reason']}"
                        + (f"  → {tp['remediation']}" if tp["remediation"] else ""))
    else:
        st.caption("Needs a second observable column.")

    st.markdown("---")
    st.markdown("**Replicate CI** — pick columns that are independent repeats of the same observable "
                "(positive dial); gives an APPROXIMATE statistical CI on sigma_c from the kernel's "
                "replicate bootstrap.")
    reps = st.multiselect("Replicate columns", y_cols, key="_reps")
    if len(reps) >= 2 and st.button("Run replicate bootstrap"):
        from fusepoint.kernel import replicate_ci
        x = np.asarray(df[x_col], dtype=float)
        R = np.asarray(df[reps], dtype=float).T
        order = np.argsort(x)
        out = replicate_ci(x[order], R[:, order], window=settings["window"],
                           min_prominence_ratio=settings["min_prominence_ratio"], n_boot=300)
        st.json({k: v for k, v in out.items() if k != "note"})
        st.caption(out.get("note", ""))

    st.markdown("---")
    st.markdown("**Certified tau route** — supply the transfer operator (square matrix, CSV) of the "
                "system that produced the observable. The kernel verifies self-adjointness in the declared "
                "inner product and returns the certified spectral abscissa with two verdicts.")
    op_file = st.file_uploader("Operator matrix (CSV, square, no header)", type=["csv", "txt"], key="_op")
    t1, t2, t3 = st.columns(3)
    with t1:
        T_star = st.number_input("T_star (time per step)", value=1.0, min_value=1e-12, format="%g")
    with t2:
        sigma_axis = st.selectbox("sigma_axis", ["evolution_time", "window_time", "other"], index=0)
    with t3:
        T_obs = st.number_input("T_obs (needed unless evolution_time)", value=0.0, min_value=0.0, format="%g")
    g1, g2 = st.columns(2)
    with g1:
        inner = st.selectbox("inner_product", ["auto", "euclidean"], index=0)
    with g2:
        gamma_A = st.number_input("gamma_A (contamination-to-signal of the probe; 0 = unknown)", value=0.0,
                                  min_value=0.0, format="%g")
    if op_file is not None and st.button("Run tau route"):
        try:
            M = np.loadtxt(op_file, delimiter=",")
            if M.ndim != 2 or M.shape[0] != M.shape[1]:
                st.error(f"Operator must be square; got {M.shape}.")
            else:
                r = analyze(df, x=x_col, y=y_col, operator=M, T_star=float(T_star), sigma_axis=sigma_axis,
                            T_obs=(None if sigma_axis == "evolution_time" else float(T_obs)),
                            inner_product=inner, gamma_A=(None if gamma_A == 0 else float(gamma_A)),
                            framework="reversible_markov", n_boot=50, n_perm=50,
                            **{k: v for k, v in settings.items() if k not in ("n_boot", "n_perm", "profile")})
                k = r.kernel
                st.markdown(f"tau_abscissa = **{k.tau_abscissa if k.tau_abscissa is not None else '—'}**  "
                            f"· abscissa verdict **{k.tau_abscissa_verdict['code']}** · "
                            f"window readability **{k.window_readability['code']}** · selfadjoint = {k.selfadjoint}")
                st.caption(k.tau_abscissa_verdict["reason"])
                st.caption(k.window_readability["reason"])
                st.image(_fig_png(render_card(r), dpi=120))
        except Exception as e:
            st.error(f"tau route failed: {e}")


def _reference_block():
    st.divider()
    with st.expander("What the results mean — the four verdicts, the grades, the conventions", expanded=True):
        st.markdown("""
#### The verdict (read it before the number)

| code | meaning | what to do |
|---|---|---|
| **OK** | the reading stands under the declared conventions | quote sigma_c with its resolution band (the digits shown are the honest ones) |
| **NOT_RESOLVABLE** | the data cannot resolve a scale under these conventions | too many bumps, a monotone response, or a peak that flips within an octave of the prominence convention. Smooth (a *recorded* decision), raise the prominence, widen the sweep. |
| **NOT_APPLICABLE** | a precondition of the method is violated | e.g. preprocessing with an absolute scale; the reading is exploratory |
| **NOT_IDENTIFIED** | an input is missing; the verdict names what to bring | e.g. a constant observable; an operator or a second probe for tau |

#### The statistical layer (only meaningful next to an OK verdict)

| grade | score | meaning |
|---|---|---|
| **STABLE** | 85+ | far from the edge — set alerts at 90% of the tipping point |
| **MODERATE** | 60–84 | room left, but limited — hold where you are |
| **WARNING** | 35–59 | close to the edge — back off |
| **CRITICAL** | <35 | past the breaking point, or no significant sharpness |

The score measures *sharpness* (permutation test on k = peak / mean). A broad relaxation
profile can be a perfectly resolved scale (verdict OK) with a low score — the two layers answer
different questions.

**Conventions.** `min_prominence_ratio`, `kernel_sigma`, `window`, `dial` and `max_resolved_peaks`
are declared, recorded in every export and swept on the sheet. The resolution band is half the local
grid cell — *not* a confidence interval. The bootstrap CI of the statistical layer is approximate.
""")


def _footer():
    fuse = _b64("fuse_logo.png")
    ff = _b64("ff.png")
    st.markdown(
        f'<div style="display:flex; align-items:center; justify-content:space-between; padding:.4rem 0;">'
        f'<img src="data:image/png;base64,{fuse}" height="28" style="opacity:.7;" />'
        f'<span style="color:#6b7280; font-size:.78rem;">© 2026 Forgotten Forge • AGPL-3.0 or Commercial • '
        f'powered by sigma-c-framework {fusepoint.__kernel_version__} • '
        f'<a href="https://forgottenforge.xyz" target="_blank" style="color:#60a5fa; text-decoration:none;">forgottenforge.xyz</a></span>'
        f'<a href="https://forgottenforge.xyz" target="_blank"><img src="data:image/png;base64,{ff}" height="32" '
        f'style="border-radius:6px; opacity:.7;" /></a></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
else:
    # `streamlit run fusepoint/web.py` executes this module as __main__; an import
    # (the Hugging Face Space) calls main() explicitly.
    pass
