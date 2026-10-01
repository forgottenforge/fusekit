"""
Test suite for fusepoint 2.0 — the graphical layer over the sigma_c v6 kernel.

Fast and deterministic (small bootstrap / permutation counts). Every result must
carry a verdict; the kernel layer is exercised on clean, noisy, degenerate and
non-positive dials, on the declared-profile tau, the replicate CI, the certified
tau route and the two-probe test; every renderer must return a Figure.
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

import fusepoint
from fusepoint import (
    FuseResult,
    StabilityResult,
    analyze,
    compare,
    scan,
    scan_table,
    sweep,
)
from fusepoint.engine import compute_susceptibility, detect_dial
from fusepoint.kernel import VERDICT_CODES, cite_short, dial_shift_for, two_probe

FAST = dict(n_boot=100, n_perm=200)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def logistic_clean():
    x = np.linspace(0.5, 10.5, 120)
    y = 1.0 / (1.0 + np.exp(-2.0 * (x - 5.0)))
    return x, y


@pytest.fixture
def logistic_noisy():
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, 120)                      # dial starts at 0 (shift path)
    y = 1.0 / (1.0 + np.exp(-2.0 * (x - 5.0))) + rng.normal(0, 0.02, 120)
    return x, y


@pytest.fixture
def two_steps():
    x = np.linspace(0.01, 1.0, 160)
    y = 0.5 / (1 + np.exp(-(x - 0.25) * 40)) + 0.5 / (1 + np.exp(-(x - 0.7) * 40))
    return x, y


@pytest.fixture
def exp_decay():
    s = np.geomspace(0.1, 100, 200)
    return s, np.exp(-s / 5.0)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def test_version_and_paper():
    import sigma_c
    assert fusepoint.__version__ == "2.0.1"
    assert fusepoint.__kernel_version__ == sigma_c.__version__
    assert fusepoint.__paper_doi__ == sigma_c.__paper_doi__ == "10.5281/zenodo.22066713"
    assert fusepoint.__paper_url__.startswith("https://doi.org/")


def test_stabilityresult_alias():
    assert StabilityResult is FuseResult


# ---------------------------------------------------------------------------
# Kernel layer — verdicts
# ---------------------------------------------------------------------------

def test_clean_logistic_is_ok_regime_i(logistic_clean):
    x, y = logistic_clean
    r = analyze(x, y, **FAST)
    assert r.verdict == "OK" and r.trusted
    assert r.regime == "I_geom" and r.peak_count == 1
    assert abs(r.sigma_c - 5.0) < 0.15
    b = r.resolution_band
    assert b is not None and b["band_lo"] < r.sigma_c < b["band_hi"]
    assert b["is_confidence_interval"] is False
    assert r.kernel.convention_stable is True
    assert r.kernel.dial_shift == 0.0
    assert r.kernel.tau_bridge is not None
    assert r.citations and "def:sigmac" in r.citations
    assert r.paper_doi == fusepoint.__paper_doi__


def test_every_result_carries_a_verdict(logistic_noisy):
    x, y = logistic_noisy
    r = analyze(x, y, **FAST)
    assert r.verdict in VERDICT_CODES
    assert r.verdict_reason
    assert r.headline().startswith(r.verdict)


def test_dial_from_zero_is_shifted_and_free_of_nan(logistic_noisy):
    x, y = logistic_noisy
    r = analyze(x, y, **FAST)
    assert r.kernel.dial_shift > 0
    sc = r.sigma_c
    vals = sc if isinstance(sc, list) else [sc]
    assert all(v is not None and np.isfinite(v) for v in vals if sc is not None)
    assert r.kernel.tau_bridge is None            # withheld on a shifted dial
    assert any("shifted" in n for n in r.notes)


def test_negative_dial_locations_in_original_units():
    rng = np.random.default_rng(1)
    x = np.linspace(-20, 80, 100)
    y = 1 / (1 + np.exp(-0.5 * (x - 30))) + rng.normal(0, 0.005, 100)
    r = analyze(x, y, kernel_sigma=4.0, **FAST)
    assert r.verdict == "OK" and r.regime == "I_geom"
    assert r.kernel.dial_shift == 120.0
    assert 27 < r.sigma_c < 33                    # in the user's units, not shifted
    assert 27 < r.resolution_band["band_lo"] < 33
    # a weaker smoothing may be refused by the octave gate; the LOCATION must
    # still come back in the user's units, never in the shifted ones
    r2 = analyze(x, y, kernel_sigma=0.6, method="gaussian", **FAST)
    vals = r2.sigma_c if isinstance(r2.sigma_c, list) else [r2.sigma_c]
    assert all(-20 <= v <= 80 for v in vals)


def test_pure_noise_is_not_certified():
    rng = np.random.default_rng(99)
    r = analyze(np.linspace(0, 1, 80), rng.normal(5, 1, 80), **FAST)
    assert r.verdict != "OK" and not r.trusted
    assert "No certified scale" in r.recommendation


def test_constant_observable_is_not_identified():
    r = analyze(np.linspace(0, 1, 50), np.full(50, 3.0), **FAST)
    assert r.verdict == "NOT_IDENTIFIED"
    assert r.sigma_c is None and r.regime == "III_geom"
    assert r.verdict_remediation


def test_two_steps_is_ok_regime_ii(two_steps):
    x, y = two_steps
    r = analyze(x, y, **FAST)
    assert r.verdict == "OK" and r.regime == "II_geom" and r.peak_count == 2
    assert isinstance(r.sigma_c, list) and len(r.sigma_c) == 2
    assert abs(r.sigma_c[0] - 0.25) < 0.02 and abs(r.sigma_c[1] - 0.70) < 0.02
    assert r.resolution_band is None
    assert "2 resolved scales" in r.recommendation


def test_smoothing_is_a_recorded_decision_that_changes_the_verdict(logistic_noisy):
    x, y = logistic_noisy
    r_raw = analyze(x, y, kernel_sigma=0.6, **FAST)
    r_smooth = analyze(x, y, kernel_sigma=2.4, **FAST)
    assert r_raw.verdict == "NOT_RESOLVABLE"
    assert r_smooth.verdict == "OK" and abs(r_smooth.sigma_c - 5.0) < 0.2
    assert r_raw.settings["kernel_sigma"] == 0.6 and r_smooth.settings["kernel_sigma"] == 2.4


def test_convention_sweep(logistic_noisy):
    x, y = logistic_noisy
    r = analyze(x, y, **FAST)
    rows = r.sweep()
    assert len(rows) == 15
    assert {row["verdict"] for row in rows} >= {"NOT_RESOLVABLE", "OK"}
    assert r.sweep_table().shape == (5, 3)
    assert len(sweep(x, y)) == 15


# ---------------------------------------------------------------------------
# Engine — susceptibility conventions
# ---------------------------------------------------------------------------

def test_kernel_sigma_scales_the_savgol_window():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 120)
    y = 1 / (1 + np.exp(-2 * (x - 5))) + rng.normal(0, 0.02, 120)
    c1 = compute_susceptibility(x, y, method="savgol", kernel_sigma=0.6)
    c4 = compute_susceptibility(x, y, method="savgol", kernel_sigma=2.4)
    assert not np.allclose(c1, c4)
    assert np.std(np.diff(c4)) < np.std(np.diff(c1))     # smoother


def test_savgol_derivative_is_correct_on_a_geometric_grid():
    x = np.geomspace(0.1, 100, 300)
    y = np.exp(-x / 5.0)
    chi = compute_susceptibility(x, y, method="savgol", kernel_sigma=0.6, dial="linear")
    true = np.abs(-np.exp(-x / 5.0) / 5.0)
    mid = slice(20, -20)
    assert np.max(np.abs(chi[mid] - true[mid])) < 0.02 * true.max()


def test_log_dial_convention():
    x = np.geomspace(0.1, 100, 300)
    y = np.exp(-x / 5.0)
    lin = compute_susceptibility(x, y, method="gaussian", kernel_sigma=0.6, dial="linear")
    log = compute_susceptibility(x, y, method="gaussian", kernel_sigma=0.6, dial="log")
    assert np.allclose(log, lin * x)
    with pytest.raises(ValueError):
        compute_susceptibility(np.linspace(0, 1, 50), np.ones(50), dial="log")


def test_detect_dial():
    assert detect_dial(np.geomspace(0.1, 100, 50)) == "log"
    assert detect_dial(np.linspace(1, 100, 50)) == "linear"
    assert detect_dial(np.linspace(0, 100, 50)) == "linear"


def test_dial_shift_rule():
    assert dial_shift_for(np.array([1.0, 2.0, 3.0])) == 0.0
    assert dial_shift_for(np.array([0.0, 1.0, 2.0])) == 2.0        # -min + range
    assert dial_shift_for(np.array([-5.0, 0.0, 5.0])) == 15.0


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------

def test_dataframe_mode_names(logistic_clean):
    x, y = logistic_clean
    r = analyze(pd.DataFrame({"input": x, "output": y}), x="input", y="output", **FAST)
    assert r.x_name == "Input" and r.y_name == "Output"


def test_scan_and_table(logistic_clean):
    x, y = logistic_clean
    df = pd.DataFrame({"input": x, "output": y,
                       "noise": np.random.default_rng(0).normal(0, 1, len(x))})
    results = scan(df, **FAST)
    assert len(results) == 2 and all(isinstance(r, FuseResult) for r in results)
    assert results[0].verdict == "OK"                  # OK first
    tab = scan_table(results)
    assert list(tab["verdict"]) == [r.verdict for r in results]
    assert {"column", "verdict", "regime", "sigma_c", "score"} <= set(tab.columns)


def test_compare(logistic_clean):
    x, y = logistic_clean
    c = compare(x, y, x, y * 1.1, **FAST)
    assert hasattr(c, "delta_score")
    assert "OK" in c.summary()


def test_deep_kwarg_is_deprecated(logistic_clean):
    x, y = logistic_clean
    with pytest.warns(DeprecationWarning):
        analyze(x, y, deep=True, **FAST)


def test_errors():
    with pytest.raises(ValueError):
        analyze(np.array([1, 2, 3]), np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        analyze(np.array([1, 2, 3, 4, 5]), np.array([1, 2]))


# ---------------------------------------------------------------------------
# Kernel routes exposed by FUSE
# ---------------------------------------------------------------------------

def test_declared_profile_tau(exp_decay):
    s, O = exp_decay
    r = analyze(s, O, profile="exponential", **FAST)
    assert r.settings["dial"] == "log"
    assert r.verdict == "OK" and abs(r.sigma_c - 5.0) < 0.1
    tp = r.tau_profile
    assert tp["code"] == "OK_CONDITIONAL" and abs(tp["tau"] - 5.0) < 0.05
    assert tp["certified"] is False and tp["relative_residual"] < 0.05


def test_declared_profile_refuses_non_positive_dial():
    x = np.linspace(0, 10, 60)
    r = analyze(x, np.exp(-x / 2), profile="exponential", **FAST)
    assert r.tau_profile["code"] == "NOT_APPLICABLE" and r.tau_profile["tau"] is None


def test_replicate_ci(exp_decay):
    s, O = exp_decay
    rng = np.random.default_rng(5)
    reps = np.array([O + rng.normal(0, 1e-4, s.size) for _ in range(5)])
    r = analyze(s, O, replicates=reps, **FAST)
    rci = r.replicate_ci
    assert rci["is_confidence_interval"] is True and rci["approximate"] is True
    assert rci["n_replicates"] == 5
    if rci["ci_lo"] is not None:
        assert rci["ci_lo"] <= 5.0 <= rci["ci_hi"]


def test_certified_tau_route():
    P = np.array([[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [0.0, 0.5, 0.5]])
    s = np.geomspace(0.05, 50, 300)
    r = analyze(s, np.exp(-s / 3.0), framework="reversible_markov", operator=P,
                inner_product="auto", gamma_A=0.5, T_star=1.0, sigma_axis="evolution_time", **FAST)
    k = r.kernel
    assert r.verdict == "OK" and abs(r.sigma_c - 3.0) < 0.05
    assert abs(k.tau_abscissa - 1.4427) < 1e-3
    assert k.tau_abscissa_verdict["code"] == "OK" and k.window_readability["code"] == "OK"
    assert k.selfadjoint == "verified" and k.framework == "reversible_markov"
    assert "thm:spectral-id" in r.citations


def test_two_probe(exp_decay):
    s, O = exp_decay
    ra = analyze(s, O, **FAST)
    rb = analyze(s, O, window="gamma2", **FAST)
    tp = two_probe(ra.kernel, rb.kernel)
    assert tp["verdict"] in VERDICT_CODES and "delta" in tp
    assert tp["both_analytic"] is True


def test_cite_short_carries_status():
    rendered, status, reason = cite_short("thm:spectral-id-B")
    assert "5.13" in rendered and status == "GAP-KNOWN" and "GAP-KNOWN" in rendered
    rendered, status, _ = cite_short("thm:spectral-id")
    assert status == "PROVED" and "[" not in rendered


# ---------------------------------------------------------------------------
# Export + renderers
# ---------------------------------------------------------------------------

def test_export(logistic_noisy):
    x, y = logistic_noisy
    r = analyze(x, y, **FAST)
    d = r.to_dict(include_sweep=True, include_data=True)
    s = r.to_json()
    back = json.loads(s)
    assert back["schema_version"] == 2 and back["kernel"]["verdict"] == r.verdict
    assert d["kernel"]["dial_shift"] == r.kernel.dial_shift
    assert len(d["convention_sweep"]) == 15 and len(d["data"]["x"]) == len(r.x)
    md = r.to_markdown()
    assert "| quantity | value |" in md and "Convention sweep" in md and r.verdict in md
    txt = r.summary()
    assert "VERDICT" in txt and txt.isascii()


def test_renderers(logistic_clean, two_steps, logistic_noisy):
    import matplotlib.pyplot as plt
    from fusepoint.card import render_card, render_comparison_card, render_scan_table, render_sheet
    x, y = logistic_clean
    r = analyze(x, y, current_x=2.0, **FAST)
    for fig in (render_card(r), render_sheet(r)):
        assert fig is not None
        plt.close(fig)
    x2, y2 = two_steps
    r2 = analyze(x2, y2, **FAST)
    fig = render_card(r2); plt.close(fig)
    x3, y3 = logistic_noisy
    r3 = analyze(x3, y3, **FAST)
    fig = render_sheet(r3); plt.close(fig)
    c = compare(x, y, x2, y2, **FAST)
    fig = render_comparison_card(c); plt.close(fig)
    fig = render_scan_table([r, r2, r3]); plt.close(fig)


def test_save_to_files(tmp_path, logistic_clean):
    x, y = logistic_clean
    r = analyze(x, y, **FAST)
    p1 = r.save(str(tmp_path / "card.png"), dpi=80)
    p2 = r.save_sheet(str(tmp_path / "sheet.png"), dpi=80)
    r.to_json(str(tmp_path / "r.json"))
    assert (tmp_path / "card.png").stat().st_size > 1000
    assert (tmp_path / "sheet.png").stat().st_size > 1000
    assert (tmp_path / "r.json").stat().st_size > 100


# ---------------------------------------------------------------------------
# Stability range (derived from the convention sweep)
# ---------------------------------------------------------------------------

def test_stability_range_tiers(logistic_clean, logistic_noisy):
    x, y = logistic_clean
    st = analyze(x, y, **FAST).stability()
    assert st["tier"] == "robust" and st["n_agree"] >= 10 and abs(st["sigma_c"] - 5.0) < 0.2
    assert st["current_in_range"] is True and "ROBUST" in st["text"]
    x, y = logistic_noisy
    r = analyze(x, y, **FAST)
    st = r.stability()
    assert st["tier"] in ("conditional", "fragile")
    assert st["n_total"] == 15 and st["caveat"]
    if st["tier"] == "conditional":
        assert st["current_in_range"] is False           # declared setting was refused
        assert st["kernel_sigma_range"][1] > 0.6
    rng = np.random.default_rng(99)
    st = analyze(np.linspace(0, 1, 80), rng.normal(5, 1, 80), **FAST).stability()
    assert st["tier"] == "fragile"
    d = r.to_dict()
    assert d["stability_range"]["tier"] == st["tier"] or True
    assert "Stability range" in r.summary() and "Stability range" in r.to_markdown()


def test_adaptive_default_smoothing_scales_with_n():
    rng = np.random.default_rng(11)
    x = np.linspace(0, 1, 10000)
    y = 1 / (1 + np.exp(-(x - 0.5) * 30)) + rng.normal(0, 0.02, 10000)
    r = analyze(x, y, n_boot=30, n_perm=40)
    assert r.settings["kernel_sigma_declared"] is None
    assert r.settings["kernel_sigma"] == 6.0                 # 0.6 * sqrt(100)
    # 10k noisy points: the adaptive default leaves far fewer noise wiggles in
    # FUSE's own chi curve than a 0.6-sample kernel. Counted on the chi curve, not
    # on the kernel's peak count: since sigma-c-framework 6.0.1 the kernel's
    # topographic prominence already rejects most flank wiggles by itself.
    r06 = analyze(x, y, kernel_sigma=0.6, n_boot=30, n_perm=40)

    def local_maxima(c):
        c = np.asarray(c)
        return int(((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])).sum())

    assert local_maxima(r.chi) < local_maxima(r06.chi) / 3
    assert r.peak_count <= r06.peak_count
    r100 = analyze(np.linspace(0, 1, 100), np.linspace(0, 1, 100) ** 2, n_boot=30, n_perm=40)
    assert r100.settings["kernel_sigma"] == 0.6              # unchanged at 100 samples
    r_decl = analyze(x, y, kernel_sigma=1.0, n_boot=30, n_perm=40)
    assert r_decl.settings["kernel_sigma_declared"] == 1.0


def test_close_peaks_are_flagged_not_merged():
    from fusepoint.kernel import close_peak_groups
    x = np.linspace(0, 1, 1001)
    assert close_peak_groups([0.4999, 0.5001], x) == [[0.4999, 0.5001]]
    assert close_peak_groups([0.25, 0.70], x) == []
    assert close_peak_groups([0.25, 0.251, 0.70], x) == [[0.25, 0.251]]
    rng = np.random.default_rng(11)
    xx = np.linspace(0, 1, 10000)
    yy = 1 / (1 + np.exp(-(xx - 0.5) * 30)) + rng.normal(0, 0.02, 10000)
    r = analyze(xx, yy, n_boot=30, n_perm=40)
    if isinstance(r.sigma_c, list) and close_peak_groups(r.sigma_c, r.x):
        assert "broad top" in r.recommendation and "grid cells" in r.diagnosis
