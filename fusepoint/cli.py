"""
Command-line entry points.

    fuse data.csv                      # scan every column, print the table
    fuse data.csv --y latency          # one column: card + sheet + JSON + Markdown
    fuse data.csv --y latency --current-x 5000 --kernel-sigma 2 --prominence 0.2
    fuse-ui                            # the Streamlit web app
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fuse", description="FUSE — verdict-first tipping-point cards "
                                                          "over the sigma_c v6 kernel.")
    p.add_argument("data", help="CSV / TSV / JSON / Excel / Parquet file")
    p.add_argument("--x", help="dial column (auto-detected if omitted)")
    p.add_argument("--y", help="observable column; omit to scan every numeric column")
    p.add_argument("--current-x", type=float, default=None, help="current operating point")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=".", help="output directory (default: current)")
    p.add_argument("--kernel-sigma", type=float, default=0.6, help="smoothing in samples (recorded)")
    p.add_argument("--prominence", type=float, default=0.10, help="min_prominence_ratio (recorded)")
    p.add_argument("--max-peaks", type=int, default=5)
    p.add_argument("--window", default="bare", help="bare | gamma2 | gamma3 | exponential | log_gaussian")
    p.add_argument("--dial", default="auto", help="auto | linear | log")
    p.add_argument("--method", default="auto", help="auto | gaussian | savgol")
    p.add_argument("--profile", default=None, help="exponential | debye (declared single-mode profile)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--no-sheet", action="store_true", help="skip the report sheet PNG")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    from fusepoint import analyze, scan, scan_table

    common = dict(kernel_sigma=a.kernel_sigma, min_prominence_ratio=a.prominence,
                  max_resolved_peaks=a.max_peaks, window=a.window, dial=a.dial, method=a.method,
                  n_boot=a.n_boot, n_perm=a.n_perm)
    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.data))[0]

    if a.y is None:
        results = scan(a.data, x=a.x, current_x=a.current_x, **common)
        tab = scan_table(results)
        if not a.quiet:
            print(tab.to_string(index=False))
        csv_path = os.path.join(a.out, f"{base}_fuse_scan.csv")
        tab.to_csv(csv_path, index=False)
        from fusepoint.card import render_scan_table
        import matplotlib.pyplot as plt
        fig = render_scan_table(results, title=f"FUSE scan — {base}")
        png_path = os.path.join(a.out, f"{base}_fuse_scan.png")
        fig.savefig(png_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        if not a.quiet:
            print(f"\nwrote {csv_path}\nwrote {png_path}")
        return 0

    r = analyze(a.data, x=a.x, y=a.y, current_x=a.current_x, label=a.label or a.y,
                profile=a.profile, **common)
    if not a.quiet:
        print(r.summary())
    stem = os.path.join(a.out, f"{base}_{a.y}")
    r.save(stem + "_card.png")
    if not a.no_sheet:
        r.save_sheet(stem + "_sheet.png")
    r.to_json(stem + ".json", include_sweep=True)
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write(r.to_markdown())
    if not a.quiet:
        print(f"\nwrote {stem}_card.png" + ("" if a.no_sheet else f"\nwrote {stem}_sheet.png")
              + f"\nwrote {stem}.json\nwrote {stem}.md")
    return 0


def run_streamlit() -> int:
    """Launch the bundled Streamlit web UI via `fuse-ui`."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("The web UI requires Streamlit. Install with:\n    pip install 'fusepoint[ui]'",
              file=sys.stderr)
        return 1
    env = os.environ.copy()
    env.setdefault("STREAMLIT_THEME_BASE", "dark")
    env.setdefault("STREAMLIT_THEME_BACKGROUND_COLOR", "#0e1117")
    env.setdefault("STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR", "#1a1f2c")
    env.setdefault("STREAMLIT_THEME_TEXT_COLOR", "#e5e7eb")
    env.setdefault("STREAMLIT_THEME_PRIMARY_COLOR", "#3b82f6")
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    here = os.path.dirname(os.path.abspath(__file__))
    args = [sys.executable, "-m", "streamlit", "run", os.path.join(here, "web.py"), *sys.argv[1:]]
    return subprocess.call(args, env=env)


def ui_main() -> None:
    sys.exit(run_streamlit())


if __name__ == "__main__":
    sys.exit(main())
