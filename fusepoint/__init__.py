"""
FUSE — the graphical layer over the sigma_c v6 disciplined-reader kernel.

Usage:
    from fusepoint import analyze
    r = analyze(x, y, x_name="Load", y_name="Latency")
    print(r.verdict, r.sigma_c_display)     # OK  7230
    print(r.summary())
    r.save("fuse_card.png")                  # the card
    r.save_sheet("fuse_sheet.png")           # the report sheet (tables)
    r.to_json("fuse.json")

https://www.forgottenforge.xyz
"""

from fusepoint.core import ComparisonResult, analyze, compare, scan, scan_table, sweep
from fusepoint.kernel import KERNEL_VERSION as __kernel_version__
from fusepoint.kernel import PAPER_DOI as __paper_doi__
from fusepoint.kernel import KernelReading
from fusepoint.parsers import detect_x_column, parse_json
from fusepoint.result import FuseResult, StabilityResult

__version__ = "2.0.1"
__paper_url__ = f"https://doi.org/{__paper_doi__}"
__all__ = [
    "analyze",
    "scan",
    "scan_table",
    "compare",
    "sweep",
    "FuseResult",
    "StabilityResult",
    "KernelReading",
    "ComparisonResult",
    "parse_json",
    "detect_x_column",
    "__version__",
    "__kernel_version__",
    "__paper_doi__",
    "__paper_url__",
]
