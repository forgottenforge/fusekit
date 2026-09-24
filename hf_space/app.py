"""
FUSE on Hugging Face Spaces — a thin shell over the packaged web app.

The whole UI lives in ``fusepoint.web`` (installed from PyPI, see
requirements.txt); this file only calls it so the Space and the local
``fuse-ui`` command render the same page.
"""
import sys

import fusepoint
import streamlit as st

print(f"[fuse-hf] fusepoint {fusepoint.__version__} | sigma-c-framework "
      f"{fusepoint.__kernel_version__} | streamlit {st.__version__}", file=sys.stderr, flush=True)

from fusepoint.web import main  # noqa: E402

main()
