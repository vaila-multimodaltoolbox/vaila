"""
===============================================================================
vaila_distortvideo_gui.py
===============================================================================
Author: Paulo R. P. Santiago
Creation Date: 06 February 2026
Update Date: 23 December 2026
Version: 0.4.19

Entry point of the interactive lens distortion correction. The window is in
lens_distortion_gui.py and the maths in lens_distortion.py.

    python vaila/vaila_distortvideo_gui.py [video]
===============================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from .lens_distortion_gui import run_lens_distortion_gui
except ImportError:
    from lens_distortion_gui import run_lens_distortion_gui  # ty: ignore[unresolved-import]


def run_distortvideo_gui(video: str | Path | None = None) -> None:
    """Open the lens distortion window (non-blocking inside the vailá launcher)."""
    run_lens_distortion_gui(Path(video) if video else None)


if __name__ == "__main__":
    run_distortvideo_gui(sys.argv[1] if len(sys.argv) > 1 else None)
