"""
===============================================================================
vaila_lensdistortvideo.py
===============================================================================
Author: Paulo R. P. Santiago
Creation Date: 10 October 2024
Update Date: 23 December 2026
Version: 0.4.19

Batch lens distortion correction of every video in a folder, using a lens TOML
(from lens_distortion.py or Chessboard Calib). Frame count, frame rate and audio
are kept; <video>_undistorted_intrinsics.toml describes the corrected camera.

    python vaila/vaila_lensdistortvideo.py                      # asks for folder and TOML
    python vaila/vaila_lensdistortvideo.py --input_dir videos/ --params_file lens.toml
===============================================================================
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

try:
    from . import lens_distortion as ld
except ImportError:
    import lens_distortion as ld  # ty: ignore[unresolved-import]


def load_distortion_parameters(toml_path: str | Path) -> dict[str, float]:
    """fx, fy, cx, cy, k1, k2, k3, p1, p2 of a lens TOML."""
    return ld.load_lens(toml_path).params()


def _ask(kind: str, title: str) -> str:
    root = tk.Tk() if not getattr(tk, "_default_root", None) else None
    if root:
        root.withdraw()
    if kind == "folder":
        chosen = filedialog.askdirectory(title=title)
    else:
        chosen = filedialog.askopenfilename(title=title, filetypes=[("Lens TOML", "*.toml")])
    if root:
        root.destroy()
    return str(chosen or "")


def run_distortvideo(argv: list[str] | None = None) -> None:
    """Correct a folder of videos (asks for what was not given on the command line)."""
    parser = argparse.ArgumentParser(description="Batch lens distortion correction for videos.")
    parser.add_argument("--input_dir", type=Path, help="folder with the videos")
    parser.add_argument("--params_file", type=Path, help="lens TOML")
    parser.add_argument("--output_dir", type=Path, help="output folder")
    args, _ = parser.parse_known_args(argv)

    input_dir = args.input_dir or _ask("folder", "Select Directory with Videos")
    if not input_dir:
        print("No directory selected.")
        return
    params = args.params_file or _ask("file", "Select lens parameters (TOML)")
    if not params:
        print("No parameters file selected.")
        return
    command = ["video", "-i", str(input_dir), "-p", str(params)]
    if args.output_dir:
        command += ["-o", str(args.output_dir)]
    try:
        ld.main(command)
    except SystemExit as error:  # keep the vailá launcher alive
        print(error)


if __name__ == "__main__":
    run_distortvideo()
